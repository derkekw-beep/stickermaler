// Startformen aus Farbflaechen: Bild in Farbgruppen zerlegen, zusammenhaengende Flaechen suchen,
// je Flaeche Ellipse oder Rechteck direkt aus Schwerpunkt und Streuung berechnen.
import { CANVAS, A_MIN, A_MAX, NP } from "./gpu.js?v=7";

function rng(seed) { let s = seed >>> 0 || 1; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

// k-means ueber die Farben der sichtbaren Pixel. rgb: Float32 n*3, fg: Uint8 n. -> Int32 Labels (-1 = unsichtbar)
export function colorLabels(rgb, fg, n, k = 28, iters = 8) {
  const idx = []; for (let i = 0; i < n; i++) if (fg[i]) idx.push(i);
  const labels = new Int32Array(n).fill(-1);
  if (!idx.length) return { labels, k: 0 };
  const rnd = rng(7);
  k = Math.min(k, idx.length);
  const cen = new Float32Array(k * 3);
  // Startpunkte: jeweils der Pixel, der von den bisherigen Zentren am weitesten weg ist (auf einer Stichprobe)
  const sample = []; for (let i = 0; i < Math.min(4000, idx.length); i++) sample.push(idx[Math.floor(rnd() * idx.length)]);
  const dmin = new Float32Array(sample.length).fill(1e9);
  let pick = sample[0];
  for (let c = 0; c < k; c++) {
    cen.set([rgb[pick * 3], rgb[pick * 3 + 1], rgb[pick * 3 + 2]], c * 3);
    let best = -1, bi = 0;
    for (let s = 0; s < sample.length; s++) {
      const i = sample[s] * 3;
      const d = (rgb[i] - cen[c * 3]) ** 2 + (rgb[i + 1] - cen[c * 3 + 1]) ** 2 + (rgb[i + 2] - cen[c * 3 + 2]) ** 2;
      if (d < dmin[s]) dmin[s] = d;
      if (dmin[s] > best) { best = dmin[s]; bi = s; }
    }
    pick = sample[bi];
  }
  const sum = new Float64Array(k * 4);
  for (let it = 0; it < iters; it++) {
    sum.fill(0);
    for (const i of idx) {
      const r = rgb[i * 3], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
      let bd = 1e9, bc = 0;
      for (let c = 0; c < k; c++) {
        const d = (r - cen[c * 3]) ** 2 + (g - cen[c * 3 + 1]) ** 2 + (b - cen[c * 3 + 2]) ** 2;
        if (d < bd) { bd = d; bc = c; }
      }
      labels[i] = bc;
      sum[bc * 4] += r; sum[bc * 4 + 1] += g; sum[bc * 4 + 2] += b; sum[bc * 4 + 3]++;
    }
    for (let c = 0; c < k; c++) if (sum[c * 4 + 3] > 0) for (let j = 0; j < 3; j++) cen[c * 3 + j] = sum[c * 4 + j] / sum[c * 4 + 3];
  }
  return { labels, k };
}

// Form aus den Pixeln einer Flaeche. Liefert auch, wie schlecht die Form die Flaeche trifft.
function fit(pix, w, allowRect, allowLine = false) {
  const n = pix.length;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += pix[i] % w; my += (pix[i] / w) | 0; }
  mx /= n; my /= n;
  let sxx = 0, syy = 0, sxy = 0;
  for (let i = 0; i < n; i++) { const dx = pix[i] % w - mx, dy = ((pix[i] / w) | 0) - my; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; }
  sxx = sxx / n + 1 / 12; syy = syy / n + 1 / 12; sxy /= n;
  const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const tr = sxx + syy, df = Math.sqrt(Math.max(0, (sxx - syy) ** 2 + 4 * sxy * sxy));
  const l1 = Math.max((tr + df) / 2, 1 / 12), l2 = Math.max((tr - df) / 2, 1 / 12);
  const c = Math.cos(th), s = Math.sin(th);
  const erx = 2 * Math.sqrt(l1), ery = 2 * Math.sqrt(l2);
  const rrx = Math.sqrt(3 * l1), rry = Math.sqrt(3 * l2);
  let inE = 0, inR = 0;
  for (let i = 0; i < n; i++) {
    const dx = pix[i] % w - mx, dy = ((pix[i] / w) | 0) - my;
    const u = dx * c + dy * s, v = -dx * s + dy * c;
    if ((u / erx) ** 2 + (v / ery) ** 2 <= 1) inE++;
    if (Math.abs(u) <= rrx && Math.abs(v) <= rry) inR++;
  }
  const errE = (n - inE) + Math.max(0, Math.PI * erx * ery - inE);
  const errR = (n - inR) + Math.max(0, 4 * rrx * rry - inR);
  // duenne lange Flaeche -> Linie (Strich mit runden Enden; ry = 16 x Dicke, so will es das Spiel)
  const wid = Math.sqrt(12 * l2), k = CANVAS / w;
  if (allowLine && 2 * rrx >= 4 * wid && wid * k <= 16 && errR <= errE * 1.15)
    return { mx, my, th, c, s, rx: rrx + wid / 2, ry: 16 * wid, kind: 2, err: errR };
  const rect = allowRect && errR < errE * (typeof allowRect === "number" ? allowRect : 0.9);
  return { mx, my, th, c, s, rx: rect ? rrx : erx, ry: rect ? rry : ery, kind: rect ? 1 : 0, err: rect ? errR : errE };
}

// labels: Int32 je Pixel (-1 = nicht verwenden). weight: Float32 je Pixel oder null (dann zaehlt die Flaeche).
// Liefert hoechstens maxCount Flaechen mit Form; grosse zuerst.
export function proposeRegions({ w, h, labels, weight = null, maxCount, minArea = 3, allowRect = true, allowLine = false }) {
  const n = w * h, seen = new Uint8Array(n), stack = new Int32Array(n);
  let regs = [];
  for (let start = 0; start < n; start++) {
    if (seen[start] || labels[start] < 0) continue;
    const lab = labels[start]; let sp = 0, cnt = 0; const out = [];
    stack[sp++] = start; seen[start] = 1;
    while (sp) {
      const p = stack[--sp]; out.push(p);
      const x = p % w;
      if (x > 0 && !seen[p - 1] && labels[p - 1] === lab) { seen[p - 1] = 1; stack[sp++] = p - 1; }
      if (x < w - 1 && !seen[p + 1] && labels[p + 1] === lab) { seen[p + 1] = 1; stack[sp++] = p + 1; }
      if (p >= w && !seen[p - w] && labels[p - w] === lab) { seen[p - w] = 1; stack[sp++] = p - w; }
      if (p < n - w && !seen[p + w] && labels[p + w] === lab) { seen[p + w] = 1; stack[sp++] = p + w; }
    }
    if (out.length >= minArea) regs.push({ pix: Int32Array.from(out) });
  }
  const mass = r => { if (!weight) return r.pix.length; let m = 0; for (const p of r.pix) m += weight[p]; return m; };
  for (const r of regs) { r.mass = mass(r); }
  regs.sort((a, b) => b.mass - a.mass);
  if (regs.length > maxCount) regs = regs.slice(0, maxCount);
  for (const r of regs) { r.f = fit(r.pix, w, allowRect, allowLine); r.prio = r.f.err * r.mass / r.pix.length; }
  // schlecht getroffene Flaechen entlang ihrer Hauptachse teilen, bis die Anzahl erreicht ist
  while (regs.length < maxCount) {
    let bi = -1, bp = 0;
    for (let i = 0; i < regs.length; i++) {
      const r = regs[i];
      if (r.pix.length >= 2 * minArea + 2 && r.f.err > 0.12 * r.pix.length && r.prio > bp) { bp = r.prio; bi = i; }
    }
    if (bi < 0) break;
    const r = regs[bi], f = r.f, a = [], b = [];
    for (const p of r.pix) { ((p % w - f.mx) * f.c + (((p / w) | 0) - f.my) * f.s < 0 ? a : b).push(p); }
    if (a.length < minArea || b.length < minArea) { r.prio = 0; r.f.err = 0; continue; }
    const mk = px => { const q = { pix: Int32Array.from(px) }; q.mass = mass(q); q.f = fit(q.pix, w, allowRect, allowLine); q.prio = q.f.err * q.mass / q.pix.length; return q; };
    regs[bi] = mk(a); regs.push(mk(b));
  }
  regs.sort((a, b) => b.pix.length - a.pix.length);
  return regs;
}

const logit = x => Math.log(x / (1 - x));

// Flaechen -> Parameterzeilen. rgb: gerade (nicht vormultiplizierte) Zielfarben im Raster w.
export function regionsToParams(regs, w, rgb, alpha = 0.95) {
  const k = CANVAS / w, out = new Float32Array(regs.length * NP);
  regs.forEach((r, i) => {
    const f = r.f; let cr = 0, cg = 0, cb = 0;
    for (const p of r.pix) { cr += rgb[p * 3]; cg += rgb[p * 3 + 1]; cb += rgb[p * 3 + 2]; }
    const n = r.pix.length, cl = v => logit(Math.min(0.998, Math.max(0.002, v / n)));
    const aa = Math.min(0.998, Math.max(0.002, (alpha - A_MIN) / (A_MAX - A_MIN)));
    out.set([(f.mx + 0.5) * k, (f.my + 0.5) * k, Math.log(Math.max(f.rx * k, 1.5)), Math.log(Math.max(f.ry * k, 1.5)), f.th,
      cl(cr), cl(cg), cl(cb), logit(aa), f.kind], i * NP);
  });
  return out;
}
