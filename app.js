import { Engine, bin, extent, CANVAS, A_MIN, A_MAX, NP } from "./gpu.js?v=9";
import { colorLabels, proposeRegions, regionsToParams } from "./init.js?v=9";

const $ = id => document.getElementById(id);
const BG = [64 / 255, 40 / 255, 40 / 255];          // Untergrund, auf dem das Spiel den Sticker anlegt
const GAME_PATH = "%USERPROFILE%\\AppData\\LocalLow\\CarX Technologies\\CarX Drift Racing Online 2\\Generated_Stickers";
const sig = x => 1 / (1 + Math.exp(-x));
let HI = 1200;
const KINDS = { mix: [0, 1, 3], rect: [0, 1], ellipse: [0] };
const SHARP = 0.3;                                  // Kantenschaerfe wie im Spiel (in Pixeln des 1400er-Rasters)
const Q = new URLSearchParams(location.search);
const S = { bitmap: null, name: "sticker", eng: null, view: null, ana: null, running: false, stop: false, result: null, log: [], zones: [] };
const ZW = +(Q.get("zw") ?? 5);                      // so viel mehr zaehlt eine wichtige Stelle
if (Q.has("zone")) S.zones = Q.get("zone").split(";").map(z => z.split(",").map(Number));
window.__sm = S;

function status(t) { $("status").textContent = t; }
function bar(f) { $("bar").style.width = (100 * Math.min(1, f)).toFixed(1) + "%"; }

// ---------------------------------------------------------------- Zielbild

// Lage des Bildes auf der Spiel-Leinwand: leerer Rand wird weggelassen, das Motiv so gross wie moeglich gesetzt.
// Je groesser das Motiv, desto weniger faellt auf, dass das Spiel nur ganze Zahlen kennt.
function placement(bitmap, margin, crop = true) {
  const W = bitmap.width, H = bitmap.height, q = Math.min(1, 1024 / Math.max(W, H)), w = Math.max(1, Math.round(W * q)), h = Math.max(1, Math.round(H * q));
  let x0 = 0, y0 = 0, x1 = W, y1 = H;
  if (crop) {
    const c = new OffscreenCanvas(w, h), x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(bitmap, 0, 0, w, h);
    const d = x.getImageData(0, 0, w, h).data; let a0 = w, b0 = h, a1 = -1, b1 = -1;
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) if (d[(j * w + i) * 4 + 3] > 5) { if (i < a0) a0 = i; if (i > a1) a1 = i; if (j < b0) b0 = j; if (j > b1) b1 = j; }
    if (a1 >= 0) { x0 = a0 * W / w; y0 = b0 * H / h; x1 = (a1 + 1) * W / w; y1 = (b1 + 1) * H / h; }
  }
  // Raender des Motivs genau auf ganze Spielwerte legen (verzieht das Bild um hoechstens einen Pixel von 1400)
  const k = CANVAS * (1 - 2 * margin) / Math.max(x1 - x0, y1 - y0), kx = 2 * Math.max(1, Math.round(k * (x1 - x0) / 2)) / (x1 - x0), ky = 2 * Math.max(1, Math.round(k * (y1 - y0) / 2)) / (y1 - y0);
  return { kx, ky, ox: CANVAS / 2 - kx * (x0 + x1) / 2, oy: CANVAS / 2 - ky * (y0 + y1) / 2 };
}

// Bild seitenrichtig in ein Quadrat R x R einpassen. Liefert gerade Farben, Alpha und die 5 Werte je Pixel fuer die Grafikkarte.
// Schmale durchsichtige Stellen (Loecher in Buchstaben, Spalten): alles Durchsichtige, das beim Schliessen des Umrisses verschwindet.
// Solche Loecher werden sonst leicht zugemalt, weil sie klein sind. Liefert je Pixel 1 = schmales Loch, 2 = klar neben dem Motiv (dort sollen
// auch keine duennen Spitzen hinausragen), sonst 0.
function holeMask(alpha, R, rad) {
  const n = R * R, r2 = rad * rad;
  const edt = f => {                      // quadrierter Abstand zum naechsten Punkt mit f = 1
    const d = new Float64Array(n), g = new Float64Array(R), v = new Int32Array(R), z = new Float64Array(R + 1);
    for (let i = 0; i < n; i++) d[i] = f[i] ? 0 : 1e9;
    const line = (off, st) => {
      for (let q = 0; q < R; q++) g[q] = d[off + q * st];
      let k = 0; v[0] = 0; z[0] = -1e18; z[1] = 1e18;
      for (let q = 1; q < R; q++) { let s; while ((s = ((g[q] + q * q) - (g[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])) <= z[k]) k--; k++; v[k] = q; z[k] = s; z[k + 1] = 1e18; }
      k = 0; for (let q = 0; q < R; q++) { while (z[k + 1] < q) k++; d[off + q * st] = (q - v[k]) ** 2 + g[v[k]]; }
    };
    for (let x = 0; x < R; x++) line(x, R); for (let y = 0; y < R; y++) line(y * R, 1);
    return d;
  };
  const on = new Uint8Array(n); for (let i = 0; i < n; i++) on[i] = alpha[i] > 0.5 ? 1 : 0;
  const a = edt(on), far = new Uint8Array(n); for (let i = 0; i < n; i++) far[i] = a[i] > r2 ? 1 : 0;      // ausserhalb des aufgeweiteten Umrisses
  const b = edt(far), out = new Uint8Array(n); for (let i = 0; i < n; i++) out[i] = !on[i] && b[i] > r2 ? 1 : a[i] > 9 ? 2 : 0;
  return out;
}

function makeTarget(bitmap, R, place, zones = [], hole = null) {
  const c = new OffscreenCanvas(R, R), x = c.getContext("2d", { willReadFrequently: true });
  x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high";
  const f = R / CANVAS; x.drawImage(bitmap, place.ox * f, place.oy * f, bitmap.width * place.kx * f, bitmap.height * place.ky * f);
  const d = x.getImageData(0, 0, R, R).data, n = R * R;
  const rgb = new Float32Array(n * 3), alpha = new Float32Array(n), tgt = new Float32Array(n * 5), lum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = d[i * 4 + 3] / 255; alpha[i] = a;
    let l = 0;
    for (let j = 0; j < 3; j++) {
      const v = d[i * 4 + j] / 255; rgb[i * 3 + j] = v; tgt[i * 5 + j] = v * a;
      l += [0.299, 0.587, 0.114][j] * (v * a + BG[j] * (1 - a));
    }
    tgt[i * 5 + 3] = a; lum[i] = l;
  }
  // Gewicht: Kanten zaehlen mehr
  const edge = new Float32Array(n);
  for (let y = 0; y < R; y++) for (let xx = 0; xx < R; xx++) {
    const i = y * R + xx;
    const gx = (lum[y * R + Math.min(R - 1, xx + 1)] - lum[y * R + Math.max(0, xx - 1)]) / 2;
    const gy = (lum[Math.min(R - 1, y + 1) * R + xx] - lum[Math.max(0, y - 1) * R + xx]) / 2;
    edge[i] = Math.hypot(gx, gy);
  }
  const sorted = Float32Array.from(edge).sort(), p99 = sorted[Math.floor(n * 0.99)] + 1e-6;
  let mean = 0; const w8 = new Float32Array(n);
  for (let y = 0; y < R; y++) for (let xx = 0; xx < R; xx++) {
    let m = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = Math.min(R - 1, Math.max(0, y + dy)), x2 = Math.min(R - 1, Math.max(0, xx + dx));
      m = Math.max(m, edge[yy * R + x2]);
    }
    let v = 1 + 2 * Math.min(1, m / p99);
    if (zones.length) {                                            // wichtige Stellen zaehlen mehr, mit weichem Uebergang
      let z = 0; const u = ((xx + 0.5) / f - place.ox) / (place.kx * bitmap.width), q = ((y + 0.5) / f - place.oy) / (place.ky * bitmap.height);
      for (const a of zones) z = Math.max(z, Math.min(1, Math.max(0, 1.15 - Math.hypot((u - (a[0] + a[2]) / 2) / (a[2] - a[0]), (q - (a[1] + a[3]) / 2) / (a[3] - a[1])) * 2) / 0.15));
      v *= 1 + (ZW - 1) * z;
    }
    const hm = hole && alpha[y * R + xx] < 0.5 ? hole.m[Math.min(hole.R - 1, Math.floor((y + 0.5) * hole.R / R)) * hole.R + Math.min(hole.R - 1, Math.floor((xx + 0.5) * hole.R / R))] : 0;
    if (hm === 1) v *= hole.w;
    mean += v; w8[y * R + xx] = hm === 2 ? v * S.cfg.ow : v;
  }
  mean /= n;
  for (let i = 0; i < n; i++) tgt[i * 5 + 4] = w8[i] / mean;
  return { R, rgb, alpha, tgt };
}

// Undurchsichtiges, rechteckiges Bild (Foto, Bild mit Hintergrund): ein einziges Rechteck in der Farbe des Bildrands als unterste Ebene
function backdrop(T) {
  const R = T.R; let x0 = R, y0 = R, x1 = -1, y1 = -1, n = 0;
  for (let y = 0; y < R; y++) for (let x = 0; x < R; x++) if (T.alpha[y * R + x] > 0.5) { n++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (n < 0.985 * (x1 - x0 + 1) * (y1 - y0 + 1)) return null;
  const v = [[], [], []], add = (x, y) => { for (let j = 0; j < 3; j++) v[j].push(T.rgb[(y * R + x) * 3 + j]); };
  for (let x = x0 + 2; x < x1 - 1; x++) { add(x, y0 + 3); add(x, y1 - 3); } for (let y = y0 + 2; y < y1 - 1; y++) { add(x0 + 3, y); add(x1 - 3, y); }
  const col = v.map(a => { a.sort((p, q) => p - q); return Math.min(0.998, Math.max(0.002, a[a.length >> 1])); }), k = CANVAS / R, lg = x => Math.log(x / (1 - x));
  return Float32Array.from([(x0 + x1 + 1) / 2 * k, (y0 + y1 + 1) / 2 * k, Math.log((x1 - x0 + 1) / 2 * k), Math.log((y1 - y0 + 1) / 2 * k), 0, ...col.map(lg), 6, 1]);
}

// ---------------------------------------------------------------- Ablauf

const hyper = (s, soft) => ({ soft, lrPos: 1.0 * s, lrSize: 0.01 * s, lrTh: 0.01 * s, lrCol: 0.03 * s });

async function optimise(T, iters, lrA, lrB, softA, softB, prog) {
  const eng = S.eng;
  eng.setTarget(T.R, T.tgt);
  eng.rebin(hyper(lrA, softA), 8);
  for (let done = 0; done < iters && !S.stop; done += 8) {
    const f = done / iters, s = lrB + (lrA - lrB) * 0.5 * (1 + Math.cos(Math.PI * f));
    const n = Math.min(8, iters - done);
    await eng.trainChunk(n, hyper(s, softA + (softB - softA) * f));
    S.iters += n;
    eng.show(S.view, S.paint, SHARP);
    prog(f);
  }
}

// Fehlerbild im 256er-Raster -> neue Formen dort, wo es am meisten fehlt
async function addShapes(T, labels, count, soft = 0.5, thrF = 1) {
  const eng = S.eng, view = (S.views[T.R] ||= eng.makeView(T.R)), img = await eng.readView(view, soft), n = T.R * T.R;
  const err = new Float32Array(n); let mean = 0, nf = 0;
  for (let i = 0; i < n; i++) {
    let e = 0; const tr = img[i * 4 + 3] - (1 - T.alpha[i]);
    for (let j = 0; j < 3; j++) { const eb = img[i * 4 + j] - T.tgt[i * 5 + j]; e += eb * eb + (eb + tr) * (eb + tr); }
    err[i] = e / 6 * T.tgt[i * 5 + 4];
    if (labels[i] >= 0) { mean += err[i]; nf++; }
  }
  mean /= Math.max(nf, 1);
  const thr = Math.max(4e-4, mean) * thrF, lab = new Int32Array(n);
  for (let i = 0; i < n; i++) lab[i] = (labels[i] >= 0 && err[i] > thr) ? labels[i] : -1;
  const regs = proposeRegions({ w: T.R, h: T.R, labels: lab, weight: err, maxCount: count, minArea: 2, allowRect: false, allowLine: S.line });
  if (!regs.length) return 0;
  const add = regionsToParams(regs, T.R, T.rgb);
  const all = new Float32Array(eng.cpu.length + add.length);
  all.set(eng.cpu); all.set(add, eng.cpu.length);
  eng.uploadParams(all, all.length / NP);
  return add.length / NP;
}

async function prune(T, keep, soft = 0.5) {
  const eng = S.eng;
  if (eng.N <= keep) return;
  eng.setTarget(T.R, T.tgt);
  const g = await eng.evalGrad({ soft });
  const order = Array.from({ length: eng.N }, (_, i) => i).sort((a, b) => g[a * NP + 9] - g[b * NP + 9]);
  const drop = new Set(order.slice(0, eng.N - keep));
  const out = new Float32Array(keep * NP); let o = 0;
  for (let i = 0; i < eng.N; i++) if (!drop.has(i)) { out.set(eng.cpu.subarray(i * NP, i * NP + NP), o); o += NP; }
  eng.uploadParams(out, keep);
}

async function score(T) {
  const img = await S.eng.readView(S.big, SHARP), n = T.R * T.R;
  let all = 0, obj = 0, no = 0, old = 0, nold = 0;
  for (let i = 0; i < n; i++) {
    let e = 0; const tr = img[i * 4 + 3] - (1 - T.alpha[i]);
    for (let j = 0; j < 3; j++) { const eb = img[i * 4 + j] - T.tgt[i * 5 + j]; e += eb * eb + (eb + tr) * (eb + tr); }
    e /= 6; all += e; if (T.alpha[i] > 0.02 || img[i * 4 + 3] < 0.98) { obj += e; no++; }
    if (T.alpha[i] > 0.5) { old += e; nold++; }
  }
  const db = e => 10 * Math.log10(1 / Math.max(e, 1e-12));
  return { all: db(all / n), object: db(obj / Math.max(no, 1)), old: db(old / Math.max(nold, 1)) };
}

// Moegliche Schritte je Form: [cx, cy, rx, ry, Drehung]. Erst einzelne Werte, dann Paare (z. B. nur eine Kante verschieben: Lage und Groesse zugleich)
const MOVES = [];
for (let j = 0; j < 5; j++) for (const d of [-1, 1]) { const m = [0, 0, 0, 0, 0]; m[j] = d; MOVES.push(m); }
for (const [a, b] of [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]) for (const x of [-1, 1]) for (const y of [-1, 1]) if (MOVES.length < 32) { const m = [0, 0, 0, 0, 0]; m[a] = x; m[b] = y; MOVES.push(m); }

// Suche auf dem Ganzzahl-Raster des Spiels: jede Form probiert, ob ein Schritt weiter (Lage, Groesse, Drehung) das Bild verbessert.
// Je Durchgang nur Formen, deren Kacheln sich nicht ueberschneiden, damit der Gewinn je Form exakt messbar ist.
async function intSearch(T, passes) {
  const eng = S.eng, N = eng.N, h = { soft: SHARP }, K = S.grid, nM = MOVES.length, ALL = nM === 32 ? 0xffffffff : (1 << nM) - 1;
  eng.setTarget(T.R, T.tgt);
  const cur = new Float32Array(eng.cpu);
  let g = await eng.evalGrad(h);
  const base = new Float32Array(eng.tileLoss), tx = eng.binInfo.tx, nT = tx * tx;
  const tried = new Uint32Array(N), order = Array.from({ length: N }, (_, i) => i), dv = new Float64Array(5);
  let sd = 4711, accepted = 0, tested = 0;
  const rnd = () => ((sd = (sd * 1664525 + 1013904223) >>> 0) / 4294967296);
  const delta = (i, m, out) => {          // Aenderung der Rechenwerte fuer Schritt m; false = nicht moeglich
    const M = MOVES[m], b = i * NP;
    out[0] = M[0] / K; out[1] = M[1] / K; out[4] = M[4] * Math.PI / 180;
    for (let j = 2; j < 4; j++) { if (!M[j]) { out[j] = 0; continue; } const r = Math.round(Math.exp(cur[b + j]) * K); if (r + M[j] < K) return false; out[j] = Math.log((r + M[j]) / r); }
    return true;
  };
  for (let pass = 0; pass < passes && !S.stop; pass++) {
    for (let i = N - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    const B = eng.binInfo, used = new Uint8Array(nT), props = [];
    for (const i of order) {
      if (B.c1[i] < 0 || tried[i] === (ALL >>> 0)) continue;
      const r0 = Math.max(0, B.r0[i] - 1), r1 = Math.min(tx - 1, B.r1[i] + 1), c0 = Math.max(0, B.c0[i] - 1), c1 = Math.min(tx - 1, B.c1[i] + 1), b = i * NP;
      let free = true;
      for (let r = r0; r <= r1 && free; r++) for (let c = c0; c <= c1; c++) if (used[r * tx + c]) { free = false; break; }
      if (!free) continue;
      let bm = -1, bg = -Infinity;
      for (let m = 0; m < nM; m++) {
        if (tried[i] & (1 << m)) continue;
        if (!delta(i, m, dv)) { tried[i] |= 1 << m; continue; }
        let gain = 0; for (let j = 0; j < 5; j++) gain -= g[b + j] * dv[j];
        if (m >= 10) gain *= 0.25;                                   // Paare bewegen mehr und lohnen seltener
        if (gain > bg) { bg = gain; bm = m; }
      }
      if (bm < 0) continue;
      for (let r = r0; r <= r1; r++) used.fill(1, r * tx + c0, r * tx + c1 + 1);
      delta(i, bm, dv); props.push({ i, m: bm, old: cur.slice(b, b + 5), r0, r1, c0, c1 });
      for (let j = 0; j < 5; j++) cur[b + j] += dv[j];
    }
    if (!props.length) break;
    eng.uploadParams(cur, N);
    g = await eng.evalGrad(h);
    const L = eng.tileLoss;
    for (const p of props) {
      let d = 0;
      for (let r = p.r0; r <= p.r1; r++) for (let c = p.c0; c <= p.c1; c++) d += L[r * tx + c] - base[r * tx + c];
      tested++;
      if (d < -1e-7) { accepted++; tried[p.i] = 0; for (let r = p.r0; r <= p.r1; r++) for (let c = p.c0; c <= p.c1; c++) base[r * tx + c] = L[r * tx + c]; }
      else { cur.set(p.old, p.i * NP); tried[p.i] |= 1 << p.m; }
    }
    if (pass % 8 === 0) { status(`Feinabgleich auf Spielwerte: ${accepted} Verbesserungen ...`); await new Promise(r => setTimeout(r, 0)); }
  }
  eng.uploadParams(cur, N);
  return { accepted, tested };
}

// Halbachsen gleicher Streuung wie eine Ellipse: Rechteck r*0,866, Linie, Dreieck (Breite/Hoehe)
const TO_ELL = { 0: [1, 1], 1: [1 / 0.866, 1 / 0.866], 2: [1 / 0.866, 1 / 27.7], 3: [1 / 1.2247, 1.73828 / 2.1213] };
function asKind(row, k, turn) {
  const q = row.slice(), k0 = Math.floor(q[9]), c0 = k0 === 3 ? 0.2526 * Math.exp(q[3]) : 0;
  q[0] -= Math.sin(q[4]) * c0; q[1] += Math.cos(q[4]) * c0;                 // Schwerpunkt der bisherigen Form
  let a = Math.exp(q[2]) * TO_ELL[k0][0], c = Math.exp(q[3]) * TO_ELL[k0][1];
  if (turn & 1) { q[4] += Math.PI / 2; [a, c] = [c, a]; } if (turn & 2) q[4] += Math.PI;
  q[2] = Math.log(Math.max(1, a / TO_ELL[k][0])); q[3] = Math.log(Math.max(1, c / TO_ELL[k][1])); q[9] = k;
  if (k === 3) { const o = 0.2526 * Math.exp(q[3]); q[0] += Math.sin(q[4]) * o; q[1] -= Math.cos(q[4]) * o; }
  return q;
}

// Proben: jede Probe aendert EINE Form (andere Art, andere Lage im Stapel). Alle uebrigen Formen sind dabei gesperrt, die Probe
// rueckt sich kurz allein zurecht. Gleichzeitig laufen nur Proben, deren Kacheln sich nicht beruehren; so ist der Gewinn je Form
// exakt messbar, und nur echte Verbesserungen werden uebernommen.
async function probe(T, soft, vars, iters, pad, lr, text, dry = false) {
  const eng = S.eng, N = eng.N, h = { soft }, tx = T.R / 8, ts = CANVAS / tx, LOCK = 0.25, total = vars.length;
  eng.setTarget(T.R, T.tgt);
  const rows = [], key = new Float64Array(N); let ord = [];
  for (let i = 0; i < N; i++) { rows.push(eng.cpu.slice(i * NP, i * NP + NP)); key[i] = i; ord.push(i); }
  const pack = (ov) => { const o = new Float32Array(N * NP); ord.forEach((id, p) => { const v = ov?.get(id); o.set(v || rows[id], p * NP); if (!v) o[p * NP + 9] = Math.floor(o[p * NP + 9]) + LOCK; }); return o; };
  eng.uploadParams(pack(), N); await eng.evalGrad(h);
  const base = new Float32Array(eng.tileLoss), B = {}; for (const k of ["r0", "r1", "c0", "c1"]) B[k] = Int32Array.from(eng.binInfo[k]);
  let sd = 99; const rnd = () => ((sd = (sd * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = vars.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [vars[i], vars[j]] = [vars[j], vars[i]]; }
  let queue = vars, rounds = 0, won = 0, tested = 0;
  while (queue.length && !S.stop) {
    const used = new Uint8Array(tx * tx), rest = [], act = [], ov = new Map(), nk = new Map();
    for (const v of queue) {
      const i = v.i;
      if (B.c1[i] < 0 || v.k === Math.floor(rows[i][9])) continue;
      let r0 = B.r0[i], r1 = B.r1[i], c0 = B.c0[i], c1 = B.c1[i];
      if (v.k !== undefined) {                                     // Platz auch fuer die Umrisse der neuen Form reservieren
        v.row = asKind(rows[i], v.k, v.o); const [ex, ey] = extent(v.row, 0), m = 4 * CANVAS / T.R;
        r0 = Math.min(r0, Math.floor((v.row[1] - ey - m) / ts)); r1 = Math.max(r1, Math.floor((v.row[1] + ey + m) / ts)); c0 = Math.min(c0, Math.floor((v.row[0] - ex - m) / ts)); c1 = Math.max(c1, Math.floor((v.row[0] + ex + m) / ts));
      }
      r0 = Math.max(0, r0 - pad); r1 = Math.min(tx - 1, r1 + pad); c0 = Math.max(0, c0 - pad); c1 = Math.min(tx - 1, c1 + pad);
      let free = act.length < 400;
      for (let r = r0; r <= r1 && free; r++) for (let c = c0; c <= c1; c++) if (used[r * tx + c]) { free = false; break; }
      if (!free) { rest.push(v); continue; }
      const k0 = Math.floor(rows[i][9]);
      if (v.k !== undefined) ov.set(i, v.row);
      else {                                                       // Lage im Stapel: ueber/unter die naechste beruehrende Form, ganz nach oben/unten
        const hit = j => j !== i && B.c1[j] >= B.c0[i] && B.c0[j] <= B.c1[i] && B.r1[j] >= B.r0[i] && B.r0[j] <= B.r1[i];
        const p = ord.indexOf(i); let q = -1;
        if (v.z === "up") { for (let t = p + 1; t < N; t++) if (hit(ord[t])) { q = t + 1; break; } }
        else if (v.z === "down") { for (let t = p - 1; t >= 0; t--) if (hit(ord[t])) { q = t; break; } }
        else if (v.z === "top") q = N; else q = 0;
        if (q < 0) continue;
        nk.set(i, ((q > 0 ? key[ord[q - 1]] : -1) + (q < N ? key[ord[q]] : N)) / 2);
        const row = rows[i].slice(); row[9] = k0; ov.set(i, row);
      }
      for (let r = r0; r <= r1; r++) used.fill(1, r * tx + c0, r * tx + c1 + 1);
      act.push({ v, r0, r1, c0, c1 });
    }
    if (!act.length) break;
    const oldKey = nk.size ? key.slice() : null, oldOrd = ord;
    if (nk.size) { for (const [i, k] of nk) key[i] = k; ord = ord.slice().sort((a, b) => key[a] - key[b]); }
    eng.uploadParams(pack(ov), N);
    await eng.trainMany(iters, hyper(lr, soft), 0.3);
    const L = eng.tileLoss, E = bin(eng.cpu, N, T.R, soft), pos = new Int32Array(N); ord.forEach((id, p) => { pos[id] = p; });
    let back = false;
    for (const p of act) {
      const i = p.v.i, q = pos[i]; tested++;
      let ok = !(E.r0[q] < p.r0 || E.r1[q] > p.r1 || E.c0[q] < p.c0 || E.c1[q] > p.c1), d = 0;        // sonst aus dem gemessenen Bereich gewachsen
      if (ok) for (let r = p.r0; r <= p.r1; r++) for (let c = p.c0; c <= p.c1; c++) d += L[r * tx + c] - base[r * tx + c];
      if (dry) { p.v.d = ok ? d : Infinity; if (oldKey) { key[i] = oldKey[i]; back = true; } continue; }
      if (ok && d < -1e-6 * T.R) {
        won++; rows[i] = eng.cpu.slice(q * NP, q * NP + NP); rows[i][9] = Math.floor(rows[i][9]);
        for (let r = p.r0; r <= p.r1; r++) for (let c = p.c0; c <= p.c1; c++) base[r * tx + c] = L[r * tx + c];
        B.r0[i] = E.r0[q]; B.r1[i] = E.r1[q]; B.c0[i] = E.c0[q]; B.c1[i] = E.c1[q];
      } else if (oldKey) { key[i] = oldKey[i]; back = true; }
    }
    if (oldKey) { ord = (back ? oldOrd.slice().sort((a, b) => key[a] - key[b]) : ord); ord.forEach((id, p) => { key[id] = p; }); }
    queue = rest; rounds++;
    if (rounds % 4 === 0 && !dry) status(`${text}: ${Math.round(100 * (1 - rest.length / total))} %, ${won} Formen passen besser ...`);
  }
  const out = new Float32Array(N * NP); ord.forEach((id, p) => { out.set(rows[id], p * NP); out[p * NP + 9] = Math.floor(rows[id][9]); });
  eng.uploadParams(out, N);
  return { won, tested, rounds };
}

// kinds: erlaubte Formen (0 Ellipse, 1 Rechteck, 3 Dreieck). Gestartet wird mit Ellipsen; die anderen kommen nur ueber den gemessenen Tausch hinein
export async function generate(N, kinds = [0, 1, 3], allowLine = false) {
  if (S.running || !S.bitmap) return;
  S.line = allowLine;
  HI = +(Q.get("hi") || document.querySelector("[name=quality]:checked").value || 1200);
  S.grid = +(Q.get("qg") || ($("grid").checked ? 2 : 1));
  S.running = true; S.stop = false; S.result = null; S.iters = 0; S.log = []; S.labels = {};
  $("start").textContent = "Stopp"; document.body.classList.add("running"); $("outframe").classList.add("has"); $("hint").textContent = ""; $("save").disabled = true; $("download").disabled = true;
  const t0 = performance.now(), eng = S.eng;
  const mark = m => { S.log.push(`${((performance.now() - t0) / 1000).toFixed(2)} s  ${m}`); };
  try {
    status("Bild wird vorbereitet ...");
    const num = (k, d) => +(Q.get(k) ?? d);
    // Aufwand je Qualitaetsstufe; alles laesst sich zum Messen ueber die Adresse ueberschreiben
    const lvl = HI >= 3000 ? 2 : HI >= 600 ? 1 : 0;
    const C = S.cfg = {
      margin: num("margin", 0.04), crop: num("crop", 1), kc: num("kc", 28), over: num("over", 1.15), fgA: num("fg", 0.3),
      pc: num("pc", [8, 24, 40][lvl]), pi: num("pi", 48), ps: num("ps", 0.08), pr: num("pr", N > 250 ? 768 : 512), pl: num("pl", 0.6),       // Umverteilen im kleinen Raster
      sw: Q.get("sw") ?? ["k", N > 300 ? "k" : "kz", "kzk"][lvl], swi: num("swi", [12, 12, 24][lvl]), z4: num("z4", lvl === 2 ? 1 : 0),                       // Proben: k = Formentausch, z = Stapelfolge
      ow: num("ow", 8), hw: num("hw", 4),                                                                                                                       // Gewicht schmaler Loecher
      relo: num("relo", 4), reloShare: num("rs", 0.06), reloR: num("rr", 768), lr0: num("lr0", 0.25), polish: num("polish", 0.5),
      isearch: num("is", [100, 350, 900][lvl]), clr: num("clr", 0.003) };
    S.place = placement(S.bitmap, C.margin, C.crop > 0);
    const T = {}; let hole = null;
    for (const R of [512, 256, 384, 768, 1400]) {
      T[R] = makeTarget(S.bitmap, R, S.place, S.zones, hole);
      // Loecher zaehlen mehr, ausser bei Strichzeichnungen: die bestehen fast nur aus Zwischenraeumen
      if (R === 512 && C.hw > 1) { const m = holeMask(T[R].alpha, R, 0.025 * R), nh = m.reduce((q, v) => q + (v === 1), 0), no = T[R].alpha.reduce((q, v) => q + (v > 0.5), 0); hole = { R, m, w: 1 + (C.hw - 1) * Math.max(0, 1 - nh / (0.25 * no + 1)) }; T[R] = makeTarget(S.bitmap, R, S.place, S.zones, hole); }
    }
    const labelsOf = R => {
      if (S.labels[R]) return S.labels[R];
      const D = T[R], m = R * R, f2 = new Uint8Array(m);
      for (let i = 0; i < m; i++) f2[i] = D.alpha[i] > C.fgA ? 1 : 0;
      return (S.labels[R] = colorLabels(D.rgb, f2, m, C.kc).labels);
    };
    const A = T[256], labels = labelsOf(256);
    const regs = proposeRegions({ w: 256, h: 256, labels, maxCount: Math.round(N * 0.5), minArea: 2, allowRect: false, allowLine: S.line });
    if (!regs.length) throw new Error("Das Bild ist leer oder vollständig durchsichtig.");
    const first = regionsToParams(regs, 256, A.rgb), back = kinds.includes(1) ? backdrop(T[768]) : null;
    if (back) { const all = new Float32Array(first.length + NP); all.set(back); all.set(first, NP); eng.uploadParams(all, all.length / NP); mark("Untergrund als ein Rechteck"); }
    else eng.uploadParams(first, regs.length);
    mark(`Start: ${regs.length} Formen aus Farbflächen`);
    const total = 64 * 4 + 48 * 3 + 64 + HI + C.pc * C.pi + 96 * C.sw.length + 24;
    let base = 0;
    const step = async (R, it, a, b, s0, s1, text) => {
      if (S.stop || it <= 0) return;
      status(`${text}: ${eng.N} Formen ...`);
      const b0 = base; await optimise(T[R], it, a, b, s0, s1, f => bar((b0 + f * it) / total)); base += it;
    };
    // Nachlegen: Fehler im Raster R suchen und dort Formen setzen, bis das Ziel erreicht ist (Schwelle sinkt schrittweise)
    const grow = async (R, goal, soft = 0.4) => {
      goal = Math.min(Math.round(goal), eng.maxN - 8);
      for (const f of [1, 0.4, 0.1, 0]) {
        if (S.stop || eng.N >= goal - 2) break;
        const k = await addShapes(T[R], labelsOf(R), goal - eng.N, soft, f);
        if (k) mark(`Raster ${R}: +${k} Formen -> ${eng.N}`);
      }
    };
    const cut = async (R, keep, soft) => { if (S.stop) return; await prune(T[R], Math.min(eng.N, Math.round(keep)), soft); mark(`ausgedünnt auf ${eng.N}`); };
    // Aufbau: grob anfangen, Raster verfeinern, dabei auf 115 % der Zielzahl wachsen
    await step(256, 64, 2.0, 0.6, 1.0, 0.8, "Aufbau"); await grow(256, N * 0.75, 0.5);
    await step(256, 64, 2.0, 0.6, 1.0, 0.8, "Aufbau"); await grow(256, N * 0.95, 0.5);
    await step(384, 64, 2.0, 0.6, 1.0, 0.8, "Aufbau"); await grow(384, N * 1.05, 0.5);
    await step(384, 64, 2.0, 0.6, 0.9, 0.7, "Aufbau"); await grow(512, N * C.over);
    await step(512, 48, 1.0, 0.5, 0.8, 0.6, "Optimierung");
    await cut(512, N * 1.03, 0.5); await grow(512, N * C.over);
    await step(512, 48, 1.0, 0.5, 0.7, 0.5, "Optimierung");
    await cut(768, N * 1.03, 0.4); await grow(768, N * 1.15);
    await step(768, 48, 0.6, 0.3, 0.6, 0.45, "Details");
    await cut(768, N * 1.0, 0.4); await grow(768, N * 1.1);
    await step(768, 64, 0.6, 0.25, 0.5, 0.4, "Details");
    await cut(1400, N, SHARP);
    // Umverteilen im kleinen Raster: billig, deshalb viele Runden
    if (C.pc > 0) {
      const R = C.pr, sf = 0.4;
      for (let r = 0; r < C.pc && !S.stop; r++) {
        await cut(R, N * (1 - C.ps * (1 - 0.7 * r / C.pc)), sf); await grow(R, N, sf);
        await step(R, C.pi, C.pl, C.pl * 0.3, sf, sf, "Umverteilen");
      }
    }
    // Proben: jede Form darf sich verbessern (andere Art, andere Lage im Stapel), danach ruecken alle gemeinsam nach
    for (const m of kinds.length > 1 || C.sw.includes("z") ? C.sw : "") {
      if (S.stop || (m === "k" && kinds.length < 2)) continue;
      const v = [], P2 = T[C.pr], what = m === "k" ? "Formentausch" : "Stapelfolge";
      if (m === "k") {
        const tri = [];
        for (let i = 0; i < eng.N; i++) { const k0 = Math.floor(eng.cpu[i * NP + 9]); for (const k of kinds) if (k !== k0) for (let o = 0; o < (k === 3 ? 4 : 1); o++) (k === 3 ? tri : v).push({ i, k, o }); }
        // Dreieck: alle vier Drehungen erst ohne Nachruecken messen, nur die beste wird eingepasst
        if (tri.length) { await probe(P2, 0.4, tri, 0, 1, 0, what, true); const best = new Map(); for (const x of tri) if (!(best.get(x.i)?.d <= x.d)) best.set(x.i, x); v.push(...best.values()); }
      } else for (let i = 0; i < eng.N; i++) for (const z of C.z4 ? ["up", "down", "top", "bottom"] : ["up", "down"]) v.push({ i, z });
      const w = await probe(P2, 0.4, v, C.swi, 2, 0.6, what); mark(`${what}: ${w.won} von ${w.tested} Proben besser, ${w.rounds} Durchgänge`);
      await step(C.pr, 96, 0.6, 0.15, 0.4, 0.4, "Angleichen");
    }
    // Schaerfen in voller Aufloesung mit harten Kanten, so wie das Spiel zeichnet.
    // Dabei mehrmals umverteilen: die nutzlosesten Formen fliegen raus und kommen dorthin, wo noch am meisten fehlt.
    const nRelo = HI >= 600 ? C.relo : 0, seg = nRelo ? Math.floor(HI * (1 - C.polish) / nRelo) : 0;
    for (let r = 0; r < nRelo && !S.stop; r++) {
      await step(1400, seg, C.lr0, C.lr0 * 0.6, 0.4, SHARP, `Schärfen ${r + 1}/${nRelo + 1}`);
      await cut(1400, N * (1 - C.reloShare), SHARP); await grow(C.reloR, N, 0.3);
    }
    await step(1400, HI - seg * nRelo, C.lr0, 0.02, 0.4, SHARP, "Feinschliff");
    if (eng.N > N) { await prune(T[1400], N, SHARP); mark(`ausgedünnt auf ${eng.N}`); }
    // Aufraeumen: Formen, die nichts beitragen (verdeckt oder ausserhalb), entfernen
    if (!S.stop) {
      eng.setTarget(1400, T[1400].tgt);
      const g = await eng.evalGrad({ soft: SHARP }), keepIdx = [];
      for (let i = 0; i < eng.N; i++) if (g[i * NP + 9] > 1e-9) keepIdx.push(i);
      if (keepIdx.length < eng.N && keepIdx.length > 0) {
        const out = new Float32Array(keepIdx.length * NP);
        keepIdx.forEach((i, o) => out.set(eng.cpu.subarray(i * NP, i * NP + NP), o * NP));
        mark(`aufgeräumt: ${eng.N - keepIdx.length} wirkungslose Formen entfernt`);
        eng.uploadParams(out, keepIdx.length);
      }
    }
    if (Q.has("mess")) { const s0 = await score(T[1400]); mark(`vor Runden: ${s0.object.toFixed(2)} dB`); }
    mark("Optimierung fertig");
    // Runden auf das Raster des Spiels; danach sucht der Feinabgleich je Form bessere Nachbarwerte
    eng.uploadParams(quantise(eng.cpu, eng.N), eng.N);
    eng.setTarget(1400, T[1400].tgt); eng.rebin({ soft: SHARP }, 0);
    if (Q.has("mess")) { const s0 = await score(T[1400]); mark(`nach Runden: ${s0.object.toFixed(2)} dB`); }
    if (C.isearch > 0 && !S.stop) {
      const r = await intSearch(T[1400], C.isearch);
      mark(`Feinabgleich: ${r.accepted} von ${r.tested} Versuchen verbessert`);
      if (Q.has("mess")) { const s0 = await score(T[1400]); mark(`nach Feinabgleich: ${s0.object.toFixed(2)} dB`); }
      eng.setTarget(1400, T[1400].tgt); eng.rebin({ soft: SHARP }, 0);
    }
    for (let i = 0; i < 3 && C.clr > 0; i++) await eng.trainChunk(8, { soft: SHARP, lrPos: 0, lrSize: 0, lrTh: 0, lrCol: C.clr * (1 - i / 3) });
    S.iters += 24;
    eng.show(S.view, S.paint, SHARP);
    const sc = await score(T[1400]);
    S.result = toJson(eng.cpu, eng.N);
    const secs = (performance.now() - t0) / 1000;
    mark(`fertig: ${eng.N} Formen, ${S.iters} Schritte`);
    S.summary = { seconds: secs, layers: eng.N, iters: S.iters, psnrAll: sc.all, psnrObject: sc.object, psnrOld: sc.old, pairs: eng.pairs, stopped: S.stop };
    bar(1);
    status(`${S.stop ? "Gestoppt" : "Fertig"} in ${secs.toFixed(1)} s · ${eng.N} Ebenen · Bildtreue ${sc.object.toFixed(1)} dB`);
    $("save").disabled = false; $("download").disabled = false;
  } catch (e) {
    console.error(e); status("Fehler: " + e.message); S.error = String(e.stack || e);
  }
  S.running = false; $("start").textContent = "Erzeugen"; document.body.classList.remove("running");
}

// ---------------------------------------------------------------- Spielformat

function quantise(p, N) {
  // Raster des Spiels: ganze Zahlen; mit feinem Raster (S.grid = 2) halbe Schritte, die Datei wird dann doppelt so gross geschrieben.
  // Versuchsschalter qm: welche Werte gerundet werden (1 Lage, 2 Groesse, 4 Drehung)
  const qm = +(Q.get("qm") ?? 7), k = S.grid;
  const q = new Float32Array(p.subarray(0, N * NP));
  for (let i = 0; i < N; i++) {
    const b = i * NP;
    if (qm & 1) { q[b] = Math.round(q[b] * k) / k; q[b + 1] = Math.round(q[b + 1] * k) / k; }
    if (qm & 2) { q[b + 2] = Math.log(Math.max(1, Math.round(Math.exp(q[b + 2]) * k)) / k); q[b + 3] = Math.log(Math.max(1, Math.round(Math.exp(q[b + 3]) * k)) / k); }
    if (qm & 4) q[b + 4] = Math.round(q[b + 4] * 180 / Math.PI) * Math.PI / 180;
  }
  return q;
}

function toJson(p, N) {
  const K = S.grid, shapes = [{ type: 1, data: [0, 0, CANVAS * K, CANVAS * K], color: [64, 40, 40, 0], score: 0 }];
  for (let i = 0; i < N; i++) {
    const b = i * NP, deg = ((Math.round(p[b + 4] * 180 / Math.PI) % 360) + 360) % 360;
    const sh = { type: 16,
      data: [Math.round(p[b] * K), Math.round(p[b + 1] * K), Math.max(1, Math.round(Math.exp(p[b + 2]) * K)), Math.max(1, Math.round(Math.exp(p[b + 3]) * K)), deg],
      color: [5, 6, 7].map(j => Math.round(sig(p[b + j]) * 255)).concat(Math.round((A_MIN + (A_MAX - A_MIN) * sig(p[b + 8])) * 255)),
      score: 0 };
    const kind = Math.round(p[b + 9]);
    if (kind === 1) sh.vinyl = "PrimitivesA_kvadrat_1"; else if (kind === 2) sh.vinyl = "PrimitivesA_Lineart_1"; else if (kind === 3) sh.vinyl = "PrimitivesA_treugolnik_1";
    shapes.push(sh);
  }
  return JSON.stringify({ shapes }, null, 2);
}

// Name aus dem Feld, ohne Zeichen, die Windows in Dateinamen nicht erlaubt
const cleanName = () => ($("name").value.replace(/[\\/:*?"<>|\x00-\x1f]/g, "").replace(/\.+$/, "").trim() || "sticker");
const fileName = () => `${cleanName()}.gen${S.summary?.layers ?? 0}.json`;

function download() {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([S.result], { type: "application/json" }));
  a.download = fileName(); a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// Speichern im Spielordner: jedes Mal das Speichern-Fenster zeigen. Der Browser merkt sich ueber die Kennung
// den zuletzt benutzten Ordner und oeffnet das Fenster beim naechsten Mal wieder dort.
async function saveToGame() {
  if (!window.showSaveFilePicker) { $("hint").textContent = "Dieser Browser kann nicht direkt in Ordner schreiben. Bitte „Datei herunterladen“ nehmen."; return; }
  try {
    const fh = await window.showSaveFilePicker({ id: "carxsticker", suggestedName: fileName(), types: [{ description: "CarX-Sticker", accept: { "application/json": [".json"] } }] });
    const w = await fh.createWritable();
    await w.write(S.result); await w.close();
    localStorage.setItem("saved", "1"); $("pathbox").open = false;   // Weg zum Ordner ist jetzt bekannt
    $("hint").textContent = `Gespeichert: ${fh.name} – im Spiel: Livery-Editor → Custom Stickers → „Import generated sticker“.`;
  } catch (e) {
    if (e.name !== "AbortError") $("hint").textContent = "Speichern im Ordner ging nicht (" + e.message + "). Bitte „Datei herunterladen“ nehmen und die Datei in den Spielordner legen.";
  }
}

// ---------------------------------------------------------------- Oberflaeche

async function setImage(blob, name) {
  try { S.bitmap = await createImageBitmap(blob); } catch { status("Diese Datei ist kein lesbares Bild. Bitte PNG, JPG oder WebP nehmen."); return; }
  S.name = (name || "sticker").replace(/\.[^.]+$/, ""); $("name").value = S.name;
  const c = $("src"), x = c.getContext("2d");
  x.fillStyle = `rgb(${S.paint.map(v => Math.round(v * 255)).join(",")})`; x.fillRect(0, 0, c.width, c.height);
  S.place = placement(S.bitmap, 0.04);                                       // gleiche Lage wie beim Rechnen
  const { kx, ky, ox, oy } = S.place;
  x.imageSmoothingQuality = "high"; x.drawImage(S.bitmap, ox, oy, S.bitmap.width * kx, S.bitmap.height * ky);
  if (!Q.has("zone")) S.zones = []; drawZones();
  const d = $("drop"); d.classList.add("has"); d.removeAttribute("role"); d.removeAttribute("tabindex"); d.setAttribute("aria-label", "Vorlage. Mit der Maus wichtige Stellen einkreisen.");
  $("swap").hidden = false; $("tip").hidden = false; $("start").disabled = false;
  status("Bereit. „Erzeugen“ drücken.");
}

// Wichtige Stellen: Kreise auf der Vorlage, gespeichert als Anteile des Bildes [x0, y0, x1, y1]
function drawZones(live = null) {
  const box = $("zones"), p = S.place; box.textContent = "";
  const pc = (z, a, o) => 100 * (o + z * (a ? p.ky * S.bitmap.height : p.kx * S.bitmap.width)) / CANVAS;
  for (const [i, z] of [...S.zones, ...(live ? [live] : [])].entries()) {
    const e = document.createElement("div"); e.className = "zone";
    e.style.left = pc(z[0], 0, p.ox) + "%"; e.style.top = pc(z[1], 1, p.oy) + "%"; e.style.width = pc(z[2], 0, p.ox) - pc(z[0], 0, p.ox) + "%"; e.style.height = pc(z[3], 1, p.oy) - pc(z[1], 1, p.oy) + "%";
    if (z !== live) { const b = document.createElement("button"); b.type = "button"; b.textContent = "×"; b.setAttribute("aria-label", "Markierung entfernen"); b.onclick = () => { S.zones.splice(i, 1); drawZones(); }; e.append(b); }
    box.append(e);
  }
}
function zoneInput(drop) {
  let from = null, live = null;
  const at = e => { const r = drop.getBoundingClientRect(), p = S.place, cl = v => Math.min(1, Math.max(0, v));
    return [cl(((e.clientX - r.left) / r.width * CANVAS - p.ox) / (p.kx * S.bitmap.width)), cl(((e.clientY - r.top) / r.height * CANVAS - p.oy) / (p.ky * S.bitmap.height))]; };
  drop.addEventListener("pointerdown", e => { if (!S.bitmap || S.running || e.button || e.target.closest("button")) return; from = at(e); drop.setPointerCapture(e.pointerId); e.preventDefault(); });
  drop.addEventListener("pointermove", e => { if (!from) return; const q = at(e); live = [Math.min(from[0], q[0]), Math.min(from[1], q[1]), Math.max(from[0], q[0]), Math.max(from[1], q[1])]; drawZones(live); });
  const end = () => { if (!from) return; if (live && live[2] - live[0] > 0.02 && live[3] - live[1] > 0.02) { S.zones.push(live); status("Markiert. Dort landen beim Erzeugen mehr Ebenen."); } from = live = null; drawZones(); };
  drop.addEventListener("pointerup", end); drop.addEventListener("pointercancel", end);
}

async function main() {
  S.paint = [190 / 255, 30 / 255, 30 / 255];
  $("path").textContent = GAME_PATH; $("pathbox").open = !localStorage.getItem("saved");
  $("copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(GAME_PATH); $("copy").textContent = "Kopiert"; } catch { $("copy").textContent = "Bitte von Hand kopieren"; }
    setTimeout(() => { $("copy").textContent = "Pfad kopieren"; }, 2000);
  });
  const q = new URLSearchParams(location.search);
  if (q.has("test")) {
    const { selfTest } = await import("./selftest.js?v=9");
    const lines = []; S.test = lines;
    try { S.testOk = await selfTest(m => { lines.push(m); status(lines.join(" | ")); }); } catch (e) { lines.push("Fehler: " + (e.stack || e)); S.testOk = false; }
    $("hint").textContent = lines.join("\n");
    return;
  }
  try {
    S.eng = await Engine.create($("out"));
    S.view = S.eng.makeView(CANVAS); S.big = S.view; S.views = {};
  } catch (e) { status(e.message); S.error = e.message; return; }
  status("Bereit für ein Bild.");
  const drop = $("drop"), file = $("file");
  drop.addEventListener("click", () => { if (!S.bitmap) file.click(); }); $("swap").addEventListener("click", () => file.click()); zoneInput(drop);
  drop.addEventListener("keydown", e => { if (S.bitmap) return; if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } });
  file.addEventListener("change", () => { if (file.files[0]) setImage(file.files[0], file.files[0].name); file.value = ""; });
  addEventListener("dragover", e => { e.preventDefault(); document.body.classList.add("drag"); });
  addEventListener("dragleave", e => { if (!e.relatedTarget) document.body.classList.remove("drag"); });
  addEventListener("drop", e => { e.preventDefault(); document.body.classList.remove("drag"); const f = e.dataTransfer.files[0]; if (f) setImage(f, f.name); });
  addEventListener("paste", e => { const f = [...e.clipboardData.files][0]; if (f) setImage(f, f.name || "sticker"); });
  $("start").addEventListener("click", () => {
    if (S.running) { S.stop = true; return; }
    generate(Math.min(3000, Math.max(10, +$("layers").value || 900)), KINDS[$("shapes").value]);
  });
  $("layerSlider").addEventListener("input", () => { $("layers").value = $("layerSlider").value; });
  $("layers").addEventListener("input", () => { $("layerSlider").value = $("layers").value; });
  $("download").addEventListener("click", download);
  $("save").addEventListener("click", saveToGame);
  if (q.has("auto")) {
    const r = await fetch(q.get("auto")); await setImage(await r.blob(), q.get("auto").split("/").pop());
    await generate(Math.max(10, Math.min(3000, +(q.get("n") || 900))), KINDS[q.get("shapes") || "mix"], q.get("lines") === "1");
  }
}
main();
