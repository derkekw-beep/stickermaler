import { Engine, CANVAS, A_MIN, A_MAX, NP } from "./gpu.js?v=8";
import { colorLabels, proposeRegions, regionsToParams } from "./init.js?v=8";

const $ = id => document.getElementById(id);
const BG = [64 / 255, 40 / 255, 40 / 255];          // Untergrund, auf dem das Spiel den Sticker anlegt
const GAME_PATH = "%USERPROFILE%\\AppData\\LocalLow\\CarX Technologies\\CarX Drift Racing Online 2\\Generated_Stickers";
const sig = x => 1 / (1 + Math.exp(-x));
let HI = 1200;
const SHARP = 0.3;                                  // Kantenschaerfe wie im Spiel (in Pixeln des 1400er-Rasters)
const Q = new URLSearchParams(location.search);
const S = { bitmap: null, name: "sticker", eng: null, view: null, ana: null, running: false, stop: false, result: null, log: [] };
window.__sm = S;

function status(t) { $("status").textContent = t; }
function bar(f) { $("bar").style.width = (100 * Math.min(1, f)).toFixed(1) + "%"; }

// ---------------------------------------------------------------- Zielbild

// Bild seitenrichtig in ein Quadrat R x R einpassen. Liefert gerade Farben, Alpha und die 5 Werte je Pixel fuer die Grafikkarte.
function makeTarget(bitmap, R, margin = 0) {
  const c = new OffscreenCanvas(R, R), x = c.getContext("2d", { willReadFrequently: true });
  x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high";
  const k = R * (1 - 2 * margin) / Math.max(bitmap.width, bitmap.height), w = bitmap.width * k, h = bitmap.height * k;
  x.drawImage(bitmap, (R - w) / 2, (R - h) / 2, w, h);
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
    const v = 1 + 2 * Math.min(1, m / p99); w8[y * R + xx] = v; mean += v;
  }
  mean /= n;
  for (let i = 0; i < n; i++) tgt[i * 5 + 4] = w8[i] / mean;
  return { R, rgb, alpha, tgt };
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
async function addShapes(T, labels, count, allowRect, soft = 0.5, thrF = 1) {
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
  const regs = proposeRegions({ w: T.R, h: T.R, labels: lab, weight: err, maxCount: count, minArea: 2, allowRect: allowRect ? S.cfg.rectBias : false, allowLine: S.line });
  if (!regs.length) return 0;
  const add = regionsToParams(regs, T.R, T.rgb);
  const all = new Float32Array(eng.cpu.length + add.length);
  all.set(eng.cpu); all.set(add, eng.cpu.length);
  eng.uploadParams(all, all.length / NP);
  return regs.length;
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

// Suche auf dem Ganzzahl-Raster des Spiels: jede Form probiert, ob eine Stelle weiter (Lage oder Groesse) das Bild verbessert.
// Je Durchgang nur Formen, deren Kacheln sich nicht ueberschneiden, damit der Gewinn je Form exakt messbar ist.
async function intSearch(T, passes) {
  const eng = S.eng, N = eng.N, h = { soft: SHARP }, K = S.grid;
  eng.setTarget(T.R, T.tgt);
  const cur = new Float32Array(eng.cpu);
  let g = await eng.evalGrad(h);
  const base = new Float32Array(eng.tileLoss), tx = eng.binInfo.tx, nT = tx * tx;
  const tried = new Uint8Array(N), order = Array.from({ length: N }, (_, i) => i);
  let sd = 4711, accepted = 0, tested = 0;
  const rnd = () => ((sd = (sd * 1664525 + 1013904223) >>> 0) / 4294967296);
  const stepOf = (i, m) => {            // m: 0..7 = (cx, cy, rx, ry) x (-, +)
    const j = m >> 1, dir = (m & 1) ? 1 : -1, b = i * NP;
    if (j < 2) return dir / K;
    const r = Math.round(Math.exp(cur[b + j]) * K);
    return r + dir < K ? 0 : Math.log((r + dir) / r);
  };
  for (let pass = 0; pass < passes && !S.stop; pass++) {
    for (let i = N - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    const B = eng.binInfo, used = new Uint8Array(nT), props = [];
    for (const i of order) {
      if (B.c1[i] < 0 || tried[i] === 255) continue;
      let bm = -1, bg = -Infinity;
      for (let m = 0; m < 8; m++) {
        if (tried[i] & (1 << m)) continue;
        const d = stepOf(i, m); if (d === 0) { tried[i] |= 1 << m; continue; }
        const gain = -g[i * NP + (m >> 1)] * d;
        if (gain > bg) { bg = gain; bm = m; }
      }
      if (bm < 0) continue;
      const r0 = Math.max(0, B.r0[i] - 1), r1 = Math.min(tx - 1, B.r1[i] + 1), c0 = Math.max(0, B.c0[i] - 1), c1 = Math.min(tx - 1, B.c1[i] + 1);
      let free = true;
      for (let r = r0; r <= r1 && free; r++) for (let c = c0; c <= c1; c++) if (used[r * tx + c]) { free = false; break; }
      if (!free) continue;
      for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) used[r * tx + c] = 1;
      const j = bm >> 1, b = i * NP;
      props.push({ i, m: bm, j, old: cur[b + j], r0, r1, c0, c1 });
      cur[b + j] += stepOf(i, bm);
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
      else { cur[p.i * NP + p.j] = p.old; tried[p.i] |= 1 << p.m; }
    }
    if (pass % 8 === 0) { status(`Feinabgleich auf Spielwerte: ${accepted} Verbesserungen ...`); await new Promise(r => setTimeout(r, 0)); }
  }
  eng.uploadParams(cur, N);
  return { accepted, tested };
}

export async function generate(N, allowRect, allowLine = true) {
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
    const C = S.cfg = {
      margin: +(Q.get("margin") ?? 0.04), relo: +(Q.get("relo") ?? 4), reloShare: +(Q.get("rs") ?? 0.06), reloR: +(Q.get("rr") ?? 768),
      isearch: +(Q.get("is") ?? (HI >= 3000 ? 400 : HI >= 600 ? 150 : 60)), clr: +(Q.get("clr") ?? 0.003), rectBias: +(Q.get("rb") ?? 0.5),
      lr0: +(Q.get("lr0") ?? 0.25), polish: +(Q.get("polish") ?? 0.5), fgA: +(Q.get("fg") ?? 0.3) };
    const T = {}; for (const R of [256, 384, 512, 768, 1400]) T[R] = makeTarget(S.bitmap, R, C.margin);
    const labelsOf = R => {
      if (S.labels[R]) return S.labels[R];
      const D = T[R], m = R * R, f2 = new Uint8Array(m);
      for (let i = 0; i < m; i++) f2[i] = D.alpha[i] > C.fgA ? 1 : 0;
      return (S.labels[R] = colorLabels(D.rgb, f2, m).labels);
    };
    const A = T[256], labels = labelsOf(256);
    const regs = proposeRegions({ w: 256, h: 256, labels, maxCount: Math.round(N * 0.5), minArea: 2, allowRect: allowRect ? S.cfg.rectBias : false, allowLine: S.line });
    if (!regs.length) throw new Error("Das Bild ist leer oder vollständig durchsichtig.");
    eng.uploadParams(regionsToParams(regs, 256, A.rgb), regs.length);
    mark(`Start: ${regs.length} Formen aus Farbflächen`);
    const total = 64 * 4 + 48 * 3 + 64 + HI + 24;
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
        const k = await addShapes(T[R], labelsOf(R), goal - eng.N, allowRect, soft, f);
        if (k) mark(`Raster ${R}: +${k} Formen -> ${eng.N}`);
      }
    };
    const cut = async (R, keep, soft) => { if (S.stop) return; await prune(T[R], Math.min(eng.N, Math.round(keep)), soft); mark(`ausgedünnt auf ${eng.N}`); };
    // Aufbau: grob anfangen, Raster verfeinern, dabei auf 115 % der Zielzahl wachsen
    await step(256, 64, 2.0, 0.6, 1.0, 0.8, "Aufbau"); await grow(256, N * 0.75, 0.5);
    await step(256, 64, 2.0, 0.6, 1.0, 0.8, "Aufbau"); await grow(256, N * 0.95, 0.5);
    await step(384, 64, 2.0, 0.6, 1.0, 0.8, "Aufbau"); await grow(384, N * 1.05, 0.5);
    await step(384, 64, 2.0, 0.6, 0.9, 0.7, "Aufbau"); await grow(512, N * 1.15);
    await step(512, 48, 1.0, 0.5, 0.8, 0.6, "Optimierung");
    await cut(512, N * 1.03, 0.5); await grow(512, N * 1.15);
    await step(512, 48, 1.0, 0.5, 0.7, 0.5, "Optimierung");
    await cut(768, N * 1.03, 0.4); await grow(768, N * 1.15);
    await step(768, 48, 0.6, 0.3, 0.6, 0.45, "Details");
    await cut(768, N * 1.0, 0.4); await grow(768, N * 1.1);
    await step(768, 64, 0.6, 0.25, 0.5, 0.4, "Details");
    await cut(1400, N, SHARP);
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
    if (kind === 1) sh.vinyl = "PrimitivesA_kvadrat_1"; else if (kind === 2) sh.vinyl = "PrimitivesA_Lineart_1";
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
  const k = c.width * 0.92 / Math.max(S.bitmap.width, S.bitmap.height), w = S.bitmap.width * k, h = S.bitmap.height * k;   // gleicher Rand wie beim Rechnen
  x.imageSmoothingQuality = "high"; x.drawImage(S.bitmap, (c.width - w) / 2, (c.height - h) / 2, w, h);
  $("drop").classList.add("has"); $("start").disabled = false;
  status("Bereit. „Erzeugen“ drücken.");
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
    const { selfTest } = await import("./selftest.js?v=8");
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
  drop.addEventListener("click", () => file.click());
  drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } });
  file.addEventListener("change", () => file.files[0] && setImage(file.files[0], file.files[0].name));
  addEventListener("dragover", e => { e.preventDefault(); document.body.classList.add("drag"); });
  addEventListener("dragleave", e => { if (!e.relatedTarget) document.body.classList.remove("drag"); });
  addEventListener("drop", e => { e.preventDefault(); document.body.classList.remove("drag"); const f = e.dataTransfer.files[0]; if (f) setImage(f, f.name); });
  addEventListener("paste", e => { const f = [...e.clipboardData.files][0]; if (f) setImage(f, f.name || "sticker"); });
  $("start").addEventListener("click", () => {
    if (S.running) { S.stop = true; return; }
    const v = $("shapes").value;
    generate(Math.min(3000, Math.max(10, +$("layers").value || 900)), v === "all" || v === "rect", v === "all" || v === "eline");
  });
  $("layerSlider").addEventListener("input", () => { $("layers").value = $("layerSlider").value; });
  $("layers").addEventListener("input", () => { $("layerSlider").value = $("layers").value; });
  $("download").addEventListener("click", download);
  $("save").addEventListener("click", saveToGame);
  if (q.has("auto")) {
    const r = await fetch(q.get("auto")); await setImage(await r.blob(), q.get("auto").split("/").pop());
    await generate(Math.max(10, Math.min(3000, +(q.get("n") || 900))), q.get("shapes") === "rect", q.get("lines") === "1");
  }
}
main();
