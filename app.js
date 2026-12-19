import { Engine, CANVAS, A_MIN, A_MAX, NP } from "./gpu.js?v=6";
import { colorLabels, proposeRegions, regionsToParams } from "./init.js?v=6";

const $ = id => document.getElementById(id);
const BG = [64 / 255, 40 / 255, 40 / 255];          // Untergrund, auf dem das Spiel den Sticker anlegt
const GAME_PATH = "%USERPROFILE%\\AppData\\LocalLow\\CarX Technologies\\CarX Drift Racing Online 2\\Generated_Stickers";
const sig = x => 1 / (1 + Math.exp(-x));
let HI = 1200; const QR = +(new URLSearchParams(location.search).get('qr') || 2);
const SHARP = 0.3;                                  // Kantenschaerfe wie im Spiel (in Pixeln des 1400er-Rasters)
const Q = new URLSearchParams(location.search);
const S = { bitmap: null, name: "sticker", eng: null, view: null, ana: null, running: false, stop: false, result: null, log: [] };
window.__sm = S;

function status(t) { $("status").textContent = t; }
function bar(f) { $("bar").style.width = (100 * Math.min(1, f)).toFixed(1) + "%"; }

// ---------------------------------------------------------------- Zielbild

// Bild seitenrichtig in ein Quadrat R x R einpassen. Liefert gerade Farben, Alpha und die 5 Werte je Pixel fuer die Grafikkarte.
function makeTarget(bitmap, R) {
  const c = new OffscreenCanvas(R, R), x = c.getContext("2d", { willReadFrequently: true });
  x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high";
  const k = R / Math.max(bitmap.width, bitmap.height), w = bitmap.width * k, h = bitmap.height * k;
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
async function addShapes(T, labels, count, allowRect, soft = 0.5) {
  const eng = S.eng, view = (S.views[T.R] ||= eng.makeView(T.R)), img = await eng.readView(view, soft), n = T.R * T.R;
  const err = new Float32Array(n); let mean = 0, nf = 0;
  for (let i = 0; i < n; i++) {
    let e = 0; const tr = img[i * 4 + 3] - (1 - T.alpha[i]);
    for (let j = 0; j < 3; j++) { const eb = img[i * 4 + j] - T.tgt[i * 5 + j]; e += eb * eb + (eb + tr) * (eb + tr); }
    err[i] = e / 6 * T.tgt[i * 5 + 4];
    if (T.alpha[i] > 0.5) { mean += err[i]; nf++; }
  }
  mean /= Math.max(nf, 1);
  const thr = Math.max(4e-4, mean), lab = new Int32Array(n);
  for (let i = 0; i < n; i++) lab[i] = (labels[i] >= 0 && err[i] > thr) ? labels[i] : -1;
  const regs = proposeRegions({ w: T.R, h: T.R, labels: lab, weight: err, maxCount: count, minArea: 2, allowRect, allowLine: S.line });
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
  let all = 0, obj = 0, no = 0;
  for (let i = 0; i < n; i++) {
    let e = 0; const tr = img[i * 4 + 3] - (1 - T.alpha[i]);
    for (let j = 0; j < 3; j++) { const eb = img[i * 4 + j] - T.tgt[i * 5 + j]; e += eb * eb + (eb + tr) * (eb + tr); }
    e /= 6; all += e; if (T.alpha[i] > 0.5) { obj += e; no++; }
  }
  const db = e => 10 * Math.log10(1 / Math.max(e, 1e-12));
  return { all: db(all / n), object: db(obj / Math.max(no, 1)) };
}

export async function generate(N, allowRect, allowLine = true) {
  if (S.running || !S.bitmap) return;
  S.line = allowLine;
  HI = +(Q.get("hi") || $("quality").value || 1200);
  S.running = true; S.stop = false; S.result = null; S.iters = 0; S.log = []; S.labels = {};
  $("start").textContent = "Stopp"; $("save").disabled = true; $("download").disabled = true;
  const t0 = performance.now(), eng = S.eng;
  const mark = m => { S.log.push(`${((performance.now() - t0) / 1000).toFixed(2)} s  ${m}`); };
  try {
    status("Bild wird vorbereitet ...");
    const T = {}; for (const R of [256, 384, 512, 768, 1400]) T[R] = makeTarget(S.bitmap, R);
    const A = T[256], n = 256 * 256, fg = new Uint8Array(n);
    for (let i = 0; i < n; i++) fg[i] = A.alpha[i] > 0.5 ? 1 : 0;
    const { labels } = colorLabels(A.rgb, fg, n);
    const regs = proposeRegions({ w: 256, h: 256, labels, maxCount: Math.round(N * 0.5), minArea: 3, allowRect, allowLine: S.line });
    if (!regs.length) throw new Error("Das Bild ist leer oder vollständig durchsichtig.");
    const p0 = regionsToParams(regs, 256, A.rgb);
    eng.uploadParams(p0, regs.length);
    mark(`Start: ${regs.length} Formen aus Farbflächen`);
    // Wachstum: optimieren, dann dort nachlegen, wo es fehlt
    const plan = [[256, 64, 0.25], [256, 64, 0.2], [384, 64, 0.15], [384, 64, 0.1], [384, 48, 0]];
    const total = plan.reduce((a, b) => a + b[1], 0) + 48 + 48 + 48 + 64 + HI + 24;
    const prog = base => f => { bar((base + f * 0) / total); };
    let base = 0;
    for (const [R, it, share] of plan) {
      if (S.stop) break;
      status(`Optimierung: ${eng.N} Formen ...`);
      const b0 = base;
      await optimise(T[R], it, 2.0, 0.6, 1.0, 0.8, f => bar((b0 + f * it) / total));
      base += it;
      if (share > 0 && !S.stop) { const k = await addShapes(A, labels, Math.round(N * share), allowRect); mark(`+${k} Formen -> ${eng.N}`); }
    }
    const step = async (R, it, a, b, s0, s1, text) => {
      if (S.stop) return;
      status(`${text}: ${eng.N} Formen ...`);
      const b0 = base; await optimise(T[R], it, a, b, s0, s1, f => bar((b0 + f * it) / total)); base += it;
    };
    // Feine Details: Fehler in hoeherer Aufloesung suchen und dort kleine Formen nachlegen
    const detail = async (R, share) => {
      if (S.stop) return;
      const D = T[R], m = R * R, f2 = new Uint8Array(m);
      for (let i = 0; i < m; i++) f2[i] = D.alpha[i] > 0.5 ? 1 : 0;
      const lab = (S.labels[R] ||= colorLabels(D.rgb, f2, m).labels);
      const k = await addShapes(D, lab, Math.round(N * share), allowRect, 0.4); mark(`Details ${R}: +${k} Formen -> ${eng.N}`);
    };
    const cut = async (R, keep, soft) => { if (S.stop) return; await prune(T[R], Math.min(eng.N, Math.max(N, Math.round(keep))), soft); mark(`ausgedünnt auf ${eng.N}`); };
    await cut(512, N * 1.08, 0.5);
    await step(512, 48, 1.0, 0.5, 0.8, 0.6, "Optimierung");
    await detail(512, 0.12);
    await step(512, 48, 1.0, 0.5, 0.7, 0.5, "Optimierung");
    await cut(768, N * 1.04, 0.4);
    await step(768, 48, 0.6, 0.3, 0.6, 0.45, "Details");
    await detail(768, 0.12);
    await step(768, 64, 0.6, 0.25, 0.5, 0.4, "Details");
    await cut(1400, N, SHARP);
    // Schaerfen: in voller Aufloesung mit harten Kanten, so wie das Spiel die Formen zeichnet
    await step(1400, HI, 0.25, 0.02, 0.45, SHARP, "Schärfen");
    mark("Optimierung fertig");
    // auf ganze Zahlen des Spielformats runden, danach nur noch die Farben nachziehen
    eng.setTarget(1400, T[1400].tgt);
    for (let r = 0; r < QR && !S.stop; r++) {   // runden, Nachbarn gleichen aus, wieder runden
      eng.uploadParams(quantise(eng.cpu, eng.N), eng.N); eng.rebin(hyper(0.1, SHARP), 8);
      for (let i = 0; i < 2; i++) await eng.trainChunk(8, hyper(0.1, SHARP));
    }
    const q = quantise(eng.cpu, eng.N);
    eng.uploadParams(q, eng.N);
    eng.setTarget(1400, T[1400].tgt); eng.rebin({ soft: SHARP }, 0);
    for (let i = 0; i < 3; i++) await eng.trainChunk(8, { soft: SHARP, lrPos: 0, lrSize: 0, lrTh: 0, lrCol: 0.02 });
    S.iters += 24;
    eng.show(S.view, S.paint, SHARP);
    const sc = await score(T[1400]);
    S.result = toJson(eng.cpu, eng.N);
    const secs = (performance.now() - t0) / 1000;
    mark(`fertig: ${eng.N} Formen, ${S.iters} Schritte`);
    S.summary = { seconds: secs, layers: eng.N, iters: S.iters, psnrAll: sc.all, psnrObject: sc.object, pairs: eng.pairs, stopped: S.stop };
    bar(1);
    status(`${S.stop ? "Gestoppt" : "Fertig"} in ${secs.toFixed(1)} s · ${eng.N} Ebenen · Bildtreue ${sc.object.toFixed(1)} dB`);
    $("save").disabled = false; $("download").disabled = false;
  } catch (e) {
    console.error(e); status("Fehler: " + e.message); S.error = String(e.stack || e);
  }
  S.running = false; $("start").textContent = "Erzeugen";
}

// ---------------------------------------------------------------- Spielformat

function quantise(p, N) {
  const q = new Float32Array(p.subarray(0, N * NP));
  for (let i = 0; i < N; i++) {
    const b = i * NP;
    q[b] = Math.round(q[b]); q[b + 1] = Math.round(q[b + 1]);
    q[b + 2] = Math.log(Math.max(1, Math.round(Math.exp(q[b + 2])))); q[b + 3] = Math.log(Math.max(1, Math.round(Math.exp(q[b + 3]))));
    q[b + 4] = Math.round(q[b + 4] * 180 / Math.PI) * Math.PI / 180;
  }
  return q;
}

function toJson(p, N) {
  const shapes = [{ type: 1, data: [0, 0, CANVAS, CANVAS], color: [64, 40, 40, 0], score: 0 }];
  for (let i = 0; i < N; i++) {
    const b = i * NP, deg = ((Math.round(p[b + 4] * 180 / Math.PI) % 360) + 360) % 360;
    const sh = { type: 16,
      data: [Math.round(p[b]), Math.round(p[b + 1]), Math.max(1, Math.round(Math.exp(p[b + 2]))), Math.max(1, Math.round(Math.exp(p[b + 3]))), deg],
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

// Ordner des Spiels: einmal waehlen, der Browser merkt ihn sich
function idb(mode, fn) {
  return new Promise((res, rej) => {
    const o = indexedDB.open("stickermaler", 1);
    o.onupgradeneeded = () => o.result.createObjectStore("kv");
    o.onerror = () => rej(o.error);
    o.onsuccess = () => { const tx = o.result.transaction("kv", mode), r = fn(tx.objectStore("kv")); tx.oncomplete = () => res(r.result); tx.onerror = () => rej(tx.error); };
  });
}

async function saveToGame() {
  if (!window.showDirectoryPicker) { $("hint").textContent = "Dieser Browser kann nicht direkt in Ordner schreiben. Bitte „Datei herunterladen“ nehmen."; return; }
  try {
    let dir = await idb("readonly", s => s.get("gameDir"));
    if (!dir || (await dir.requestPermission({ mode: "readwrite" })) !== "granted") {
      dir = await window.showDirectoryPicker({ id: "carx", mode: "readwrite" });
      await idb("readwrite", s => s.put(dir, "gameDir"));
    }
    const fh = await dir.getFileHandle(fileName(), { create: true }), w = await fh.createWritable();
    await w.write(S.result); await w.close();
    $("hint").textContent = `Gespeichert: ${dir.name}\\${fileName()} – im Spiel: Livery-Editor → Custom Stickers → „Import generated sticker“.`;
  } catch (e) {
    if (e.name !== "AbortError") $("hint").textContent = "Speichern im Ordner ging nicht (" + e.message + "). Bitte „Datei herunterladen“ nehmen und die Datei in den Spielordner legen.";
  }
}

// ---------------------------------------------------------------- Oberflaeche

async function setImage(blob, name) {
  S.bitmap = await createImageBitmap(blob);
  S.name = (name || "sticker").replace(/\.[^.]+$/, ""); $("name").value = S.name;
  const c = $("src"), x = c.getContext("2d");
  x.fillStyle = `rgb(${S.paint.map(v => Math.round(v * 255)).join(",")})`; x.fillRect(0, 0, c.width, c.height);
  const k = c.width / Math.max(S.bitmap.width, S.bitmap.height), w = S.bitmap.width * k, h = S.bitmap.height * k;
  x.imageSmoothingQuality = "high"; x.drawImage(S.bitmap, (c.width - w) / 2, (c.height - h) / 2, w, h);
  $("drop").classList.add("has"); $("start").disabled = false;
  status("Bereit. „Erzeugen“ drücken.");
}

async function main() {
  S.paint = [190 / 255, 30 / 255, 30 / 255];
  $("path").textContent = GAME_PATH;
  const q = new URLSearchParams(location.search);
  if (q.has("test")) {
    const { selfTest } = await import("./selftest.js?v=6");
    const lines = []; S.test = lines;
    try { S.testOk = await selfTest(m => { lines.push(m); status(lines.join(" | ")); }); } catch (e) { lines.push("Fehler: " + (e.stack || e)); S.testOk = false; }
    $("hint").textContent = lines.join("\n");
    return;
  }
  try {
    S.eng = await Engine.create($("out"));
    S.view = S.eng.makeView(CANVAS); S.big = S.view; S.views = {};
  } catch (e) { status(e.message); S.error = e.message; return; }
  status("Bild hierher ziehen oder auf das linke Feld klicken.");
  const drop = $("drop"), file = $("file");
  drop.addEventListener("click", () => file.click());
  file.addEventListener("change", () => file.files[0] && setImage(file.files[0], file.files[0].name));
  addEventListener("dragover", e => e.preventDefault());
  addEventListener("drop", e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) setImage(f, f.name); });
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
    await generate(+(q.get("n") || 900), q.get("shapes") !== "ellipse", q.get("lines") === "1");
  }
}
main();
