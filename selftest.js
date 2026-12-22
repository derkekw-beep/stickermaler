// Zahlenprobe: Ableitungen der Grafikkarte gegen die Vergleichsrechnung und gegen Differenzenquotienten.
import { Engine, CANVAS, NP } from "./gpu.js?v=9";
import { refLossGrad } from "./ref.js?v=9";

export async function selfTest(log) {
  const R = 64, N = 20, soft = 0.8;
  let s = 12345; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const p = new Float32Array(N * NP);
  for (let i = 0; i < N; i++) {
    const kind = i % 4;   // 0 Ellipse, 1 Rechteck, 3 Dreieck, 2 Linie (dick genug fuer das grobe Pruefraster)
    // Linien: lang und so dick, dass das grobe Pruefraster sie sieht; Endkappen etwa rund (rx/32 gegen ry/32)
    const lrx = kind === 2 ? 600 + rnd() * 600 : 60 + rnd() * 300, lry = kind === 2 ? lrx * (0.6 + rnd()) : 60 + rnd() * 300;
    p.set([200 + rnd() * 1000, 200 + rnd() * 1000, Math.log(lrx), Math.log(lry), rnd() * 6.28,
      rnd() * 4 - 2, rnd() * 4 - 2, rnd() * 4 - 2, rnd() * 3 - 1, kind], i * NP);
  }
  const tgt = new Float32Array(R * R * 5);
  for (let y = 0; y < R; y++) for (let x = 0; x < R; x++) {
    const a = Math.hypot(x - 32, y - 30) < 24 ? 1 : 0, i = (y * R + x) * 5;
    tgt.set([a * (0.5 + 0.5 * Math.sin(x / 7)), a * (0.5 + 0.5 * Math.cos(y / 5)), a * 0.3, a, 0.5 + rnd()], i);
  }
  const eng = await Engine.create(null, 256);
  eng.setTarget(R, tgt); eng.uploadParams(p, N);
  const gGpu = await eng.evalGrad({ soft });
  const ref = refLossGrad(p, N, R, tgt, soft);
  const lossGpu = eng.loss * R * R;
  log(`Fehlerwert Grafikkarte ${lossGpu.toFixed(4)}  Vergleich ${ref.loss.toFixed(4)}`);
  let scale = 0; for (let i = 0; i < N * NP; i++) scale = Math.max(scale, Math.abs(ref.g[i]));
  let maxRel = 0, worst = "";
  for (let i = 0; i < N; i++) for (let j = 0; j < 9; j++) {
    const a = gGpu[i * NP + j], b = ref.g[i * NP + j];
    const rel = Math.abs(a - b) / (Math.abs(b) + 1e-2 * scale);
    if (rel > maxRel) { maxRel = rel; worst = `Form ${i} Wert ${j}: ${a} gegen ${b}`; }
  }
  log(`Ableitungen Grafikkarte gegen Vergleich: groesste Abweichung ${(maxRel * 100).toFixed(3)} %  (${worst})`);
  // Differenzenquotient gegen die Vergleichsrechnung
  let maxFd = 0, worstFd = "";
  for (let i = 0; i < N; i += 2) for (let j = 0; j < 9; j++) {
    const h = j < 2 ? 0.05 : 1e-4, q = Float64Array.from(p);
    q[i * NP + j] += h; const lp = refLossGrad(q, N, R, tgt, soft, false).loss;
    q[i * NP + j] -= 2 * h; const lm = refLossGrad(q, N, R, tgt, soft, false).loss;
    const fd = (lp - lm) / (2 * h), b = ref.g[i * NP + j];
    const rel = Math.abs(fd - b) / (Math.abs(b) + 1e-3 * scale);
    if (rel > maxFd) { maxFd = rel; worstFd = `Form ${i} Wert ${j}: ${fd} gegen ${b}`; }
  }
  log(`Vergleich gegen Differenzenquotient: groesste Abweichung ${(maxFd * 100).toFixed(3)} %  (${worstFd})`);
  // Entfernungskosten: Form wirklich weglassen und nachrechnen
  let maxCost = 0;
  for (const i of [0, 5, 11, 17]) {
    const q = new Float64Array((N - 1) * NP);
    q.set(Array.from(p).slice(0, i * NP)); q.set(Array.from(p).slice((i + 1) * NP), i * NP);
    const real = refLossGrad(q, N - 1, R, tgt, soft, false).loss - ref.loss;
    const rel = Math.abs(gGpu[i * NP + 9] - real) / (Math.abs(real) + 1e-3 * Math.abs(ref.loss));
    maxCost = Math.max(maxCost, rel);
  }
  log(`Entfernungskosten: groesste Abweichung ${(maxCost * 100).toFixed(3)} %`);
  const ok = maxRel < 0.02 && maxFd < 0.02 && maxCost < 0.02 && Math.abs(lossGpu - ref.loss) < 1e-3 * ref.loss;
  log(ok ? "BESTANDEN" : "NICHT BESTANDEN");
  return ok;
}
