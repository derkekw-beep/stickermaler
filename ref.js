// Langsame Vergleichsrechnung auf dem Prozessor (doppelte Genauigkeit, ohne Kacheln) fuer die Zahlenprobe.
import { CANVAS, A_MIN, A_MAX, NP } from "./gpu.js?v=9";

const sig = x => 1 / (1 + Math.exp(-x));

function load(p, i) {
  const b = i * NP;
  return { cx: p[b], cy: p[b + 1], rx: Math.exp(p[b + 2]), ry: Math.exp(p[b + 3]), c: Math.cos(p[b + 4]), s: Math.sin(p[b + 4]),
    col: [sig(p[b + 5]), sig(p[b + 6]), sig(p[b + 7])], a: A_MIN + (A_MAX - A_MIN) * sig(p[b + 8]), kind: Math.round(p[b + 9]) };
}

function sdfGrad(sh, X, Y) {
  const dx = X - sh.cx, dy = Y - sh.cy, xr = dx * sh.c + dy * sh.s, yr = -dx * sh.s + dy * sh.c;
  if (sh.kind === 1) {
    const a = sh.rx - Math.abs(xr), b = sh.ry - Math.abs(yr);
    if (a < b) { const sg = -Math.sign(xr); return { d: a, dcx: sg * -sh.c, dcy: sg * -sh.s, dth: sg * yr, dlrx: sh.rx, dlry: 0 }; }
    const sg = -Math.sign(yr); return { d: b, dcx: sg * sh.s, dcy: sg * -sh.c, dth: sg * -xr, dlrx: 0, dlry: sh.ry };
  }
  if (sh.kind === 2) {
    const A = sh.rx / 32, B = sh.ry / 32, p = Math.abs(xr) - sh.rx * 0.96875;
    if (p <= 0) { const sg = -Math.sign(yr); return { d: B - Math.abs(yr), dcx: sg * sh.s, dcy: sg * -sh.c, dth: sg * -xr, dlrx: 0, dlry: B }; }
    const A2 = A * A, B2 = B * B, r = Math.sqrt(p * p / A2 + yr * yr / B2), h = Math.sqrt(p * p / (A2 * A2) + yr * yr / (B2 * B2));
    const d = (1 - r) * r / h, k1 = (1 - 2 * r) / h, k2 = d / h;
    const dp = k1 * p / (A2 * r) - k2 * p / (A2 * A2 * h), dy = k1 * yr / (B2 * r) - k2 * yr / (B2 * B2 * h);
    const dA = -k1 * p * p / (A2 * A * r) + k2 * 2 * p * p / (A2 * A2 * A * h), dB = -k1 * yr * yr / (B2 * B * r) + k2 * 2 * yr * yr / (B2 * B2 * B * h);
    const sx = Math.sign(xr);
    return { d, dcx: dp * sx * -sh.c + dy * sh.s, dcy: dp * sx * -sh.s + dy * -sh.c, dth: dp * sx * yr + dy * -xr,
      dlrx: dp * (-sh.rx * 0.96875) + dA * A, dlry: dB * B };
  }
  if (sh.kind === 3) {
    const H = 1.73828125 * sh.ry, L = Math.hypot(H, sh.rx), up = yr + 0.90625 * sh.ry, ax = Math.abs(xr), a = 0.83203125 * sh.ry - yr, b = (up * sh.rx - ax * H) / L;
    const e = sh.rx - ax, sg = -Math.sign(xr);
    if (up < Math.min(a, b, e)) return { d: up, dcx: sh.s, dcy: -sh.c, dth: -xr, dlrx: 0, dlry: 0.90625 * sh.ry };
    if (e < Math.min(a, b)) return { d: e, dcx: sg * -sh.c, dcy: sg * -sh.s, dth: sg * yr, dlrx: sh.rx, dlry: 0 };
    if (a < b) return { d: a, dcx: -sh.s, dcy: sh.c, dth: xr, dlrx: 0, dlry: 0.83203125 * sh.ry };
    const gx = -Math.sign(xr) * H / L, gy = sh.rx / L;
    return { d: b, dcx: -gx * sh.c + gy * sh.s, dcy: -gx * sh.s - gy * sh.c, dth: gx * yr - gy * xr,
      dlrx: sh.rx * (up - b * sh.rx / L) / L, dlry: sh.ry * (0.90625 * sh.rx - ax * 1.73828125 - b * H * 1.73828125 / L) / L };
  }
  const u = xr / sh.rx, v = yr / sh.ry, q = u * u + v * v;
  const h = Math.sqrt(u * u / (sh.rx * sh.rx) + v * v / (sh.ry * sh.ry) + 1e-12);
  const d = (1 - q) / (2 * h), dh = d / h;
  const ddu = -u / h - dh * u / (sh.rx * sh.rx * h), ddv = -v / h - dh * v / (sh.ry * sh.ry * h);
  return { d,
    dcx: ddu * (-sh.c / sh.rx) + ddv * (sh.s / sh.ry), dcy: ddu * (-sh.s / sh.rx) + ddv * (-sh.c / sh.ry),
    dth: ddu * (yr / sh.rx) + ddv * (-xr / sh.ry),
    dlrx: sh.rx * (ddu * (-u / sh.rx) + dh * u * u / (sh.rx ** 3 * h)),
    dlry: sh.ry * (ddv * (-v / sh.ry) + dh * v * v / (sh.ry ** 3 * h)) };
}

// -> { loss (Summe ueber Pixel), g (Float64 N*10, Spalte 9 bleibt 0) }
export function refLossGrad(p, N, R, tgt, soft, wantGrad = true) {
  const px = CANVAS / R, inv = 1 / (px * soft), g = new Float64Array(N * NP);
  const shs = []; for (let i = 0; i < N; i++) shs.push(load(p, i));
  let loss = 0;
  const Cb = new Float64Array(N * 3), Tb = new Float64Array(N), al = new Float64Array(N), cv = new Float64Array(N);
  const dgs = new Array(N);
  for (let y = 0; y < R; y++) for (let x = 0; x < R; x++) {
    const X = (x + 0.5) * px, Y = (y + 0.5) * px;
    let c0 = 0, c1 = 0, c2 = 0, T = 1;
    for (let k = 0; k < N; k++) {
      const sh = shs[k], dg = sdfGrad(sh, X, Y); dgs[k] = dg;
      const cov = sig(Math.min(40, Math.max(-40, dg.d * inv))), a = cov * sh.a;
      Cb[k * 3] = c0; Cb[k * 3 + 1] = c1; Cb[k * 3 + 2] = c2; Tb[k] = T; al[k] = a; cv[k] = cov;
      c0 = c0 * (1 - a) + a * sh.col[0]; c1 = c1 * (1 - a) + a * sh.col[1]; c2 = c2 * (1 - a) + a * sh.col[2]; T *= 1 - a;
    }
    const i5 = (y * R + x) * 5, w = tgt[i5 + 4], ta0 = tgt[i5 + 3];
    const eb = [c0 - tgt[i5], c1 - tgt[i5 + 1], c2 - tgt[i5 + 2]], ew = eb.map(e => e + T - (1 - ta0));
    loss += w * (eb[0] ** 2 + eb[1] ** 2 + eb[2] ** 2 + ew[0] ** 2 + ew[1] ** 2 + ew[2] ** 2) / 6;
    if (!wantGrad) continue;
    const gP = [0, 1, 2].map(j => w * (eb[j] + ew[j]) / 3), gT = w * (ew[0] + ew[1] + ew[2]) / 3;
    let ta = 1;
    for (let k = N - 1; k >= 0; k--) {
      const sh = shs[k], dg = dgs[k], b = k * NP;
      let dL = 0;
      for (let j = 0; j < 3; j++) { dL += gP[j] * ta * (sh.col[j] - Cb[k * 3 + j]); g[b + 5 + j] += gP[j] * ta * al[k] * sh.col[j] * (1 - sh.col[j]); }
      dL -= gT * ta * Tb[k];
      const sa = (sh.a - A_MIN) / (A_MAX - A_MIN);
      g[b + 8] += dL * cv[k] * (A_MAX - A_MIN) * sa * (1 - sa);
      const ds = dL * sh.a * cv[k] * (1 - cv[k]) * inv;
      g[b] += ds * dg.dcx; g[b + 1] += ds * dg.dcy; g[b + 2] += ds * dg.dlrx; g[b + 3] += ds * dg.dlry; g[b + 4] += ds * dg.dth;
      ta *= 1 - al[k];
    }
  }
  return { loss, g };
}
