// WebGPU-Kern: kachelweiser Renderer mit von Hand hergeleiteten Ableitungen, Adam auf der Grafikkarte.
// Formen: Art 0 = Ellipse, Art 1 = Rechteck, Art 2 = Linie (Strich mit runden Enden: halbe Dicke ry/32, halbe Laenge rx),
// Art 3 = Dreieck (Spitze oben bei -0,90625 ry, Grundseite unten bei 0,83203 ry ueber die volle Breite 2 rx).
// Nachkommaanteil der Art > 0 = Form ist gesperrt und wird vom Optimierer nicht veraendert. Parameter je Form (10 Werte):
//   cx, cy, log rx, log ry, Drehung, Farb-Logits r g b, Deckkraft-Logit, Art
export const CANVAS = 1400;      // Spiel-Leinwand in Pixeln
export const A_MIN = 0.12, A_MAX = 0.995;
export const TILE = 8;
export const NP = 10;
const SLOTS = 32, CH = 64;      // CH: so viele Kachel-Beitraege fasst ein Teilschritt beim Aufsummieren zusammen

const USTRUCT = /* wgsl */`
struct U {
  R: u32, tx: u32, N: u32, mode: u32,
  px: f32, soft: f32, aMin: f32, aMax: f32,
  lrPos: f32, lrSize: f32, lrTh: f32, lrCol: f32,
  c1: f32, c2: f32, x0: f32, y0: f32,
};
`;
const SHARED = /* wgsl */`
${USTRUCT}
struct Sh { cx: f32, cy: f32, rx: f32, ry: f32, c: f32, s: f32, a: f32, kind: u32, col: vec3f };
struct D { d: f32, dcx: f32, dcy: f32, dlrx: f32, dlry: f32, dth: f32 };
fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn loadShape(i: u32) -> Sh {
  let b = i * 10u;
  var sh: Sh;
  sh.cx = P[b]; sh.cy = P[b + 1u];
  sh.rx = exp(P[b + 2u]); sh.ry = exp(P[b + 3u]);
  let th = P[b + 4u];
  sh.c = cos(th); sh.s = sin(th);
  sh.col = vec3f(sig(P[b + 5u]), sig(P[b + 6u]), sig(P[b + 7u]));
  sh.a = u.aMin + (u.aMax - u.aMin) * sig(P[b + 8u]);
  sh.kind = u32(P[b + 9u]);
  return sh;
}
// vorzeichenbehafteter Abstand zur Kante in Leinwand-Pixeln (innen positiv)
fn sdf(sh: Sh, X: f32, Y: f32) -> f32 {
  let dx = X - sh.cx; let dy = Y - sh.cy;
  let xr = dx * sh.c + dy * sh.s;
  let yr = -dx * sh.s + dy * sh.c;
  if (sh.kind == 1u) {
    return min(sh.rx - abs(xr), sh.ry - abs(yr));
  }
  if (sh.kind == 2u) {
    let A = sh.rx / 32.0; let B = sh.ry / 32.0;
    let p = abs(xr) - sh.rx * 0.96875;
    if (p <= 0.0) { return B - abs(yr); }
    let r = sqrt(p * p / (A * A) + yr * yr / (B * B));
    let h = sqrt(p * p / (A * A * A * A) + yr * yr / (B * B * B * B));
    return (1.0 - r) * r / h;
  }
  if (sh.kind == 3u) {
    let H = 1.73828125 * sh.ry; let L = sqrt(H * H + sh.rx * sh.rx);
    let up = yr + 0.90625 * sh.ry; let ax = abs(xr);   // die letzten zwei begrenzen nur den weichen Auslauf an spitzen Ecken
    return min(min(0.83203125 * sh.ry - yr, (up * sh.rx - ax * H) / L), min(up, sh.rx - ax));
  }
  let uu = xr / sh.rx; let vv = yr / sh.ry;
  let q = uu * uu + vv * vv;
  let h = sqrt(uu * uu / (sh.rx * sh.rx) + vv * vv / (sh.ry * sh.ry) + 1e-12);
  return (1.0 - q) / (2.0 * h);
}
fn sdfGrad(sh: Sh, X: f32, Y: f32) -> D {
  let dx = X - sh.cx; let dy = Y - sh.cy;
  let xr = dx * sh.c + dy * sh.s;
  let yr = -dx * sh.s + dy * sh.c;
  var o: D;
  if (sh.kind == 1u) {
    let a = sh.rx - abs(xr); let b = sh.ry - abs(yr);
    if (a < b) {
      let sg = -sign(xr);
      o.d = a; o.dcx = sg * (-sh.c); o.dcy = sg * (-sh.s); o.dth = sg * yr; o.dlrx = sh.rx; o.dlry = 0.0;
    } else {
      let sg = -sign(yr);
      o.d = b; o.dcx = sg * sh.s; o.dcy = sg * (-sh.c); o.dth = sg * (-xr); o.dlrx = 0.0; o.dlry = sh.ry;
    }
    return o;
  }
  if (sh.kind == 2u) {
    let A = sh.rx / 32.0; let B = sh.ry / 32.0;
    let p = abs(xr) - sh.rx * 0.96875;
    if (p <= 0.0) {
      let sg = -sign(yr);
      o.d = B - abs(yr); o.dcx = sg * sh.s; o.dcy = sg * (-sh.c); o.dth = sg * (-xr); o.dlrx = 0.0; o.dlry = B;
      return o;
    }
    let A2 = A * A; let B2 = B * B;
    let r = sqrt(p * p / A2 + yr * yr / B2);
    let h = sqrt(p * p / (A2 * A2) + yr * yr / (B2 * B2));
    let d = (1.0 - r) * r / h;
    let k1 = (1.0 - 2.0 * r) / h; let k2 = d / h;
    let dp = k1 * p / (A2 * r) - k2 * p / (A2 * A2 * h);
    let dy = k1 * yr / (B2 * r) - k2 * yr / (B2 * B2 * h);
    let dA = -k1 * p * p / (A2 * A * r) + k2 * 2.0 * p * p / (A2 * A2 * A * h);
    let dB = -k1 * yr * yr / (B2 * B * r) + k2 * 2.0 * yr * yr / (B2 * B2 * B * h);
    let sx = sign(xr);
    o.d = d;
    o.dcx = dp * sx * (-sh.c) + dy * sh.s;
    o.dcy = dp * sx * (-sh.s) + dy * (-sh.c);
    o.dth = dp * sx * yr + dy * (-xr);
    o.dlrx = dp * (-sh.rx * 0.96875) + dA * A;
    o.dlry = dB * B;
    return o;
  }
  if (sh.kind == 3u) {
    let H = 1.73828125 * sh.ry; let L = sqrt(H * H + sh.rx * sh.rx);
    let up = yr + 0.90625 * sh.ry; let ax = abs(xr);
    let a = 0.83203125 * sh.ry - yr; let b = (up * sh.rx - ax * H) / L;
    let e = sh.rx - ax;
    if (up < min(min(a, b), e)) {
      o.d = up; o.dcx = sh.s; o.dcy = -sh.c; o.dth = -xr; o.dlrx = 0.0; o.dlry = 0.90625 * sh.ry;
    } else if (e < min(a, b)) {
      let sg = -sign(xr);
      o.d = e; o.dcx = sg * (-sh.c); o.dcy = sg * (-sh.s); o.dth = sg * yr; o.dlrx = sh.rx; o.dlry = 0.0;
    } else if (a < b) {
      o.d = a; o.dcx = -sh.s; o.dcy = sh.c; o.dth = xr; o.dlrx = 0.0; o.dlry = 0.83203125 * sh.ry;
    } else {
      let gx = -sign(xr) * H / L; let gy = sh.rx / L;
      o.d = b; o.dcx = -gx * sh.c + gy * sh.s; o.dcy = -gx * sh.s - gy * sh.c; o.dth = gx * yr - gy * xr;
      o.dlrx = sh.rx * (up - b * sh.rx / L) / L;
      o.dlry = sh.ry * (0.90625 * sh.rx - ax * 1.73828125 - b * H * 1.73828125 / L) / L;
    }
    return o;
  }
  let uu = xr / sh.rx; let vv = yr / sh.ry;
  let q = uu * uu + vv * vv;
  let h = sqrt(uu * uu / (sh.rx * sh.rx) + vv * vv / (sh.ry * sh.ry) + 1e-12);
  let d = (1.0 - q) / (2.0 * h);
  let dh = d / h;
  let ddu = -uu / h - dh * uu / (sh.rx * sh.rx * h);
  let ddv = -vv / h - dh * vv / (sh.ry * sh.ry * h);
  o.d = d;
  o.dcx = ddu * (-sh.c / sh.rx) + ddv * (sh.s / sh.ry);
  o.dcy = ddu * (-sh.s / sh.rx) + ddv * (-sh.c / sh.ry);
  o.dth = ddu * (yr / sh.rx) + ddv * (-xr / sh.ry);
  o.dlrx = sh.rx * (ddu * (-uu / sh.rx) + dh * uu * uu / (sh.rx * sh.rx * sh.rx * h));
  o.dlry = sh.ry * (ddv * (-vv / sh.ry) + dh * vv * vv / (sh.ry * sh.ry * sh.ry * h));
  return o;
}
`;

const GRAD_WGSL = /* wgsl */`
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read> tileOff: array<u32>;
@group(0) @binding(3) var<storage, read> tileIdx: array<u32>;
@group(0) @binding(4) var<storage, read> tgt: array<f32>;
@group(0) @binding(5) var<storage, read_write> G: array<f32>;
@group(0) @binding(6) var<storage, read_write> lossOut: array<f32>;
${SHARED}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= u.tx * (u.R / 8u)) { return; }
  let tyi = t / u.tx; let txi = t % u.tx;
  var C: array<vec3f, 64>; var Tt: array<f32, 64>;
  var gP: array<vec3f, 64>; var gT: array<f32, 64>;
  var Tab: array<f32, 64>; var Wp: array<f32, 64>;
  for (var p = 0u; p < 64u; p++) { C[p] = vec3f(0.0); Tt[p] = 1.0; Tab[p] = 1.0; }
  let o0 = tileOff[t]; let o1 = tileOff[t + 1u];
  let X0 = (f32(txi * 8u) + 0.5) * u.px + u.x0;
  let Y0 = (f32(tyi * 8u) + 0.5) * u.px + u.y0;
  let inv = 1.0 / (u.px * u.soft);
  // vorwaerts: unten -> oben
  for (var k = o0; k < o1; k++) {
    let sh = loadShape(tileIdx[k]);
    for (var p = 0u; p < 64u; p++) {
      let X = X0 + f32(p & 7u) * u.px; let Y = Y0 + f32(p >> 3u) * u.px;
      let al = sig(clamp(sdf(sh, X, Y) * inv, -40.0, 40.0)) * sh.a;
      C[p] = C[p] * (1.0 - al) + al * sh.col;
      Tt[p] = Tt[p] * (1.0 - al);
    }
  }
  // Fehler ueber schwarzem und weissem Untergrund
  var loss = 0.0;
  for (var p = 0u; p < 64u; p++) {
    let pix = ((tyi * 8u + (p >> 3u)) * u.R + txi * 8u + (p & 7u)) * 5u;
    let tg = vec3f(tgt[pix], tgt[pix + 1u], tgt[pix + 2u]);
    let ta = tgt[pix + 3u]; let w = tgt[pix + 4u];
    let eb = C[p] - tg;
    let ew = eb + vec3f(Tt[p] - (1.0 - ta));
    loss += w * (dot(eb, eb) + dot(ew, ew)) / 6.0;
    gP[p] = w * (eb + ew) / 3.0;
    gT[p] = w * (ew.x + ew.y + ew.z) / 3.0;
    Wp[p] = w;
  }
  lossOut[t] = loss;
  // rueckwaerts: oben -> unten, Zustand unter jeder Ebene wird zurueckgerechnet
  for (var kk = o1; kk > o0; kk--) {
    let k = kk - 1u;
    let sh = loadShape(tileIdx[k]);
    var g = array<f32, 10>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var p = 0u; p < 64u; p++) {
      let X = X0 + f32(p & 7u) * u.px; let Y = Y0 + f32(p >> 3u) * u.px;
      let dg = sdfGrad(sh, X, Y);
      let cov = sig(clamp(dg.d * inv, -40.0, 40.0));
      let al = cov * sh.a;
      if (al < 1e-7) { continue; }
      let om = 1.0 - al;
      let Cb = (C[p] - al * sh.col) / om;
      let Tb = Tt[p] / om;
      let ta = Tab[p];
      let dv = ta * (sh.col - Cb);          // dP/dal
      let dt = ta * Tb;                     // -dTr/dal
      let dLdal = dot(gP[p], dv) - gT[p] * dt;
      let gc = gP[p] * (ta * al);
      g[5] += gc.x; g[6] += gc.y; g[7] += gc.z;
      g[8] += dLdal * cov;
      let dLds = dLdal * sh.a * cov * (1.0 - cov) * inv;
      g[0] += dLds * dg.dcx; g[1] += dLds * dg.dcy;
      g[2] += dLds * dg.dlrx; g[3] += dLds * dg.dlry; g[4] += dLds * dg.dth;
      // exakte Mehrkosten, wenn diese Ebene allein entfernt wird
      let rv = al * dv; let rt = al * dt;
      g[9] += -dot(gP[p], rv) + gT[p] * rt
            + Wp[p] / 6.0 * (2.0 * dot(rv, rv) - 2.0 * rt * (rv.x + rv.y + rv.z) + 3.0 * rt * rt);
      C[p] = Cb; Tt[p] = Tb; Tab[p] = ta * om;
    }
    let b = k * 10u;
    for (var j = 0u; j < 10u; j++) { G[b + j] = g[j]; }
  }
}
`;

// Zwischensummen: die Beitraege einer Form (grosse Formen haben zehntausende Kacheln) werden in Paeckchen gleichzeitig addiert
const SUM_WGSL = /* wgsl */`
@group(0) @binding(0) var<storage, read> G: array<f32>;
@group(0) @binding(1) var<storage, read> chunkOff: array<u32>;
@group(0) @binding(2) var<storage, read> shapePairs: array<u32>;
@group(0) @binding(3) var<storage, read_write> GC: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  if (c >= chunkOff[0]) { return; }
  var g = array<f32, 10>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  for (var k = chunkOff[c + 1u]; k < chunkOff[c + 2u]; k++) {
    let b = shapePairs[k] * 10u;
    for (var j = 0u; j < 10u; j++) { g[j] += G[b + j]; }
  }
  for (var j = 0u; j < 10u; j++) { GC[c * 10u + j] = g[j]; }
}
`;

const ADAM_WGSL = /* wgsl */`
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> P: array<f32>;
@group(0) @binding(2) var<storage, read> GC: array<f32>;
@group(0) @binding(3) var<storage, read> shapeOff: array<u32>;
@group(0) @binding(4) var<storage, read_write> M: array<f32>;
@group(0) @binding(5) var<storage, read_write> V: array<f32>;
@group(0) @binding(6) var<storage, read_write> gradOut: array<f32>;
${USTRUCT}
fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u.N) { return; }
  var g = array<f32, 10>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  for (var k = shapeOff[i]; k < shapeOff[i + 1u]; k++) {
    for (var j = 0u; j < 10u; j++) { g[j] += GC[k * 10u + j]; }
  }
  let b = i * 10u;
  for (var j = 5u; j < 8u; j++) { let c = sig(P[b + j]); g[j] *= c * (1.0 - c); }
  let sa = sig(P[b + 8u]);
  g[8] *= (u.aMax - u.aMin) * sa * (1.0 - sa);
  for (var j = 0u; j < 10u; j++) { gradOut[b + j] = g[j]; }
  if ((u.mode & 1u) == 0u) { return; }
  if (fract(P[b + 9u]) > 0.01) { return; }
  let m9 = i * 9u;
  for (var j = 0u; j < 9u; j++) {
    var lr = u.lrCol;
    if (j < 2u) { lr = u.lrPos; } else if (j < 4u) { lr = u.lrSize; } else if (j == 4u) { lr = u.lrTh; }
    let m = 0.9 * M[m9 + j] + 0.1 * g[j];
    let v = 0.99 * V[m9 + j] + 0.01 * g[j] * g[j];
    M[m9 + j] = m; V[m9 + j] = v;
    var x = P[b + j] - lr * (m * u.c1) / (sqrt(v * u.c2) + 1e-12);
    if (j == 2u || j == 3u) { x = clamp(x, 0.0, 8.0); }
    if (j >= 5u) { x = clamp(x, -9.0, 9.0); }
    P[b + j] = x;
  }
}
`;

const RENDER_WGSL = /* wgsl */`
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read> tileOff: array<u32>;
@group(0) @binding(3) var<storage, read> tileIdx: array<u32>;
@group(0) @binding(4) var<storage, read_write> outImg: array<vec4f>;
${SHARED}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= u.tx * (u.R / 8u)) { return; }
  let tyi = t / u.tx; let txi = t % u.tx;
  var C: array<vec3f, 64>; var Tt: array<f32, 64>;
  for (var p = 0u; p < 64u; p++) { C[p] = vec3f(0.0); Tt[p] = 1.0; }
  let X0 = (f32(txi * 8u) + 0.5) * u.px + u.x0;
  let Y0 = (f32(tyi * 8u) + 0.5) * u.px + u.y0;
  let inv = 1.0 / (u.px * u.soft);
  for (var k = tileOff[t]; k < tileOff[t + 1u]; k++) {
    let sh = loadShape(tileIdx[k]);
    for (var p = 0u; p < 64u; p++) {
      let X = X0 + f32(p & 7u) * u.px; let Y = Y0 + f32(p >> 3u) * u.px;
      let al = sig(clamp(sdf(sh, X, Y) * inv, -40.0, 40.0)) * sh.a;
      C[p] = C[p] * (1.0 - al) + al * sh.col;
      Tt[p] = Tt[p] * (1.0 - al);
    }
  }
  for (var p = 0u; p < 64u; p++) {
    outImg[(tyi * 8u + (p >> 3u)) * u.R + txi * 8u + (p & 7u)] = vec4f(C[p], Tt[p]);
  }
}
`;

const BLIT_WGSL = /* wgsl */`
struct B { R: u32, p0: u32, p1: u32, p2: u32, bg: vec4f };
@group(0) @binding(0) var<uniform> b: B;
@group(0) @binding(1) var<storage, read> img: array<vec4f>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let x = min(u32(pos.x), b.R - 1u); let y = min(u32(pos.y), b.R - 1u);
  let v = img[y * b.R + x];
  return vec4f(v.rgb + v.a * b.bg.rgb, 1.0);
}
`;

// halbe Ausdehnung einer Form in x und y (Leinwand-Pixel)
export function extent(p, b, f = 1) {
  const rx = Math.exp(p[b + 2]) * f, ry = Math.exp(p[b + 3]) * f * ((p[b + 9] | 0) === 2 ? 1 / 32 : 1), c = Math.abs(Math.cos(p[b + 4])), s = Math.abs(Math.sin(p[b + 4]));
  return p[b + 9] >= 1 ? [rx * c + ry * s, rx * s + ry * c] : [Math.hypot(rx * c, ry * s), Math.hypot(rx * s, ry * c)];
}

// Formen den Kacheln zuordnen. Liefert Listen je Kachel (aufsteigend = unten -> oben)
// und, wenn gewuenscht, je Form die Liste ihrer Paare.
export function bin(p, N, R, soft, extraPx = 0, grow = 0, withShapeLists = false, x0 = 0, y0 = 0, span = CANVAS) {
  const px = span / R, tx = R / TILE, T = tx * tx, ts = TILE * px;
  const margin = (6 * soft + 1.5) * px + extraPx;
  const r0 = new Int32Array(N), r1 = new Int32Array(N), c0 = new Int32Array(N), c1 = new Int32Array(N);
  const tileOff = new Uint32Array(T + 1);
  for (let i = 0; i < N; i++) {
    const b = i * NP;
    let [ex, ey] = extent(p, b, 1 + grow); ex += margin; ey += margin;
    const a0 = Math.max(0, Math.floor((p[b] - ex - x0) / ts)), a1 = Math.min(tx - 1, Math.floor((p[b] + ex - x0) / ts));
    const b0 = Math.max(0, Math.floor((p[b + 1] - ey - y0) / ts)), b1 = Math.min(tx - 1, Math.floor((p[b + 1] + ey - y0) / ts));
    c0[i] = a0; c1[i] = a1; r0[i] = b0; r1[i] = b1;
    if (!(a0 <= a1 && b0 <= b1)) { c1[i] = -1; continue; }   // ausserhalb oder NaN
    for (let r = b0; r <= b1; r++) for (let q = a0; q <= a1; q++) tileOff[r * tx + q + 1]++;
  }
  for (let t = 0; t < T; t++) tileOff[t + 1] += tileOff[t];
  const pairs = tileOff[T];
  const tileIdx = new Uint32Array(Math.max(pairs, 1));
  const cur = tileOff.slice(0, T);
  let shapeOff = null, shapePairs = null, sp = 0; const chunks = [0];     // chunks[0] = Anzahl Paeckchen, danach deren Anfaenge
  if (withShapeLists) { shapeOff = new Uint32Array(N + 1); shapePairs = new Uint32Array(Math.max(pairs, 1)); }
  for (let i = 0; i < N; i++) {
    if (shapeOff) { shapeOff[i] = chunks.length - 1; if (c1[i] >= 0) for (let n = (r1[i] - r0[i] + 1) * (c1[i] - c0[i] + 1), a = 0; a < n; a += CH) chunks.push(sp + a); }
    if (c1[i] < 0) continue;
    for (let r = r0[i]; r <= r1[i]; r++) for (let q = c0[i]; q <= c1[i]; q++) {
      const pos = cur[r * tx + q]++;
      tileIdx[pos] = i;
      if (shapePairs) shapePairs[sp++] = pos;
    }
  }
  if (shapeOff) { shapeOff[N] = chunks[0] = chunks.length - 1; chunks.push(sp); }
  return { chunks, tileOff, tileIdx, shapeOff, shapePairs, pairs, T, tx, r0, r1, c0, c1 };
}

export class Engine {
  static async create(canvas, maxN = 4096) {
    if (!navigator.gpu) throw new Error("Dieser Browser kann kein WebGPU. Bitte aktuelles Chrome oder Edge nehmen.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("Keine passende Grafikkarte gefunden.");
    const device = await adapter.requestDevice();
    const e = new Engine();
    e.device = device; e.q = device.queue; e.maxN = maxN; e.adapterInfo = adapter.info || {};
    device.addEventListener?.("uncapturederror", ev => { console.error("WebGPU:", ev.error.message); e.lastError = ev.error.message; });
    e._init(canvas);
    return e;
  }

  _buf(bytes, usage) { return this.device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 4) * 4), usage }); }

  _init(canvas) {
    const d = this.device, BU = GPUBufferUsage;
    const S = BU.STORAGE | BU.COPY_SRC | BU.COPY_DST;
    const mk = code => d.createShaderModule({ code });
    this.pGrad = d.createComputePipeline({ layout: "auto", compute: { module: mk(GRAD_WGSL), entryPoint: "main" } });
    this.pAdam = d.createComputePipeline({ layout: "auto", compute: { module: mk(ADAM_WGSL), entryPoint: "main" } });
    this.pSum = d.createComputePipeline({ layout: "auto", compute: { module: mk(SUM_WGSL), entryPoint: "main" } });
    this.pRender = d.createComputePipeline({ layout: "auto", compute: { module: mk(RENDER_WGSL), entryPoint: "main" } });
    const n = this.maxN;
    this.P = this._buf(n * NP * 4, S); this.M = this._buf(n * 9 * 4, S); this.V = this._buf(n * 9 * 4, S);
    this.gradOut = this._buf(n * NP * 4, S);
    this.shapeOff = this._buf((n + 1) * 4, S);
    this.stageP = this._buf(n * NP * 4, BU.MAP_READ | BU.COPY_DST);
    this.stageG = this._buf(n * NP * 4, BU.MAP_READ | BU.COPY_DST);
    this.maxR = CANVAS;
    const maxT = (this.maxR / TILE) ** 2;
    this.tgt = this._buf(this.maxR * this.maxR * 5 * 4, S);
    this.lossOut = this._buf(maxT * 4, S);
    this.stageL = this._buf(maxT * 4, BU.MAP_READ | BU.COPY_DST);
    this.trainU = Array.from({ length: SLOTS }, () => this._buf(64, BU.UNIFORM | BU.COPY_DST));   // je Schritt ein eigener Satz Einstellungen: viele Schritte in einem Auftrag
    this.trainTileOff = this._buf((maxT + 1) * 4, S);
    this.cap = 0; this._growTrain(1 << 17);
    this.cpu = new Float32Array(0); this.N = 0; this.t = 0; this.R = 256;
    this.x0 = 0; this.y0 = 0; this.span = CANVAS;
    this.zeros = new Float32Array(n * 9);
    if (canvas) {
      this.ctx = canvas.getContext("webgpu");
      this.fmt = navigator.gpu.getPreferredCanvasFormat();
      this.ctx.configure({ device: d, format: this.fmt, alphaMode: "opaque" });
      this.pBlit = d.createRenderPipeline({
        layout: "auto", vertex: { module: mk(BLIT_WGSL), entryPoint: "vs" },
        fragment: { module: mk(BLIT_WGSL), entryPoint: "fs", targets: [{ format: this.fmt }] },
      });
      this.blitU = this._buf(32, BU.UNIFORM | BU.COPY_DST);
    }
  }

  _growTrain(pairs) {
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    for (const b of [this.G, this.trainTileIdx, this.shapePairs, this.GC, this.chunkOff]) b?.destroy();
    const nc = Math.ceil(pairs / CH) + this.maxN + 4;
    this.GC = this._buf(nc * NP * 4, S); this.chunkOff = this._buf(nc * 4, S);
    this.cap = pairs;
    this.G = this._buf(pairs * NP * 4, S);
    this.trainTileIdx = this._buf(pairs * 4, S);
    this.shapePairs = this._buf(pairs * 4, S);
    const d = this.device, e = (b, i) => ({ binding: i, resource: { buffer: b } });
    this.bgGrad = this.trainU.map(tu => d.createBindGroup({ layout: this.pGrad.getBindGroupLayout(0),
      entries: [tu, this.P, this.trainTileOff, this.trainTileIdx, this.tgt, this.G, this.lossOut].map(e) }));
    this.bgAdam = this.trainU.map(tu => d.createBindGroup({ layout: this.pAdam.getBindGroupLayout(0),
      entries: [tu, this.P, this.GC, this.shapeOff, this.M, this.V, this.gradOut].map(e) }));
    this.bgSum = d.createBindGroup({ layout: this.pSum.getBindGroupLayout(0), entries: [this.G, this.chunkOff, this.shapePairs, this.GC].map(e) });
  }

  makeView(R) {
    const BU = GPUBufferUsage, T = (R / TILE) ** 2;
    const v = { R, T, cap: 0 };
    v.u = this._buf(64, BU.UNIFORM | BU.COPY_DST);
    v.tileOff = this._buf((T + 1) * 4, BU.STORAGE | BU.COPY_DST);
    v.out = this._buf(R * R * 16, BU.STORAGE | BU.COPY_SRC);
    v.stage = this._buf(R * R * 16, BU.MAP_READ | BU.COPY_DST);
    return v;
  }

  _uniform(buf, R, mode, h, x0 = 0, y0 = 0, span = CANVAS) {
    const ab = new ArrayBuffer(64), u = new Uint32Array(ab), f = new Float32Array(ab);
    u[0] = R; u[1] = R / TILE; u[2] = this.N; u[3] = mode;
    f[4] = span / R; f[5] = h.soft; f[6] = A_MIN; f[7] = A_MAX;
    f[8] = h.lrPos || 0; f[9] = h.lrSize || 0; f[10] = h.lrTh || 0; f[11] = h.lrCol || 0;
    f[12] = 1 / (1 - Math.pow(0.9, Math.max(this.t, 1))); f[13] = 1 / (1 - Math.pow(0.99, Math.max(this.t, 1)));
    f[14] = x0; f[15] = y0;
    this.q.writeBuffer(buf, 0, ab);
  }

  // Zielbild fuer die Optimierung: je Pixel 5 Werte (vormultipliziertes RGB, Alpha, Gewicht)
  setTarget(R, data) { this.R = R; this.q.writeBuffer(this.tgt, 0, data); }

  uploadParams(arr, N) {
    if (N > this.maxN) throw new Error("zu viele Formen");
    this.N = N; this.cpu = new Float32Array(arr.subarray(0, N * NP));
    this.q.writeBuffer(this.P, 0, this.cpu);
    this.q.writeBuffer(this.M, 0, this.zeros); this.q.writeBuffer(this.V, 0, this.zeros);
    this.t = 0;
  }

  rebin(h, steps = 8) {
    const grow = Math.exp(steps * (h.lrSize || 0)) - 1;
    const b = bin(this.cpu, this.N, this.R, h.soft, steps * (h.lrPos || 0), grow, true, this.x0, this.y0, this.span);
    if (b.pairs > this.cap) this._growTrain(Math.ceil(b.pairs * 1.5));
    this.q.writeBuffer(this.trainTileOff, 0, b.tileOff);
    this.q.writeBuffer(this.trainTileIdx, 0, b.tileIdx, 0, Math.max(b.pairs, 1));
    this.q.writeBuffer(this.shapeOff, 0, b.shapeOff);
    this.q.writeBuffer(this.shapePairs, 0, b.shapePairs, 0, Math.max(b.pairs, 1));
    this.q.writeBuffer(this.chunkOff, 0, Uint32Array.from(b.chunks));
    this.pairs = b.pairs; this.binInfo = b;
  }

  // Schritte hintereinander: list = Einstellungen je Schritt, train = false rechnet nur Fehler und Ableitungen
  _iters(list, train) {
    for (let a = 0; a < list.length; a += SLOTS) {
      const enc = this.device.createCommandEncoder(), part = list.slice(a, a + SLOTS);
      part.forEach((h, i) => {
        if (train) this.t++;
        this._uniform(this.trainU[i], this.R, train ? 1 : 0, h, this.x0, this.y0, this.span);
        let p = enc.beginComputePass();
        p.setPipeline(this.pGrad); p.setBindGroup(0, this.bgGrad[i]);
        p.dispatchWorkgroups(Math.ceil((this.R / TILE) ** 2 / 64)); p.end();
        p = enc.beginComputePass();
        p.setPipeline(this.pSum); p.setBindGroup(0, this.bgSum);
        p.dispatchWorkgroups(Math.ceil(this.binInfo.chunks[0] / 64)); p.end();
        p = enc.beginComputePass();
        p.setPipeline(this.pAdam); p.setBindGroup(0, this.bgAdam[i]);
        p.dispatchWorkgroups(Math.ceil(this.N / 64)); p.end();
      });
      this.q.submit([enc.finish()]);
    }
  }

  async _read(src, stage, bytes, Type = Float32Array) {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, stage, 0, bytes);
    this.q.submit([enc.finish()]);
    await stage.mapAsync(GPUMapMode.READ, 0, bytes);
    const out = new Type(stage.getMappedRange(0, bytes).slice(0));
    stage.unmap();
    return out;
  }

  // n Optimierungsschritte, danach Parameter zurueckholen und neu zuordnen
  async trainChunk(n, h) {
    this._iters(Array(n).fill(h), true);
    const T = (this.R / TILE) ** 2;
    const [p, l] = await Promise.all([this._read(this.P, this.stageP, this.N * NP * 4), this._read(this.lossOut, this.stageL, T * 4)]);
    this.cpu = p;
    let s = 0; for (let i = 0; i < T; i++) s += l[i];
    this.loss = s / (this.R * this.R);
    this.rebin(h, 8);
    return this.loss;
  }

  // n Schritte am Stueck, danach Fehler je Kachel messen und alles auf einmal zurueckholen (nur eine Wartezeit).
  // Die Kachel-Zuordnung bekommt dafuer von Anfang an genug Reserve.
  async trainMany(n, h, end = 1) {
    this.rebin(h, n * (1 + end) / 2);
    this._iters(Array.from({ length: n }, (_, i) => { const f = 1 - (1 - end) * i / n; return { soft: h.soft, lrPos: h.lrPos * f, lrSize: h.lrSize * f, lrTh: h.lrTh * f, lrCol: h.lrCol * f }; }), true);
    this._iters([h], false);
    [this.cpu, this.tileLoss] = await Promise.all([this._read(this.P, this.stageP, this.N * NP * 4), this._read(this.lossOut, this.stageL, (this.R / TILE) ** 2 * 4)]);
  }

  // Ableitungen und Entfernungskosten ohne Schritt (Spalte 9 = Kosten)
  async evalGrad(h) {
    this.rebin(h, 0);
    this._iters([h], false);
    const [g, l] = await Promise.all([this._read(this.gradOut, this.stageG, this.N * NP * 4), this._read(this.lossOut, this.stageL, (this.R / TILE) ** 2 * 4)]);
    let s = 0; for (const x of l) s += x;
    this.loss = s / (this.R * this.R); this.tileLoss = l;
    return g;
  }

  _renderView(v, soft, enc) {
    const b = bin(this.cpu, this.N, v.R, soft);
    if (b.pairs > v.cap || !v.bg) {
      v.tileIdx?.destroy();
      v.cap = Math.max(1 << 14, Math.ceil(b.pairs * 1.5));
      v.tileIdx = this._buf(v.cap * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      v.bg = this.device.createBindGroup({ layout: this.pRender.getBindGroupLayout(0),
        entries: [v.u, this.P, v.tileOff, v.tileIdx, v.out].map((x, i) => ({ binding: i, resource: { buffer: x } })) });
      v.blit = null;
    }
    this.q.writeBuffer(v.tileOff, 0, b.tileOff);
    this.q.writeBuffer(v.tileIdx, 0, b.tileIdx, 0, Math.max(b.pairs, 1));
    this._uniform(v.u, v.R, 0, { soft });
    const p = enc.beginComputePass();
    p.setPipeline(this.pRender); p.setBindGroup(0, v.bg);
    p.dispatchWorkgroups(Math.ceil(v.T / 64)); p.end();
  }

  // Vorschau auf die Zeichenflaeche (Untergrund = Lackfarbe)
  show(v, bgRgb, soft = 0.35) {
    const enc = this.device.createCommandEncoder();
    this._renderView(v, soft, enc);
    const ab = new ArrayBuffer(32); new Uint32Array(ab)[0] = v.R; new Float32Array(ab).set([bgRgb[0], bgRgb[1], bgRgb[2], 1], 4);
    this.q.writeBuffer(this.blitU, 0, ab);
    if (!v.blit) v.blit = this.device.createBindGroup({ layout: this.pBlit.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.blitU } }, { binding: 1, resource: { buffer: v.out } }] });
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store" }] });
    rp.setPipeline(this.pBlit); rp.setBindGroup(0, v.blit); rp.draw(3); rp.end();
    this.q.submit([enc.finish()]);
  }

  // Bild zurueck auf den Prozessor: je Pixel vormultipliziertes RGB + Durchlaessigkeit
  async readView(v, soft = 0.5) {
    const enc = this.device.createCommandEncoder();
    this._renderView(v, soft, enc);
    this.q.submit([enc.finish()]);
    return this._read(v.out, v.stage, v.R * v.R * 16);
  }
}
