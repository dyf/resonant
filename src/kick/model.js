/**
 * Kick drum model: two circular membranes (batter and resonant head) at the ends
 * of a rigid cylindrical shell, coupled through the enclosed air, with an
 * optional port in the resonant head, radiation into the room, tension
 * modulation (pitch glide) and a beater on a pedal.
 *
 * Everything is modal and in mass-normalised coordinates:
 *   heads   in-vacuo modes of a fixed-rim membrane, J_m(j_mn r/a) cos(m theta).
 *           Only cos(m theta) modes: the beater and the port lie on the x axis,
 *           and nothing here (air, tension, radiation) couples cos to sin.
 *   air     pressure modes of the rigid cylinder J_m(s r/a) cos(m theta) cos(p pi z/L),
 *           including the uniform mode (the air spring between the heads).
 *           With Q_k = (N_k / rho c^2) P_k - B_k a (a the head coordinates,
 *           B_k their overlaps with the air mode) the coupled system is symmetric:
 *             a'' + w^2 a + sum_k c_k (w_k q_k + c_k . a) = f
 *             q_k'' + w_k^2 q_k + w_k (c_k . a) = 0,     c_k = sqrt(rho c^2 / N_k) B_k
 *           (q_k mass-normalised Q_k); pressure P_k = sqrt(rho c^2/N_k) (w_k q_k + c_k . a).
 *   port    the air plug in the hole: a piston with no stiffness, inertance of the plug.
 *   room    passive networks on each face's outward volume velocity (see kernel).
 * Overlap integrals are closed forms. Units SI; times in seconds.
 * Parameter values for a 22 x 16 inch kick with Mylar heads.
 */
import { besselJAll, besselTable, besselJ } from './bessel.js';

export const RHO = 1.21, C_AIR = 343;
const MMAX = 40, XMAX = 520;

export const KICK_DEFAULTS = {
  a: 0.2794, L: 0.4064,                     // 22" x 16"
  sigB: 0.53, sigR: 0.35,                   // areal density: 2-ply 7.5 mil batter, 10 mil resonant head
  HB: 0.38e-3, HR: 0.254e-3, E: 4.5e9, nu: 0.3,
  fB: 55, fR: 60,                           // in-vacuo fundamentals of the heads (set their tensions)
  portR: 0, portX: 0.14,                    // port radius (0: no port) and its distance from the axis
  fmaxB: 5000, fmaxR: 1500, fmaxCav: 1200,
  beatX: 0.03, beatRad: 0.03,               // beater offset from the axis and face radius
  t60: 0.8, hfDb: 120,                      // decay of the lowest modes; extra dB/s at 1 kHz (~f^2)
  cavQ: 30, portQ: 4,
  keep: 3e-3,                               // batter modes the beater excites less than this (relative) are left out
  maxModes: 1200,                           // and at most this many modes in all (the CPU budget)
  beaterMass: 0.06,                         // kg: the beater (a drumstick's tip acts like ~0.025)
  mic: [0.05, 0, 0.12],                     // inside mic: x, y, distance from the batter
  frontDist: 1.0,                           // front mic: distance in front of the resonant head
};

let table = null, zeroCache = new Map();
const J = () => (table ??= besselTable(MMAX + 1, XMAX));

/** Zeros of J_m (cached) below xmax. */
function jZeros(m, xmax) {
  let z = zeroCache.get(m);
  if (!z || z.max < xmax) {
    const T = J(), out = [], lim = Math.min(XMAX - 1, Math.max(xmax, z?.max ?? 0) + 20);
    let a = m === 0 ? 0.5 : m * 0.9, fa = T.at(m, a);
    for (let b = a + 0.05; b < lim; b += 0.05) {
      const fb = T.at(m, b);
      if (fa * fb < 0) {
        let lo = a, hi = b, flo = fa;
        for (let it = 0; it < 50; it++) { const mid = 0.5 * (lo + hi), fm = besselJ(m, mid); if (flo * fm <= 0) hi = mid; else { lo = mid; flo = fm; } }
        out.push(0.5 * (lo + hi));
      }
      a = b; fa = fb;
    }
    z = { list: out, max: lim - 1 }; zeroCache.set(m, z);
  }
  return z.list.filter((x) => x <= xmax);
}

/** Zeros of J_m' (small arguments only: air modes). */
function jpZeros(m, xmax) {
  const out = []; const f = (x) => { const v = besselJAll(x, m + 1); return m === 0 ? -v[1] : 0.5 * (v[m - 1] - v[m + 1]); };
  let a = m === 0 ? 0.1 : Math.max(1e-3, m * 0.8), fa = f(a);
  for (let b = a + 0.02; b <= xmax; b += 0.02) {
    const fb = f(b);
    if (fa * fb < 0) { let lo = a, hi = b, flo = fa; for (let it = 0; it < 50; it++) { const mid = 0.5 * (lo + hi), fm = f(mid); if (flo * fm <= 0) hi = mid; else { lo = mid; flo = fm; } } out.push(0.5 * (lo + hi)); }
    a = b; fa = fb;
  }
  return out;
}

/**
 * The physical system: modes, air modes and couplings. Returns plain arrays.
 */
export function kickSystem(p = {}) {
  const P = { ...KICK_DEFAULTS, ...p }, { a, L } = P, T = J();
  const cB = (2 * Math.PI * a * P.fB) / 2.404825557695773, cR = (2 * Math.PI * a * P.fR) / 2.404825557695773;
  // beater face sample points (disc average)
  const disc = [];
  for (let i = 0; i < 12; i++) for (let t = 0; t < 32; t++) {
    const r = P.beatRad * Math.sqrt((i + 0.5) / 12), th = (2 * Math.PI * (t + 0.5)) / 32;
    const x = P.beatX + r * Math.cos(th), y = r * Math.sin(th);
    disc.push([Math.hypot(x, y), Math.atan2(y, x)]);
  }
  const modes = [];
  let kinMax = 0;
  for (const [head, c, fmax, sig] of [[0, cB, P.fmaxB, P.sigB], [1, cR, P.fmaxR, P.sigR]]) {
    const jmax = (2 * Math.PI * fmax * a) / c;
    for (let m = 0; m <= MMAX; m++) {
      for (const j of jZeros(m, Math.min(jmax, XMAX - 2))) {
        const Jm1 = besselJAll(j, m + 1)[m + 1];
        const norm = 1 / Math.sqrt(sig * (m === 0 ? 2 * Math.PI : Math.PI) * (a * a / 2) * Jm1 * Jm1);
        let kin = 0;
        if (head === 0) {
          for (const [r, th] of disc) kin += T.at(m, (j * r) / a) * Math.cos(m * th);
          kin *= norm / disc.length;
          kinMax = Math.max(kinMax, Math.abs(kin));
        }
        modes.push({ head, m, j, w: (c * j) / a, norm, Jm1, kin, lam: (j / a) ** 2 / sig,
          vol: m === 0 ? norm * 2 * Math.PI * (a * a * Jm1) / j : 0 });
      }
    }
  }
  // air modes
  const cav = [];
  for (let m = 0; m <= MMAX; m++) {
    const kmax = (2 * Math.PI * P.fmaxCav) / C_AIR;
    const ss = (m === 0 ? [0] : []).concat(jpZeros(m, kmax * a + 1));
    for (const s of ss) for (let pp = 0; ; pp++) {
      const w = C_AIR * Math.hypot(s / a, (pp * Math.PI) / L);
      if (w > 2 * Math.PI * P.fmaxCav) break;
      const Js = besselJAll(s, m + 1)[m];
      const radial = s === 0 ? (a * a) / 2 : ((a * a) / 2) * (1 - (m * m) / (s * s)) * Js * Js;
      const N = L * (pp === 0 ? 1 : 0.5) * (m === 0 ? 2 * Math.PI : Math.PI) * radial;
      cav.push({ m, s, p: pp, w, Js, sk: (RHO * C_AIR * C_AIR) / N });
    }
  }
  return { P, modes, cav, kinMax };
}

/**
 * Overlap of head mode (j, J_{m+1}(j)) with air mode radial profile J_m(s r/a), times the angular factor.
 * int_0^a r J_m(s r/a) J_m(j r/a) dr = a^2 j J_m(s) J_m'(j) / (s^2 - j^2) with J_m'(j) = -J_{m+1}(j).
 */
function overlap(mode, cm, a) {
  const ang = mode.m === 0 ? 2 * Math.PI : Math.PI;
  const r = (a * a * mode.j * cm.Js * -mode.Jm1) / (cm.s * cm.s - mode.j * mode.j);
  return ang * mode.norm * r;
}

/**
 * The model the engine runs, at simulation rate fs: the kept modes, sorted
 * batter, resonant head, port; per-mode update coefficients; the sparse air
 * coupling; outputs; beater and room parameters.
 */
export function kickModel(p = {}, fs = 48000) {
  const sys = kickSystem(p), { P, cav } = sys, a = P.a, h = 1 / fs;
  // keep batter modes the beater reaches, and any head mode the air reaches
  const airM = new Set(cav.map((c) => c.m));
  const reach = (md) => airM.has(md.m) && md.w < 2 * Math.PI * 2 * P.fmaxCav;
  // the air-reached modes, then batter modes by how strongly the beater drives them, up to maxModes in all
  const byAir = sys.modes.filter(reach), rest = sys.modes.filter((md) => !reach(md) && md.head === 0 && Math.abs(md.kin) > P.keep * sys.kinMax);
  rest.sort((x, y) => Math.abs(y.kin) - Math.abs(x.kin));
  const kept = byAir.concat(rest.slice(0, Math.max(0, P.maxModes - byAir.length)));
  kept.sort((x, y) => x.head - y.head);
  const Mb = kept.filter((m) => m.head === 0).length, Mr = kept.length - Mb, port = P.portR > 0;
  const M = kept.length + (port ? 1 : 0);
  // coupling c_k entries (sparse rows); the port column
  const rows = cav.map(() => []);
  cav.forEach((cm, k) => {
    const sq = Math.sqrt(cm.sk);
    kept.forEach((md, i) => {
      if (md.m !== cm.m) return;
      const face = md.head === 0 ? 1 : (-1) ** cm.p;
      rows[k].push([i, sq * face * overlap(md, cm, a)]);
    });
  });
  let portMass = 0, portA = 0;
  if (port) {
    portA = Math.PI * P.portR ** 2; portMass = RHO * portA * 1.5 * P.portR;
    cav.forEach((cm, k) => {
      const Jx = cm.s === 0 ? 1 : besselJAll((cm.s * P.portX) / a, cm.m + 1)[cm.m];
      rows[k].push([M - 1, (Math.sqrt(cm.sk) * portA * (-1) ** cm.p * Jx) / Math.sqrt(portMass)]);
    });
  }
  const nnz = rows.reduce((s, r) => s + r.length, 0);
  const rowPtr = new Int32Array(cav.length + 1), col = new Int32Array(nnz), val = new Float32Array(nnz);
  { let o = 0; rows.forEach((r, k) => { rowPtr[k] = o; for (const [i, v] of r) { col[o] = i; val[o] = v; o++; } }); rowPtr[cav.length] = o; }

  // per-mode explicit scheme matched to the exact frequency and decay:
  //   (1 + s0) u' = (2 - Kt) u - (1 - s0) u_ + h^2 F
  const coefs = (w, dec) => {
    const R = Math.exp(-dec * h), wd = Math.sqrt(Math.max(w * w - dec * dec, 0));
    const s0 = (1 - R * R) / (1 + R * R);
    return { s0, Kt: 2 - 2 * R * Math.cos(wd * h) * (1 + s0) };
  };
  const decay = (w) => { const f = w / (2 * Math.PI); return 6.9 / P.t60 + ((P.hfDb / 8.686) * (f / 1000) ** 2) / (1 + f / 4000); };
  const A1 = new Float32Array(M), A2 = new Float32Array(M), UD = new Float32Array(M), UDH = new Float32Array(M);
  const LAM = new Float32Array(M), KIN = new Float32Array(M), VOL = new Float32Array(M), W = new Float32Array(M);
  kept.forEach((md, i) => {
    const { s0, Kt } = coefs(md.w, decay(md.w));
    A1[i] = (2 - Kt) / (1 + s0); A2[i] = (1 - s0) / (1 + s0); UD[i] = 1 / (1 + s0); UDH[i] = (h * h) / (1 + s0);
    LAM[i] = md.lam; KIN[i] = md.head === 0 ? md.kin : 0; VOL[i] = md.vol; W[i] = md.w;
  });
  if (port) {
    const i = M - 1, wP = 2 * Math.PI * 60, dec = wP / (2 * P.portQ), { s0 } = coefs(0, dec);
    A1[i] = 2 / (1 + s0); A2[i] = (1 - s0) / (1 + s0); UD[i] = 1 / (1 + s0); UDH[i] = (h * h) / (1 + s0);
    VOL[i] = portA / Math.sqrt(portMass);
  }
  const NC = cav.length, CW = new Float32Array(NC), B1 = new Float32Array(NC), B2 = new Float32Array(NC), CUDH = new Float32Array(NC), OUT = new Float32Array(NC);
  const [mx, my, mz] = P.mic, mr = Math.hypot(mx, my), mth = Math.atan2(my, mx);
  cav.forEach((cm, k) => {
    // the air modes take the plain central-difference stiffness h^2 w^2 (not the exact-frequency one): with it the
    // coupled quadratic form is h^2 |w q + C a|^2 + sum Kt a^2, never negative, so the explicit coupling is stable
    // (exact-frequency air modes made a zero-stiffness port or a slack head grow); the frequency error is < 0.2%
    const { s0 } = coefs(cm.w, cm.w / (2 * P.cavQ) + 3), Kt = h * h * cm.w * cm.w;
    CW[k] = cm.w; B1[k] = (2 - Kt) / (1 + s0); B2[k] = (1 - s0) / (1 + s0); CUDH[k] = (h * h) / (1 + s0);
    const psi = (cm.s === 0 ? 1 : besselJAll((cm.s * mr) / a, cm.m + 1)[cm.m]) * Math.cos(cm.m * mth) * Math.cos((cm.p * Math.PI * mz) / P.L);
    OUT[k] = psi * Math.sqrt(cm.sk);
  });
  // tension modulation: V = beta G^2 per head, G = sum lam u^2, beta = E H / (8 (1 - nu) area)
  const area = Math.PI * a * a;
  const betaB = (P.E * P.HB) / (8 * (1 - P.nu) * area), betaR = (P.E * P.HR) / (8 * (1 - P.nu) * area);
  // room: monopole network on the total outward volume velocity, and a network per face (kernel comments)
  const Mm = (RHO * 0.6133) / (Math.PI * a), Rm = (4 * Math.PI * C_AIR * Mm * Mm) / RHO;
  const Rf = (RHO * C_AIR) / area, Mf = Mm, Cf = a / C_AIR / Rf;
  return {
    P, fs, h, M, Mb, Mr, port, NC, A1, A2, UD, UDH, LAM, KIN, VOL, W, CW, B1, B2, CUDH, OUT, rowPtr, col, val,
    betaB, betaR, room: { Mm, Rm, Mf, Rf, Cf }, beaterMass: P.beaterMass,
    front: { delay: Math.round((P.L / C_AIR) * fs), gain: RHO / (4 * Math.PI * P.frontDist) },
    ids: kept.map((md) => `${md.head}:${md.m}:${md.j.toFixed(6)}`).concat(port ? ['port'] : []),
    kept, cav,
  };
}

/**
 * Batter shapes for drawing: the low modes on a grid's inside cells.
 * Returns { idx (model mode indices), basis (count x NI) }.
 */
export function kickDisplay(model, grid, fmax = 500) {
  const { kept } = model, a = model.P.a, T = J(), G = grid.G, R = grid.R;
  const idx = [];
  kept.forEach((md, i) => { if (md.head === 0 && md.w < 2 * Math.PI * fmax) idx.push(i); });
  const NI = grid.ix.length, basis = new Float32Array(idx.length * NI);
  grid.ix.forEach((k, n) => {
    const x = (k % G) + 0.5 - G / 2, y = Math.floor(k / G) + 0.5 - G / 2;
    const r = Math.min(1, Math.hypot(x, y) / R), th = Math.atan2(y, x);
    idx.forEach((i, q) => { const md = kept[i]; basis[q * NI + n] = md.norm * T.at(md.m, md.j * r) * Math.cos(md.m * th); });
  });
  return { idx: Int32Array.from(idx), basis };
}
