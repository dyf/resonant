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
import { sin, cos, exp } from '../engine/math.js';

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
  cavQ: 1000, portQ: 4,                     // the air in the shell: friction and heat at the walls (a / the 0.1 mm boundary layer); a pillow, far less
  strikeAt: null,                           // where strokes may land (fractions of the radius): modes are kept if any excites them
  keep: 3e-3,                               // batter modes the beater excites less than this (relative) are left out
  maxModes: 1200,                           // and at most this many modes in all (the CPU budget)
  beaterMass: 0.06,                         // kg: the beater (a drumstick's tip acts like ~0.025)
  mic: [0.05, 0, 0.12],                     // inside mic: x, y, distance from the batter
  radOff: 9,                                // 1/s: what the modes off the axis lose to the room at most (from recorded toms)
  topMic: null,                             // close mic over the batter: [distance from the axis (fraction of a), height (m), angle (rad)]
  frontDist: 1.0,                           // front mic: distance in front of the resonant head
  echoN: 0, echoAlpha: 0.3, echoGain: 0,    // the shell's echo above fmaxCav (src/parts/components.js shellEcho): how many
                                            // resonators (0: none), what the walls and pillow absorb, its level
};

/** How fast the air in the shell loses its sound to the walls and the pillow, nepers a second (Sabine). */
function sabine(P) {
  const V = Math.PI * P.a * P.a * P.L, S = 2 * Math.PI * P.a * P.a + 2 * Math.PI * P.a * P.L;
  return 6.9 / ((0.161 * V) / (S * P.echoAlpha));
}

/**
 * The shell's echo (src/parts/components.js shellEcho): N resonators from fmaxCav to 16 kHz (or 0.45 fs), spaced
 * evenly in log frequency with a fixed jitter (no comb), each decaying as Sabine's reverberation time of the shell
 * says (T60 = 0.161 V / (S alpha)). Each one's drive is scaled by its frequency and sqrt(f / 1 kHz), so the bank's
 * response falls as a diffuse field's does: energy per band ~ T60, the same at every frequency. Signs are fixed
 * pseudo-random, so the sum sounds like a room, not a chord. Plain doubles in this order, so the C++ (runtime/src/
 * kick.cpp echoBank) gives the same numbers.
 */
export function echoBank(P, fs) {
  const N = Math.round(P.echoN), h = 1 / fs;
  const EB1 = new Float32Array(N), EB2 = new Float32Array(N), EG = new Float32Array(N), EO = new Float32Array(N);
  if (N > 0) {
    const fLo = P.fmaxCav, fHi = Math.min(16000, 0.45 * fs), dec = sabine(P);
    const frac = (x) => x - Math.floor(x);
    for (let k = 0; k < N; k++) {
      const u = (k + 0.5 + 0.8 * (frac(k * 0.6180339887498949) - 0.5)) / N, f = fLo * Math.pow(fHi / fLo, u), w = 2 * Math.PI * f;
      const R = exp(-dec * h), wd = Math.sqrt(Math.max(w * w - dec * dec, 0)), s0 = (1 - R * R) / (1 + R * R);
      const Kt = 2 - 2 * R * cos(wd * h) * (1 + s0);
      EB1[k] = (2 - Kt) / (1 + s0); EB2[k] = (1 - s0) / (1 + s0);
      EG[k] = (frac(k * 0.7548776662466927) < 0.5 ? -1 : 1) * P.echoGain * ((h * h) / (1 + s0)) * w * Math.sqrt(f / 1000);
      EO[k] = frac(k * 0.5698402909980532) < 0.5 ? -1 : 1;
    }
  }
  return { NE: N, EB1, EB2, EG, EO };
}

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

/** The beater's face: a disc of radius rad centred x0 metres from the axis, on the x axis. */
function beaterDisc(x0, rad) { return { x0, rad }; }
/**
 * A head mode's mean displacement over the beater's face: how hard a stroke there pushes it. A mode solves
 * Helmholtz's equation (k = j / a), and the mean of any solution over a disc is its value at the centre times
 * 2 J1(k rad) / (k rad): exact. (It was sampled at 12 x 32 points, ~2.5 mm apart: the modes whose ripple matched
 * them, ~7 kHz on a 22" kick, came out up to 33 dB too strong, and crowded the kept bank.)
 */
function discWeight(T, m, j, a, norm, { x0, rad }) {
  const kr = (j * rad) / a;
  return norm * T.at(m, (j * x0) / a) * (kr < 1e-9 ? 1 : (2 * T.at(1, kr)) / kr);
}

/**
 * Where a stroke lands: the batter modes' weights (KIN) for a stroke at fraction f of the radius from the
 * centre. The heads, the shell and the air are symmetric about the axis, so only the distance matters to the
 * sound (the angle turns the picture, and the kick's inside mic and port a little: left out). Cached per model.
 */
export function strikeWeights(model, f) {
  const P = model.P, a = P.a, T = J(), lim = Math.max(0, 0.95 - P.beatRad / a);
  const fr = Math.round(Math.min(lim, Math.max(0, f)) * 40) / 40;   // 40 steps across the radius
  const cache = (model.strikeCache ??= new Map());
  let w = cache.get(fr);
  if (!w) {
    const disc = beaterDisc(fr * a, P.beatRad);
    w = new Float32Array(model.M);
    model.kept.forEach((md, i) => { if (md.head === 0) w[i] = discWeight(T, md.m, md.j, a, md.norm, disc); });
    cache.set(fr, w);
  }
  return w;
}

/**
 * A close mic over the batter, Rayleigh's integral without the travel time: the pressure is sum_i TOP_i a_i''
 * with TOP_i = rho / (2 pi) * int phi_i(x') / |x - x'| dA' (the head in a baffle). For the mic at angle 0, the
 * angular integral of cos(m theta') / R is done once per order m and radius, then each mode needs one sum over r.
 * Fills TOP0 (batter modes; the resonant head is far from the mic).
 */
function closeMic(kept, a, [fm, hm], TOP0) {
  // rings across the radius: two per radian of the highest mode's ripple (a mode J_m(j r/a) turns j radians from
  // the centre to the rim). With a fixed 48, the modes whose ripple matched the rings' spacing (~7 kHz on a 22" kick)
  // stopped cancelling and came out 20-40 dB too loud: a whistle in the click
  const mmax = kept.reduce((x, md) => Math.max(x, md.m), 0);
  const NR = Math.max(48, Math.ceil(2 * kept.reduce((x, md) => (md.head === 0 ? Math.max(x, md.j) : x), 0))), NT = 96, rm = fm * a, T = J();
  const ang = new Float64Array((mmax + 1) * NR);   // int cos(m t) / R dt at each radius
  for (let ir = 0; ir < NR; ir++) {
    const r = ((ir + 0.5) / NR) * a;
    for (let it = 0; it < NT; it++) {
      const t = ((it + 0.5) / NT) * 2 * Math.PI, R = Math.sqrt(r * r + rm * rm - 2 * r * rm * cos(t) + hm * hm);
      for (let m = 0; m <= mmax; m++) ang[m * NR + ir] += cos(m * t) / R;
    }
  }
  const dA = (a / NR) * ((2 * Math.PI) / NT);
  kept.forEach((md, i) => {
    if (md.head !== 0) return;
    let s = 0;
    for (let ir = 0; ir < NR; ir++) { const r = ((ir + 0.5) / NR) * a; s += r * T.at(md.m, (md.j * r) / a) * ang[md.m * NR + ir]; }
    TOP0[i] = (RHO / (2 * Math.PI)) * md.norm * s * dA;
  });
}
/** The close mic's weights when it sits at angle psi from the stroke's direction: the modes are cos(m theta). */
function micTurn(kept, TOP0, psi) {
  const w = new Float32Array(TOP0.length);
  kept.forEach((md, i) => { w[i] = TOP0[i] * cos(md.m * psi); });
  return w;
}
/** The close mic's weights after a stroke at angle phi (the modes' frame turns with the stroke). Cached per 1/64 turn. */
export function micWeights(model, phi) {
  if (!model.P.topMic) return null;
  const q = ((Math.round(((model.P.topMic[2] - phi) / (2 * Math.PI)) * 64) % 64) + 64) % 64;
  const cache = (model.micCache ??= new Map());
  let w = cache.get(q);
  if (!w) { w = micTurn(model.kept, model.TOP0, (q / 64) * 2 * Math.PI); cache.set(q, w); }
  return w;
}

/**
 * The physical system: modes, air modes and couplings. Returns plain arrays.
 */
export function kickSystem(p = {}) {
  const P = { ...KICK_DEFAULTS, ...p }, { a, L } = P, T = J();
  const cB = (2 * Math.PI * a * P.fB) / 2.404825557695773, cR = (2 * Math.PI * a * P.fR) / 2.404825557695773;
  const disc = beaterDisc(P.beatX, P.beatRad);
  const reachAt = (P.strikeAt ?? []).map((f) => beaterDisc(f * a, P.beatRad));
  const modes = [];
  let kinMax = 0;
  for (const [head, c, fmax, sig] of [[0, cB, P.fmaxB, P.sigB], [1, cR, P.fmaxR, P.sigR]]) {
    const jmax = (2 * Math.PI * fmax * a) / c;
    for (let m = 0; m <= MMAX; m++) {
      for (const j of jZeros(m, Math.min(jmax, XMAX - 2))) {
        const Jm1 = besselJAll(j, m + 1)[m + 1];
        const norm = 1 / Math.sqrt(sig * (m === 0 ? 2 * Math.PI : Math.PI) * (a * a / 2) * Jm1 * Jm1);
        let kin = 0, reach = 0;
        if (head === 0) {
          kin = discWeight(T, m, j, a, norm, disc);
          reach = Math.abs(kin);
          for (const d of reachAt) reach = Math.max(reach, Math.abs(discWeight(T, m, j, a, norm, d)));
          kinMax = Math.max(kinMax, reach);
        }
        modes.push({ head, m, j, w: (c * j) / a, norm, Jm1, kin, reach, lam: (j / a) ** 2 / sig,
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
  // the air-reached modes, then batter modes by how strongly the beater drives them, up to maxModes in all; those
  // with few nodal diameters count eightfold: they push the most air at the mics, so the click is in them
  const rank = (md) => md.reach * (md.m < 3 ? 8 : 1);
  const byAir = sys.modes.filter(reach), rest = sys.modes.filter((md) => !reach(md) && md.head === 0 && rank(md) > P.keep * sys.kinMax);
  rest.sort((x, y) => rank(y) - rank(x));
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
    const R = exp(-dec * h), wd = Math.sqrt(Math.max(w * w - dec * dec, 0));
    const s0 = (1 - R * R) / (1 + R * R);
    return { s0, Kt: 2 - 2 * R * cos(wd * h) * (1 + s0) };
  };
  // a mode's own loss; those off the axis (m > 0: no net volume, so the room's networks miss them) radiate too, once
  // the head is no longer small beside the wavelength: ~(ka)^4, then level
  const decay = (w, m) => {
    const f = w / (2 * Math.PI), ka = (w * a) / C_AIR, r = (ka * ka) * (ka * ka);
    return 6.9 / P.t60 + ((P.hfDb / 8.686) * (f / 1000) ** 2) / (1 + f / 500) + (m > 0 ? (P.radOff * r) / (1 + r) : 0);
  };
  const A1 = new Float32Array(M), A2 = new Float32Array(M), UD = new Float32Array(M), UDH = new Float32Array(M);
  const K1 = new Float32Array(M), K2 = new Float32Array(M);   // 2 - A1, 1 - A2 from the doubles: small, so float32 keeps the pitch
  const LAM = new Float32Array(M), KIN = new Float32Array(M), VOL = new Float32Array(M), W = new Float32Array(M), TOP0 = new Float32Array(M);
  kept.forEach((md, i) => {
    const { s0, Kt } = coefs(md.w, decay(md.w, md.m));
    A1[i] = (2 - Kt) / (1 + s0); A2[i] = (1 - s0) / (1 + s0); K1[i] = (2 * s0 + Kt) / (1 + s0); K2[i] = (2 * s0) / (1 + s0); UD[i] = 1 / (1 + s0); UDH[i] = (h * h) / (1 + s0);
    // the head's stretch raises the modes' pitch (LAM), but not those above fs/12 (4 kHz): nobody hears them glide, and a
    // hard stroke on a slack head would raise them past what the step can follow (they rang at half the rate)
    LAM[i] = md.w < (2 * Math.PI * fs) / 12 ? md.lam : 0; KIN[i] = md.head === 0 ? md.kin : 0; VOL[i] = md.vol; W[i] = md.w;
  });
  if (P.topMic) closeMic(kept, a, P.topMic, TOP0);
  if (port) {
    const i = M - 1, wP = 2 * Math.PI * 60, dec = wP / (2 * P.portQ), { s0 } = coefs(0, dec);
    A1[i] = 2 / (1 + s0); A2[i] = (1 - s0) / (1 + s0); K1[i] = (2 * s0) / (1 + s0); K2[i] = (2 * s0) / (1 + s0); UD[i] = 1 / (1 + s0); UDH[i] = (h * h) / (1 + s0);
    VOL[i] = portA / Math.sqrt(portMass);
  }
  const NC = cav.length, CW = new Float32Array(NC), B1 = new Float32Array(NC), B2 = new Float32Array(NC), CUDH = new Float32Array(NC), OUT = new Float32Array(NC);
  const [mx, my, mz] = P.mic, mr = Math.hypot(mx, my), mth = Math.atan2(my, mx);
  // with an echo, the walls and pillow absorb these modes too: at fmaxCav as fast as the echo's just above it, and less
  // below (~f^2: a pillow is thin beside a long wave). Left out, the air round 1 kHz rang three times too long
  const decHi = P.echoN > 0 ? sabine(P) : 0, wHi = 2 * Math.PI * P.fmaxCav;
  cav.forEach((cm, k) => {
    // the air modes take the plain central-difference stiffness h^2 w^2 (not the exact-frequency one): with it the
    // coupled quadratic form is h^2 |w q + C a|^2 + sum Kt a^2, never negative, so the explicit coupling is stable
    // (exact-frequency air modes made a zero-stiffness port or a slack head grow); the frequency error is < 0.2%
    const { s0 } = coefs(cm.w, cm.w / (2 * P.cavQ) + 0.3 + decHi * ((cm.w / wHi) * (cm.w / wHi))), Kt = h * h * cm.w * cm.w;
    CW[k] = cm.w; B1[k] = (2 - Kt) / (1 + s0); B2[k] = (1 - s0) / (1 + s0); CUDH[k] = (h * h) / (1 + s0);
    const psi = (cm.s === 0 ? 1 : besselJAll((cm.s * mr) / a, cm.m + 1)[cm.m]) * cos(cm.m * mth) * cos((cm.p * Math.PI * mz) / P.L);
    OUT[k] = psi * Math.sqrt(cm.sk);
  });
  // tension modulation: V = beta G^2 per head, G = sum lam u^2, beta = E H / (8 (1 - nu) area)
  const area = Math.PI * a * a;
  const betaB = (P.E * P.HB) / (8 * (1 - P.nu) * area), betaR = (P.E * P.HR) / (8 * (1 - P.nu) * area);
  // room: monopole network on the total outward volume velocity, and a network per face (kernel comments)
  const Mm = (RHO * 0.6133) / (Math.PI * a), Rm = (4 * Math.PI * C_AIR * Mm * Mm) / RHO;
  const Rf = (RHO * C_AIR) / area, Mf = Mm, Cf = a / C_AIR / Rf;
  return {
    P, fs, h, M, Mb, Mr, port, NC, A1, A2, K1, K2, UD, UDH, LAM, KIN, VOL, W, TOP0, TOP: micTurn(kept, TOP0, P.topMic?.[2] ?? 0), CW, B1, B2, CUDH, OUT, rowPtr, col, val,
    betaB, betaR, room: { Mm, Rm, Mf, Rf, Cf }, beaterMass: P.beaterMass,
    front: { delay: Math.round((P.L / C_AIR) * fs), gain: RHO / (4 * Math.PI * P.frontDist) },
    ...echoBank(P, fs),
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
    idx.forEach((i, q) => { const md = kept[i]; basis[q * NI + n] = md.norm * T.at(md.m, md.j * r) * cos(md.m * th); });
  });
  return { idx: Int32Array.from(idx), basis };
}
