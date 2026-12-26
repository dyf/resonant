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
import { eigh } from '../modal/eigh.js';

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
  // the fuller physics the kick and toms are played with (off here: the NumPy prototype's simpler drum): lugs not quite equally tight, so a head's shapes mix
  // and each sideways one splits in two; the air and the bottom head turned both ways; each shape radiating as it does;
  // the time sound takes from each point of the head to the mic
  whole: 0,
  lugSpread: 0, lugTurn: 0,                 // the lugs' tensions: their spread (standard deviation / mean); how the drum is turned (rad)
  mount: [0, 0, 0],                         // 1/s: what the shell takes, giving on its mount: bouncing, rocking one way and the other
  hfLevel: 1000,                            // Hz: the plastic's loss (hfDb, dB/s) rises as f^2 and levels off round here
  // the kick's own share of it
  airMass: 0,                               // 1: the air each shape carries on its two sides weighs on it (what the coupled air modes leave out)
  t60R: 0,                                  // s: the bottom head's T60 where it is not the batter's (0: it is)
  portLoss: 0,                              // 1/s: the port's air plug (0: from portQ)
  airLoss: [0, 0],                          // 1/s: the shell's air modes: at all pitches, and at 1 kHz (~f^2: the pillow) (0: from cavQ)
  pillow: [0, 0, 100],                      // 1/s, 1/s, Hz: what a pillow against the batter and the bottom head takes. It is soft (a dashpot behind a
                                            // spring): it drags on motion slower than its own rate, and above it only gives, so the highs ring on
  foot: 0, leg: 0,                          // N, N s/m: the foot left on the pedal after a stroke, and how the leg gives
  back: 0.01,                               // m: how far off the head the beater is caught as it bounces back
  direct: 0,                                // 1: topMic is the mic inside the shell: it hears the air's modes up to fmaxCav, the head itself above
  micCut: 0,                                // Hz: what the inside mic itself loses at the low end, 6 dB down twice over here (0: nothing)
  friction: 0,                              // s: the plastic's friction as the head stretches: tension = stretch + friction d(stretch)/dt
  // the snare's own share of it
  floor: [0, 0],                            // m, share: how far under the bottom head the floor is, and how much of its sound comes back off it to topMic (0: not heard)
  wires: [0, 0, 0, 0, 0, 0, 0, 0, 0],       // the snare wires on the bottom head (no weight: none, or thrown off): what they weigh (kg), a wire's own note (Hz), how far
                                            // the strainer pulls their ends past the head (m), the touch's stiffness (N/m a point) and loss (s), the wires' own losses
                                            // (1/s; and as they bend, m2/s), how unlike each other they are (share), their length (m)
};
/** The snare wires: how many, and the points along each that can touch the head. */
export const WIRES = 20, POINTS = 28;
const WIRE_GAP = 0.0022;                    // m, from one wire to the next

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

/** One drum's six lugs: how far each is from the mean tension, in standard deviations. */
const LUGS = [-0.609318, -0.145514, 1.641788, 0.665156, -1.571396, 0.019285];
const LOW = 20;   // shapes with j below this feel the lugs; the finer ones mix too little to hear (0.2-0.5 dB, no pitch)
/** A shape's angular factor: cos(m t), or sin(m t) for the one turned a quarter wave. */
const turned = (sg, x) => (sg ? sin(x) : cos(x));

/** Gauss-Legendre nodes and weights on 0..1. */
function gauss(n) {
  const x = new Float64Array(n), w = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let z = cos((Math.PI * (i + 0.75)) / (n + 0.5)), d = 1;
    for (let it = 0; it < 30; it++) {
      let p = 1, o = 0;
      for (let l = 1; l <= n; l++) { const y = ((2 * l - 1) * z * p - (l - 1) * o) / l; o = p; p = y; }
      d = (n * (z * p - o)) / (z * z - 1); z -= p / d;
    }
    x[i] = (z + 1) / 2; w[i] = 1 / ((1 - z * z) * d * d);
  }
  return { x, w };
}

/**
 * The low shapes of a head whose lugs are not equally tight. The tension in the head's plane obeys Laplace's equation, so
 * the lugs' unevenness reaches inwards as (r/a)^q cos(q theta), q = 1, 2, 3 (six lugs show no more). In units of the
 * mean tension and the radius: the stiffness is j^2 on the diagonal plus spread K, K_ij = int f grad phi_i . grad phi_j
 * over the even head's shapes; its eigenvectors are the uneven head's shapes. The tuning does not enter: one for all.
 * -> { shapes: [{ m, j, sg }], V: rows, the uneven head's shapes in the even ones, lam: (w a / c)^2, jj: j^2 as the
 *      stretch sees it, axi: how much of each is m = 0, m = 1 along x, m = 1 along y }
 */
const lugCache = new Map();
export function lugShapes(spread) {
  let S = lugCache.get(spread);
  if (S) return S;
  const shapes = [], T = J();
  for (const sg of [0, 1]) for (let m = sg; m <= MMAX; m++) for (const j of jZeros(m, LOW)) shapes.push({ m, j, sg });
  const N = shapes.length, NT = 64, NR = 64, g = gauss(NR), dt = (2 * Math.PI) / NT;
  const f = [];   // the tension's change at the angles, for q = 1, 2, 3
  for (let q = 1; q <= 3; q++) {
    let a = 0, b = 0;
    for (let l = 0; l < 6; l++) { a += LUGS[l] * cos((q * l * Math.PI) / 3); b += LUGS[l] * sin((q * l * Math.PI) / 3); }
    const k = (q < 3 ? 2 : 1) / 6, y = new Float64Array(NT);
    for (let t = 0; t < NT; t++) y[t] = k * (a * cos(q * t * dt) + b * sin(q * t * dt));
    f.push(y);
  }
  const rad = shapes.map(({ m, j, sg }) => {
    const Jm1 = besselJAll(j, m + 1)[m + 1], no = 1 / Math.sqrt(((m === 0 ? 2 * Math.PI : Math.PI) / 2) * Jm1 * Jm1);
    const dr = new Float64Array(NR), dq = new Float64Array(NR), c = new Float64Array(NT), s = new Float64Array(NT);
    for (let i = 0; i < NR; i++) { const x = j * g.x[i], v = T.at(m, x); dr[i] = no * j * ((m / x) * v - T.at(m + 1, x)); dq[i] = no * (m / g.x[i]) * v; }
    for (let t = 0; t < NT; t++) { c[t] = turned(sg, m * t * dt); s[t] = sg ? cos(m * t * dt) : -sin(m * t * dt); }
    return { dr, dq, c, s };
  });
  const A = new Float64Array(N * N);
  for (let i = 0; i < N; i++) for (let k = i; k < N; k++) {
    const x = rad[i], y = rad[k];
    let sum = 0;
    for (let q = 1; q <= 3; q++) {
      const fq = f[q - 1];
      let ar = 0, aq = 0, br = 0, bq = 0;
      for (let t = 0; t < NT; t++) { ar += x.c[t] * y.c[t] * fq[t]; aq += x.s[t] * y.s[t] * fq[t]; }
      for (let r = 0; r < NR; r++) {
        let w = g.w[r] * g.x[r];
        for (let p = 0; p < q; p++) w *= g.x[r];
        br += w * x.dr[r] * y.dr[r]; bq += w * x.dq[r] * y.dq[r];
      }
      sum += (ar * br + aq * bq) * dt;
    }
    A[i * N + k] = A[k * N + i] = spread * sum + (i === k ? shapes[i].j * shapes[i].j : 0);
  }
  const { values: lam, vectors: V } = eigh(A, N), jj = new Float64Array(N), axi = [new Float64Array(N), new Float64Array(N), new Float64Array(N)];
  for (let q = 0; q < N; q++) shapes.forEach(({ m, j, sg }, i) => {
    const v = V[q * N + i], v2 = v * v;
    jj[q] += v2 * j * j;
    if (m === 0) axi[0][q] += v2; else if (m === 1) axi[1 + sg][q] += v2;
  });
  S = { shapes, V, lam, jj, axi };
  lugCache.set(spread, S);
  return S;
}
/** Weights given for the even head's low shapes (the first of w), as the uneven head's shapes see them. */
function mixed(lugs, w) {
  if (!lugs) return w;
  const N = lugs.shapes.length, out = w.slice();
  for (let q = 0; q < N; q++) {
    let s = 0;
    for (let i = 0; i < N; i++) s += lugs.V[q * N + i] * w[i];
    out[q] = s;
  }
  return out;
}

/**
 * How many times heavier the air makes a head's shape m, j (kg/m2 sig): a shape finer than the sound's wavelength holds
 * the air near it, rho / k on each side. Inside, the shell's end closes it off (coth) and the coupled air modes below
 * fmaxCav bring their part of it already; outside, the room's networks bring the fundamental's.
 */
function airMass(m, j, sig, { a, L, fmaxCav }) {
  const k = j / a, kL = k * L, top = (2 * Math.PI * fmaxCav) / C_AIR, e = exp(-2 * kL);
  let got = 0;
  for (let p = 0; p < 60; p++) {
    const kz = (p * Math.PI) / L;
    if (k * k + kz * kz < top * top) got += (p > 0 ? 2 : 1) / kL / (1 + (kz * kz) / (k * k));
  }
  return 1 + ((RHO / k) * ((m === 0 && j < 3 ? 0 : 1) + Math.max(0, (1 + e) / (1 - e) - got))) / sig;
}

/** What a head's shape m, j, moving at w, loses to the air on its open side: Rayleigh's integral in the far field, 1/s. */
let sphere = null;
function radiates(m, j, w, norm, Jm1, a) {
  const k = w / C_AIR, T = J();
  if (k * a < 0.25 * m) return 0;   // nothing at all below this
  sphere ??= gauss(32);
  let s = 0;
  for (let i = 0; i < 32; i++) {
    const sn = sin((sphere.x[i] * Math.PI) / 2), x = k * a * sn;
    let dn = j * j - x * x;
    if (Math.abs(dn) < 1e-3) dn = 1e-3;
    const I = (a * a * j * Jm1 * T.at(m, x)) / dn;
    s += I * I * sn * sphere.w[i];
  }
  return ((RHO * C_AIR * k * k) / (8 * Math.PI * Math.PI)) * norm * norm * 4 * Math.PI * Math.PI * (m === 0 ? 2 * Math.PI : Math.PI) * s * (Math.PI / 2);
}

/**
 * Where a stroke lands: the batter modes' weights (KIN) for a stroke at fraction f of the radius from the
 * centre, at angle phi. With even lugs the heads, the shell and the air are symmetric about the axis, so only the
 * distance matters to the sound (the angle turns the picture, and the kick's inside mic and port a little: left out);
 * the shapes uneven lugs make stay where they are, so there the angle matters. Cached per model.
 */
export function strikeWeights(model, f, phi = 0) {
  const P = model.P, a = P.a, lim = Math.max(0, 0.95 - P.beatRad / a);
  const fr = Math.round(Math.min(lim, Math.max(0, f)) * 40) / 40;   // 40 steps across the radius
  const q = model.lugs ? turn64(phi) : 0, key = fr * 1000 + q / 100;
  const cache = (model.strikeCache ??= new Map());
  let w = cache.get(key);
  if (!w) { w = landing(model.kept, model.lugs, P, model.M, fr * a, (q / 64) * 2 * Math.PI); cache.set(key, w); }
  return w;
}
/**
 * A set of weights without its dust: what is under 1e-9 of the largest (180 dB) is a mode the stroke or the mic misses, and
 * 0. Near a head's centre that is a third of them, some so small (subnormal) that many processors take 100 times longer over each.
 */
function clean(w) {
  let big = 0;
  for (const x of w) big = Math.max(big, Math.abs(x));
  for (let i = 0; i < w.length; i++) if (Math.abs(w[i]) < 1e-9 * big) w[i] = 0;
  return w;
}
/** The weights of a stroke x0 metres from the centre at angle phi. */
function landing(kept, lugs, P, M, x0, phi) {
  const T = J(), disc = beaterDisc(x0, P.beatRad), w = new Float32Array(M), low = lugs ? lugs.shapes.length : 0;
  kept.forEach((md, i) => { if (md.head === 0) w[i] = discWeight(T, md.m, md.j, P.a, md.norm, disc) * (i < low ? turned(md.sg, md.m * (phi + P.lugTurn)) : 1); });
  return clean(mixed(lugs, w));
}
/** An angle as 0..63 sixty-fourths of a turn. */
const turn64 = (x) => ((Math.round((x / (2 * Math.PI)) * 64) % 64) + 64) % 64;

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
/**
 * The mic over the batter with the time sound takes to it from each point of the head: p(t) = rho / (2 pi) int
 * a''(t - R/c) / R. A mode rings at one frequency, so a delay turns it: the pressure is sum_i TOP_i a_i'' + TOS_i a_i'
 * with TOP the integral of cos(w R/c) / R and TOS w times that of sin(w R/c) / R (R from the head's nearest point: the
 * delay all share is left out). The mic inside the shell (cut: Hz) hears the head this way only above the coupled air's
 * modes, which bring what is below: each mode's share fades in round there; and the delay stays, to lie right with them. The integral round the head is done at every 200 Hz and read between with a cubic;
 * its phase is taken from the middle distance, so it turns slowly from one frequency to the next.
 * The bottom head (head 1), off the floor, the same way (share: of what comes back).
 */
function travelMic(kept, a, [fm, hm], TOP0, TOS0, cut = 0, head = 0, share = 1) {
  let jm = 0, wm = 0, mm = 0;
  for (const md of kept) if (md.head === head) { jm = Math.max(jm, md.j); wm = Math.max(wm, md.w); mm = Math.max(mm, md.m); }
  const NR = Math.max(48, Math.ceil(1.5 * jm)), NT = 80, dw = 2 * Math.PI * 200, NF = Math.floor(wm / dw) + 4, rm = fm * a, nm = mm + 1, T = J();
  const R = new Float64Array(NR * NT), ct = new Float64Array(NT * nm);
  let near = Infinity, far = 0;
  for (let t = 0; t < NT; t++) {
    const th = ((t + 0.5) / NT) * Math.PI, c = cos(th);
    for (let m = 0; m < nm; m++) ct[t * nm + m] = cos(m * th);
    for (let r = 0; r < NR; r++) { const x = ((r + 0.5) / NR) * a, y = Math.sqrt(x * x + rm * rm - 2 * x * rm * c + hm * hm); R[r * NT + t] = y; near = Math.min(near, y); far = Math.max(far, y); }
  }
  const mid = 0.5 * (near + far), A = new Float64Array(NF * nm * NR), B = new Float64Array(NF * nm * NR), u = new Float64Array(nm), v = new Float64Array(nm);
  // frequency q - 1 at row q (the cubic reads one below); from one to the next the phase turns by dw (R - mid) / c
  for (let r = 0; r < NR; r++) {
    const c = new Float64Array(NT), s = new Float64Array(NT), dc = new Float64Array(NT), ds = new Float64Array(NT);
    for (let t = 0; t < NT; t++) { const y = R[r * NT + t], p = (dw * (y - mid)) / C_AIR; dc[t] = cos(p); ds[t] = sin(p); c[t] = dc[t] / y; s[t] = -ds[t] / y; }
    for (let q = 0; q < NF; q++) {
      u.fill(0); v.fill(0);
      for (let t = 0; t < NT; t++) {
        const x = c[t], y = s[t], o = t * nm;
        for (let m = 0; m < nm; m++) { u[m] += x * ct[o + m]; v[m] += y * ct[o + m]; }
        c[t] = x * dc[t] - y * ds[t]; s[t] = y * dc[t] + x * ds[t];
      }
      for (let m = 0; m < nm; m++) { A[(q * nm + m) * NR + r] = u[m]; B[(q * nm + m) * NR + r] = v[m]; }
    }
  }
  const dA = (a / NR) * ((2 * Math.PI) / NT), n = nm * NR;
  kept.forEach((md, i) => {
    if (md.head !== head) return;
    const z = md.w / dw, l = Math.floor(z), e = z - l, o = (l * nm + md.m) * NR;
    const g0 = (-e * (e - 1) * (e - 2)) / 6, g1 = ((e + 1) * (e - 1) * (e - 2)) / 2, g2 = (-(e + 1) * e * (e - 2)) / 2, g3 = ((e + 1) * e * (e - 1)) / 6;
    let x = 0, y = 0;
    for (let r = 0; r < NR; r++) {
      const f = ((r + 0.5) / NR), k = f * a * T.at(md.m, md.j * f), p = o + r;
      x += k * (g0 * A[p] + g1 * A[p + n] + g2 * A[p + 2 * n] + g3 * A[p + 3 * n]);
      y += k * (g0 * B[p] + g1 * B[p + n] + g2 * B[p + 2 * n] + g3 * B[p + 3 * n]);
    }
    const ph = (md.w * (cut > 0 ? mid : mid - near)) / C_AIR, c = cos(ph), s = sin(ph), k = (RHO / (2 * Math.PI)) * md.norm * dA * above(md.w, cut) * share;
    TOP0[i] = k * (x * c - y * s); TOS0[i] = k * (y * c + x * s) * md.w;
  });
}
/** How much of a tone at w the inside mic hears straight from the head: none well below cut (Hz), all of it well above. */
function above(w, cut) {
  if (!(cut > 0)) return 1;
  const x = (2 * Math.PI * cut) / w, r = x * x, r3 = r * r * r;
  return 1 / (1 + r3 * r3);
}
/**
 * The close mic's weights when it sits at angle psi from the stroke's direction: the modes are cos(m theta), turning
 * with the stroke; those the lugs make stay where they are, and the mic at its own angle to them. TOP then TOS.
 */
function micTurn({ kept, lugs, P, M, TOP0, TOS0 }, psi) {
  const one = (T0) => {
    const w = new Float32Array(M), low = lugs ? lugs.shapes.length : 0;
    kept.forEach((md, i) => { w[i] = T0[i] * (i < low || (md.head === 1 && P.floor[1] > 0) ? turned(md.sg, md.m * ((P.topMic?.[2] ?? 0) + P.lugTurn)) : cos(md.m * psi)); });
    return clean(mixed(lugs, w));
  };
  const w = new Float32Array(2 * M);
  w.set(one(TOP0)); if (P.whole) w.set(one(TOS0), M);
  return w;
}
/** The close mic's weights (TOP then TOS) after a stroke at angle phi (the modes' frame turns with the stroke). Cached per 1/64 turn. */
export function micWeights(model, phi) {
  if (!model.P.topMic) return null;
  const q = ((Math.round(((model.P.topMic[2] - phi) / (2 * Math.PI)) * 64) % 64) + 64) % 64;
  const cache = (model.micCache ??= new Map());
  let w = cache.get(q);
  if (!w) { w = micTurn(model, (q / 64) * 2 * Math.PI); cache.set(q, w); }
  return w;
}

/**
 * The physical system: modes, air modes and couplings. Returns plain arrays.
 */
export function kickSystem(p = {}, fs = 48000) {
  const P = { ...KICK_DEFAULTS, ...p }, { a, L } = P, T = J();
  const cB = (2 * Math.PI * a * P.fB) / 2.404825557695773, cR = (2 * Math.PI * a * P.fR) / 2.404825557695773;
  const disc = beaterDisc(P.beatX, P.beatRad);
  const reachAt = (P.strikeAt ?? []).map((f) => beaterDisc(f * a, P.beatRad));
  const modes = [];
  let kinMax = 0;
  const lugs = P.whole ? lugShapes(P.lugSpread) : null;
  // with uneven lugs the batter's low shapes come first (both turns), then its finer ones (one, turning with the stroke),
  // then the bottom head's (both turns)
  const topR = P.wires[0] > 0 ? Math.min(P.fmaxR, 0.4 * fs) : P.fmaxR;   // (no shape the simulation's rate can't follow)
  const lists = lugs
    ? [[0, cB, P.fmaxB, P.sigB, 0, 0, LOW], [0, cB, P.fmaxB, P.sigB, 1, 0, LOW], [0, cB, P.fmaxB, P.sigB, 0, LOW, XMAX],
      [1, cR, topR, P.sigR, 0, 0, XMAX], [1, cR, topR, P.sigR, 1, 0, XMAX]]
    : [[0, cB, P.fmaxB, P.sigB, 0, 0, XMAX], [1, cR, P.fmaxR, P.sigR, 0, 0, XMAX]];
  for (const [head, c, fmax, sig, sg, jLo, jHi] of lists) {
    const jmax = jHi === LOW ? LOW : (2 * Math.PI * fmax * a) / c;
    for (let m = sg; m <= MMAX; m++) {
      for (const j of jZeros(m, Math.min(jmax, XMAX - 2))) {
        if (j <= jLo) continue;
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
          vol: m === 0 ? norm * 2 * Math.PI * (a * a * Jm1) / j : 0, sg });
      }
    }
  }
  // air modes
  const cav = [];
  for (let sg = 0; sg <= (lugs ? 1 : 0); sg++) for (let m = sg; m <= MMAX; m++) {
    const kmax = (2 * Math.PI * P.fmaxCav) / C_AIR;
    const ss = (m === 0 ? [0] : []).concat(jpZeros(m, kmax * a + 1));
    for (const s of ss) for (let pp = 0; ; pp++) {
      const w = C_AIR * Math.hypot(s / a, (pp * Math.PI) / L);
      if (w > 2 * Math.PI * P.fmaxCav) break;
      const Js = besselJAll(s, m + 1)[m];
      const radial = s === 0 ? (a * a) / 2 : ((a * a) / 2) * (1 - (m * m) / (s * s)) * Js * Js;
      const N = L * (pp === 0 ? 1 : 0.5) * (m === 0 ? 2 * Math.PI : Math.PI) * radial;
      cav.push({ m, s, p: pp, w, Js, sk: (RHO * C_AIR * C_AIR) / N, sg });
    }
  }
  return { P, modes, cav, kinMax, lugs };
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

/** The main axes (V's columns, the longest first) of a symmetric n x n matrix and their sizes, by Jacobi's rotations. */
function mainAxes(C, n) {
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 12; sweep++) for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
    const c0 = C[p * n + q];
    if (c0 === 0) continue;
    const z = (C[q * n + q] - C[p * n + p]) / (2 * c0), t = (z < 0 ? -1 : 1) / (Math.abs(z) + Math.sqrt(1 + z * z)), c = 1 / Math.sqrt(1 + t * t), s = t * c;
    for (let i = 0; i < n; i++) { const x = C[i * n + p], y = C[i * n + q]; C[i * n + p] = c * x - s * y; C[i * n + q] = s * x + c * y; }
    for (let i = 0; i < n; i++) { const x = C[p * n + i], y = C[q * n + i]; C[p * n + i] = c * x - s * y; C[q * n + i] = s * x + c * y; }
    for (let i = 0; i < n; i++) { const x = V[i * n + p], y = V[i * n + q]; V[i * n + p] = c * x - s * y; V[i * n + q] = s * x + c * y; }
  }
  const by = Array.from({ length: n }, (_, i) => i).sort((x, y) => C[y * n + y] - C[x * n + x]), out = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i * n + j] = V[i * n + by[j]];
  return { V: out, size: by.map((i) => C[i * n + i]) };
}

/**
 * The snare wires: WIRES strings of POINTS points each, side by side across the bottom head's middle, along x, each point
 * free to lift off the head and push back on it. The wires lie even about both axes, and so do the head's shapes (even or odd),
 * so four sums over a quarter of the points, one for each class of shape, serve all of them: a quarter of the work.
 * Across the wires the head is smooth, so a few combinations of each class's rows of points do for all ten (NV: 6
 * with shapes to 17 kHz, 4 to 8 kHz: what is left out is under 1% of the largest, 40 dB down).
 *   WV    the combinations: how much of each a row is, class by class
 *   FQ    each class's shapes in them, at the points of the quarter x > 0, y > 0 (rows: points)
 *   GG    how far a push at one point moves the head at another within the step, in them, class by class
 *   GS    the most a point can move for a push of 1 everywhere: what the solver's passes step by
 */
function wireModel(P, kept, cls, UDH, h) {
  const [mass, hz, pull, touch, touchLoss, loss, bendLoss, uneven, len] = P.wires, T = J(), a = P.a, first = kept.findIndex((md) => md.head === 1);
  const HW = WIRES / 2, HP = POINTS / 2, QP = HW * HP, dx = len / (POINTS + 1), im = (h * h * WIRES * POINTS) / mass;
  const n = [0, 0, 0, 0];
  for (let i = first; i < kept.length; i++) n[cls(kept[i])]++;
  const sum = new Float64Array(QP), ends = [], shapes = [], axes = [];
  for (let g = 0, at = first; g < 4; at += n[g++]) {
    const N = n[g], A = new Float32Array(QP * N), C = new Float64Array(HW * HW);
    for (let q = 0; q < QP; q++) {
      const x = (HP + (q % HP) + 1) * dx - len / 2, y = (0.5 + Math.floor(q / HP)) * WIRE_GAP, r = Math.sqrt(x * x + y * y) / a, th = Math.atan2(y, x);
      for (let i = 0; i < N; i++) { const md = kept[at + i]; A[q * N + i] = md.norm * T.at(md.m, md.j * r) * turned(md.sg, md.m * th); }
    }
    for (let l = 0; l < HW; l++) for (let k = 0; k <= l; k++) {
      let z = 0;
      for (let i = 0; i < HP * N; i++) z += A[l * HP * N + i] * A[k * HP * N + i];
      C[l * HW + k] = C[k * HW + l] = z;
    }
    shapes.push(A); axes.push(mainAxes(C, HW)); ends.push(at + N);
  }
  const NV = Math.max(...axes.map(({ size }) => size.filter((s) => s > 1e-4 * size[0]).length));   // (sizes squared)
  const RP = NV * HP, FQ = new Float32Array(RP * (kept.length - first)), GG = new Float32Array(4 * RP * RP), WV = new Float32Array(4 * HW * NV);
  for (let g = 0, at = first; g < 4; at += n[g++]) {
    const N = n[g], o = RP * (at - first), A = shapes[g], { V } = axes[g];
    for (let l = 0; l < HW; l++) for (let v = 0; v < NV; v++) {
      const c = (WV[(g * HW + l) * NV + v] = V[l * HW + v]);
      for (let i = 0; i < HP * N; i++) FQ[o + v * HP * N + i] += c * A[l * HP * N + i];
    }
    const at4 = g * RP * RP;
    for (let q = 0; q < RP; q++) for (let r = 0; r <= q; r++) {
      let z = 0;
      for (let i = 0; i < N; i++) z += FQ[o + q * N + i] * UDH[at + i] * FQ[o + r * N + i];
      GG[at4 + q * RP + r] = GG[at4 + r * RP + q] = z;
    }
    for (let q = 0; q < QP; q++) for (let r = 0; r <= q; r++) {   // the same between the points themselves
      const lq = Math.floor(q / HP), lr = Math.floor(r / HP);
      let z = 0;
      for (let v = 0; v < NV; v++) for (let u = 0; u < NV; u++) z += V[lq * HW + v] * V[lr * HW + u] * GG[at4 + (v * HP + (q % HP)) * RP + u * HP + (r % HP)];
      sum[q] += Math.abs(z); if (r !== q) sum[r] += Math.abs(z);
    }
  }
  // no two wires alike: each its own note and pull, always the same ones
  let seed = 12345;
  const some = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return ((seed >>> 8) / 16777216) * 2 - 1; };
  const wc = new Float32Array(WIRES), wp = new Float32Array(WIRES);
  for (let l = 0; l < WIRES; l++) { const c = Math.min(0.95, (2 * len * hz * (1 + uneven * some()) * h) / dx); wc[l] = c * c; wp[l] = pull * (1 + uneven * some()); }
  const ROW = 4 * Math.ceil(HP / 4), GS = new Float32Array(HW * ROW);   // (rows ROW apart, as the solver has them: whole vectors)
  for (let q = 0; q < QP; q++) GS[Math.floor(q / HP) * ROW + (q % HP)] = sum[q];
  return { QP, NV, ends, WV, FQ, GG, GS, wc, wp, im, kc: touch, dck: (touchLoss * touch) / h, wloss: loss * h, wbend: (bendLoss * h) / (dx * dx) };
}

/**
 * The model the engine runs, at simulation rate fs: the kept modes, sorted
 * batter, resonant head, port; per-mode update coefficients; the sparse air
 * coupling; outputs; beater and room parameters.
 */
export function kickModel(p = {}, fs = 48000) {
  const sys = kickSystem(p, fs), { P, cav, lugs } = sys, a = P.a, h = 1 / fs, low = lugs ? lugs.shapes.length : 0;
  // keep batter modes the beater reaches, and any head mode the air reaches
  const airM = new Set(cav.map((c) => c.m));
  // (with uneven lugs: the batter's low shapes, all of them, and the bottom head's; the air pushes the finer ones too little to hear)
  const wired = P.wires[0] > 0;   // (the wires rattle on the bottom head at every pitch: all of its shapes, class by class: wireModel)
  const cls = (md) => 2 * md.sg + ((md.m + md.sg) & 1);
  const nearAir = (md) => (wired && md.head === 1) || (airM.has(md.m) && md.w < 2 * Math.PI * 2 * P.fmaxCav);
  const cBatter = (2 * Math.PI * a * P.fB) / 2.404825557695773;
  const reach = lugs ? (md) => (md.head === 0 ? md.j <= LOW : nearAir(md)) : nearAir;
  // the air-reached modes, then batter modes by how strongly the beater drives them, up to maxModes in all; those
  // with few nodal diameters count eightfold: they push the most air at the mics, so the click is in them
  const rank = (md) => md.reach * (md.m < 3 ? 8 : 1);
  const byAir = sys.modes.filter(reach), rest = sys.modes.filter((md) => !reach(md) && md.head === 0 && rank(md) > P.keep * sys.kinMax);
  rest.sort((x, y) => rank(y) - rank(x));
  const kept = byAir.concat(rest.slice(0, Math.max(0, P.maxModes - byAir.length)));
  kept.sort((x, y) => x.head - y.head || (wired && x.head ? cls(x) - cls(y) : 0));
  const Mb = kept.filter((m) => m.head === 0).length, Mr = kept.length - Mb, port = P.portR > 0;
  const M = kept.length + (port ? 1 : 0);
  const heavy = kept.map((md) => (P.airMass ? airMass(md.m, md.j, md.head ? P.sigR : P.sigB, P) : 1));   // each shape's mass with its air, over its own
  if (P.airMass) kept.forEach((md, i) => { md.w /= Math.sqrt(heavy[i]); });
  // coupling c_k entries (sparse rows); the port column
  const rows = cav.map(() => []);
  cav.forEach((cm, k) => {
    const sq = Math.sqrt(cm.sk);
    if (lugs) {   // the low shapes through the lugs' mixing (what is under 1/300 of the row's largest, or 1/100 in the kick, is left out), then the bottom head
      const c = new Float64Array(low);
      for (let i = 0; i < low; i++) if (kept[i].m === cm.m && kept[i].sg === cm.sg) c[i] = sq * overlap(kept[i], cm, a);
      const row = Array.from(mixed(lugs, c), (v, i) => [i, v]);
      kept.forEach((md, i) => { if (md.head === 1 && md.m === cm.m && md.sg === cm.sg) row.push([i, sq * (-1) ** cm.p * overlap(md, cm, a)]); });
      // the mic inside hears the click through the air, so the batter's finer shapes push it too (they lie as the stroke does, at angle 0)
      if (P.direct) kept.forEach((md, i) => { if (md.head === 0 && i >= low && md.m === cm.m && md.w < 2 * Math.PI * 2 * P.fmaxCav) row.push([i, sq * turned(cm.sg, cm.m * P.lugTurn) * overlap(md, cm, a)]); });
      const big = row.reduce((x, [, v]) => Math.max(x, Math.abs(v)), 0) / (P.direct ? 100 : 300);
      for (const e of row) if (Math.abs(e[1]) > big) rows[k].push(e);
      return;
    }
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
      rows[k].push([M - 1, ((Math.sqrt(cm.sk) * portA * (-1) ** cm.p * Jx) / Math.sqrt(portMass)) * turned(cm.sg, cm.m * P.lugTurn)]);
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
  // the whole of it, for mode i: the plastic's own loss, what it radiates, and what the shell takes on its mount
  const even = lugs ? kept.map((md, i) => (md.m > 0 ? radiates(md.m, md.j, md.w, md.norm, md.Jm1, a) / heavy[i] : 0)) : null;
  const decays = (w, i) => {
    const f = w / (2 * Math.PI), f2 = f * f, md = kept[i], [R0, R1, R2] = P.mount;
    let rad = even[i], shell = md.m === 0 ? R0 : md.m === 1 ? (md.head === 0 ? 0.5 * (R1 + R2) : md.sg ? R2 : R1) : 0;
    if (i < low) {
      rad = 0;
      for (let k = 0; k < low; k++) { const v = lugs.V[i * low + k]; rad += v * v * even[k]; }
      shell = R0 * lugs.axi[0][i] + R1 * lugs.axi[1][i] + R2 * lugs.axi[2][i];
    }
    return 6.9 / (md.head === 1 && P.t60R > 0 ? P.t60R : P.t60) + ((P.hfDb / 8.686) * f2) / (f2 + P.hfLevel * P.hfLevel) + P.pillow[md.head] / (1 + f2 / (P.pillow[2] * P.pillow[2])) + rad + shell;
  };
  const A1 = new Float32Array(M), A2 = new Float32Array(M), UD = new Float32Array(M), UDH = new Float32Array(M);
  const K1 = new Float32Array(M), K2 = new Float32Array(M);   // 2 - A1, 1 - A2 from the doubles: small, so float32 keeps the pitch
  const LAM = new Float32Array(M), KIN = new Float32Array(M), VOL = new Float32Array(M), W = new Float32Array(M), TOP0 = new Float32Array(M), TOS0 = new Float32Array(M);
  kept.forEach((md, i) => {
    let hv = heavy[i];
    if (i < low && P.airMass) { hv = 0; for (let k = 0; k < low; k++) { const v = lugs.V[i * low + k]; hv += v * v * heavy[k]; } }
    const w = i < low ? (cBatter / a) * Math.sqrt(lugs.lam[i] / hv) : md.w;
    const { s0, Kt } = coefs(w, lugs ? decays(w, i) : decay(w, md.m));
    A1[i] = (2 - Kt) / (1 + s0); A2[i] = (1 - s0) / (1 + s0); K1[i] = (2 * s0 + Kt) / (1 + s0); K2[i] = (2 * s0) / (1 + s0); UD[i] = 1 / (1 + s0) / hv; UDH[i] = (h * h) / (1 + s0) / hv;
    // the head's stretch raises the modes' pitch (LAM), but not those above fs/12 (4 kHz): nobody hears them glide, and a
    // hard stroke on a slack head would raise them past what the step can follow (they rang at half the rate)
    LAM[i] = w < (2 * Math.PI * fs) / 12 ? (i < low ? lugs.jj[i] / (a * a) / P.sigB : md.lam) : 0; KIN[i] = md.head === 0 ? md.kin : 0; VOL[i] = md.vol; W[i] = w;
  });
  if (lugs) { KIN.set(landing(kept, lugs, P, M, P.beatX, 0)); VOL.set(mixed(lugs, VOL)); }
  if (P.topMic) { if (lugs) travelMic(kept, a, P.topMic, TOP0, TOS0, P.direct ? P.fmaxCav : 0); else closeMic(kept, a, P.topMic, TOP0); }
  const under = P.L + 2 * P.floor[0];   // m: how much further the bottom head's sound goes to the mic, by the floor
  if (P.floor[1] > 0) travelMic(kept, a, [P.topMic[0], P.topMic[1] + under], TOP0, TOS0, 0, 1, P.floor[1]);
  if (port) {
    const i = M - 1, wP = 2 * Math.PI * 60, dec = P.portLoss > 0 ? P.portLoss : wP / (2 * P.portQ), { s0 } = coefs(0, dec);
    A1[i] = 2 / (1 + s0); A2[i] = (1 - s0) / (1 + s0); K1[i] = (2 * s0) / (1 + s0); K2[i] = (2 * s0) / (1 + s0); UD[i] = 1 / (1 + s0); UDH[i] = (h * h) / (1 + s0);
    VOL[i] = portA / Math.sqrt(portMass);
  }
  const NC = cav.length, CW = new Float32Array(NC), B1 = new Float32Array(NC), B2 = new Float32Array(NC), CUDH = new Float32Array(NC), OUT = new Float32Array(NC);
  const [mx, my, mz] = P.mic, mr = Math.hypot(mx, my), mth = Math.atan2(my, mx);
  const kHz = 2 * Math.PI * 1000;
  cav.forEach((cm, k) => {
    // the air modes take the plain central-difference stiffness h^2 w^2 (not the exact-frequency one): with it the
    // coupled quadratic form is h^2 |w q + C a|^2 + sum Kt a^2, never negative, so the explicit coupling is stable
    // (exact-frequency air modes made a zero-stiffness port or a slack head grow); the frequency error is < 0.2%
    const { s0 } = coefs(cm.w, P.airLoss[0] > 0 ? P.airLoss[0] + P.airLoss[1] * ((cm.w / kHz) * (cm.w / kHz)) : cm.w / (2 * P.cavQ) + 0.3), Kt = h * h * cm.w * cm.w;
    CW[k] = cm.w; B1[k] = (2 - Kt) / (1 + s0); B2[k] = (1 - s0) / (1 + s0); CUDH[k] = (h * h) / (1 + s0);
    const psi = (cm.s === 0 ? 1 : besselJAll((cm.s * mr) / a, cm.m + 1)[cm.m]) * turned(cm.sg, cm.m * (mth + P.lugTurn)) * cos((cm.p * Math.PI * mz) / P.L);
    OUT[k] = psi * Math.sqrt(cm.sk);
  });
  // tension modulation: V = beta G^2 per head, G = sum lam u^2, beta = E H / (8 (1 - nu) area)
  const area = Math.PI * a * a;
  const betaB = (P.E * P.HB) / (8 * (1 - P.nu) * area), betaR = (P.E * P.HR) / (8 * (1 - P.nu) * area);
  // room: monopole network on the total outward volume velocity, and a network per face (kernel comments)
  const Mm = (RHO * 0.6133) / (Math.PI * a), Rm = (4 * Math.PI * C_AIR * Mm * Mm) / RHO;
  const Rf = (RHO * C_AIR) / area, Mf = Mm, Cf = a / C_AIR / Rf;
  const mic = micTurn({ kept, lugs, P, M, TOP0, TOS0 }, P.topMic?.[2] ?? 0);
  return {
    P, fs, h, M, Mb, Mr, port, NC, A1, A2, K1, K2, UD, UDH, LAM, KIN, VOL, W, TOP0, TOS0, TOP: mic.slice(0, M), TOS: mic.slice(M), CW, B1, B2, CUDH, OUT, rowPtr, col, val,
    betaB, betaR, stretch: 1 + (2 * P.friction) / h, room: { Mm, Rm, Mf, Rf, Cf }, beaterMass: P.beaterMass, foot: P.foot, leg: P.leg, back: P.back,
    floorDelay: P.floor[1] > 0 ? Math.round((under / C_AIR) * fs) : 0, wires: wired ? wireModel(P, kept, cls, UDH, h) : null,
    front: { delay: Math.round((P.L / C_AIR) * fs), gain: RHO / (4 * Math.PI * P.frontDist) },
    ids: kept.map((md, i) => (i < low ? `lug:${i}` : `${md.head}:${md.m}:${md.j.toFixed(6)}${md.sg ? ':s' : ''}`)).concat(port ? ['port'] : []),
    kept, cav, lugs,
  };
}

/**
 * Batter shapes for drawing: the low modes on a grid's inside cells.
 * Returns { idx (model mode indices), basis (count x NI) }.
 */
export function kickDisplay(model, grid, fmax = 500) {
  const { kept } = model, a = model.P.a, T = J(), G = grid.G, R = grid.R;
  const idx = [];
  const { lugs } = model, low = lugs ? lugs.shapes.length : 0;
  kept.forEach((md, i) => { if (md.head === 0 && model.W[i] < 2 * Math.PI * fmax && (!lugs || i < low)) idx.push(i); });
  const NI = grid.ix.length, basis = new Float32Array(idx.length * NI);
  grid.ix.forEach((k, n) => {
    const x = (k % G) + 0.5 - G / 2, y = Math.floor(k / G) + 0.5 - G / 2;
    const r = Math.min(1, Math.hypot(x, y) / R), th = Math.atan2(y, x);
    if (lugs) {   // where they lie on the drum
      const f = new Float64Array(low);
      for (let i = 0; i < low; i++) { const md = kept[i]; f[i] = md.norm * T.at(md.m, md.j * r) * turned(md.sg, md.m * (th + model.P.lugTurn)); }
      idx.forEach((i, q) => { let s = 0; for (let e = 0; e < low; e++) s += lugs.V[i * low + e] * f[e]; basis[q * NI + n] = s; });
    } else idx.forEach((i, q) => { const md = kept[i]; basis[q * NI + n] = md.norm * T.at(md.m, md.j * r) * cos(md.m * th); });
  });
  return { idx: Int32Array.from(idx), basis };
}
