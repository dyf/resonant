/**
 * Strings as modes, for the bass and the guitar. Each string is pinned at the bridge and at the fret (or the nut)
 * that stops it: a stiff string of speaking length L, tension T, mass per length mu, bending stiffness EI:
 *   w_n = c k_n sqrt(1 + (EI/T) k_n^2),  k_n = n pi / L,  c = sqrt(T / mu)
 * with mode shapes sin(k_n x), x measured from the bridge (where the pickups and the plucking hand stay), in
 * two polarizations: vertical (towards the frets and the pickups' poles) and horizontal (along the body). The
 * modes are normalised to unit modal mass: displacement u(x) = sum a_n psi_n(x), psi_n = sqrt(2/(mu L)) sin k_n x.
 *
 * Losses per mode: sigma(f) = s0 + s1 f + sn f / f_open + s2 f^2 (air, internal friction, the windings; all but s0 grow as
 * strings age; sn: by overtone, the same on every string), more up and down (vertical), where the neck also takes energy at
 * its own two resonances (necks): sigma += (T / L) Re Y(f), Y the neck's mobility at the string's end. Tension modulation
 * (Kirchhoff-Carrier): V = EA/(8 L) (int u_x^2)^2 = beta G^2, G = sum LAM_n a_n^2, LAM_n = k_n^2 / mu, beta = EA / (8 L).
 *
 * What the engine needs for each string at each fret (stringTables): the update coefficients K1, K2, UD, UDH (as the
 * drum's), LAM, and each pickup's weights PA, PB (the string's displacement over its pole). For each pluck, the plucking
 * hand's weights PLK.
 *
 * The frets (fretTables): a string stopped at a fret has the others at x_j = L 2^(-j/12) from the bridge, j = 1 the next
 * one up, so mode n's shape there is sin(n pi 2^(-j/12)): one table for every string at every fret. The action is how high
 * the string sits above the frets, given at the 12th fret of the open string (a12); the saddle twice that above the fret
 * plane, the string a straight line from the fret it is stopped at (or the nut) to the saddle, plus a little relief (the
 * neck's bow, deepest midway): gap_j = 2 a12 (1 - 2^(-j/12)) + relief sin(pi x_j / scale).
 *
 * An instrument (BASS_DEFAULTS, GUITAR_DEFAULTS): its scale, strings (open pitch f, tension T (N), open-string
 * inharmonicity B, the steel core's diameter, which is what stretches, the height of the string over the pickups' poles),
 * losses, neck, pickups, how far up its modes go. Fitted to recordings of a bass and a guitar straight from the pickups
 * (docs/instruments.md).
 */

import { cos, exp, pow2, sin } from '../engine/math.js';

export const BASS_DEFAULTS = {
  name: 'bass', scale: 0.864, frets: 20, muRef: 0.02,   // 34" scale
  strings: [
    { name: 'E', f: 41.203, T: 111, B: 0.000122, core: 0.578e-3, pole: 3.07e-3 },
    { name: 'A', f: 55.000, T: 209, B: 0.000213, core: 0.657e-3, pole: 1.82e-3 },
    { name: 'D', f: 73.416, T: 260, B: 0.000189, core: 0.544e-3, pole: 2.61e-3 },
    { name: 'G', f: 97.999, T: 180, B: 8.04e-05, core: 0.486e-3, pole: 3.76e-3 },
  ],
  s0: 0.248, s1: 0.000106, sn: 0.096, s2: 2.13e-06,   // 1/s; per Hz; per overtone; per Hz^2
  vertical: 1.04,         // the vertical polarization's losses relative to the horizontal's
  necks: [{ f: 148, Q: 32.6, kg: 23.1 }, { f: 71.8, Q: 23.5, kg: 17.6 }],
  give: 0,                // (the guitar's strings ring each other through the bridge)
  split: 0.00095,         // the horizontal polarization's frequencies, a little higher (the bridge's stiffness)
  fmax: 9000,             // modes kept up to (Hz, open string)
  reach: 20,              // how many frets past the one it is stopped at a string can meet
  relief: 0.000363,        // the neck's bow (m)
  touch: 43.2,            // how fast the finger damps the string while it holds it (1/s)
  pickups: { neck: 0.192, bridge: 0.036, aperture: 0.00683, offCentre: 0.005 },   // m from the bridge; m beside the poles
  E_steel: 2e11,
};

export const GUITAR_DEFAULTS = {
  name: 'guitar', scale: 0.648, frets: 22, muRef: 0.002,   // 25.5" scale
  // E A D G B E: three wound strings, three plain
  strings: [
    { name: 'E', f: 82.407, T: 110, B: 0.000138, core: 0.409e-3, pole: 1.5e-3 },
    { name: 'A', f: 110.00, T: 118, B: 7.95e-05, core: 0.406e-3, pole: 1.97e-3 },
    { name: 'D', f: 146.83, T: 125, B: 7.25e-05, core: 0.612e-3, pole: 1.72e-3 },
    { name: 'G', f: 196.00, T: 49, B: 0.000122, core: 0.274e-3, pole: 1.53e-3 },
    { name: 'B', f: 246.94, T: 78.1, B: 4.17e-05, core: 0.198e-3, pole: 2.73e-3 },
    { name: 'e', f: 329.63, T: 112, B: 2.18e-05, core: 0.432e-3, pole: 1.56e-3 },
  ],
  // A note fades fast, then slowly: the up-and-down swing, which the pickups hear best, loses energy fastest, and
  // the swing along the body, which they hear a little, lingers.
  s0: 0.168, s1: 9.64e-05, sn: 0.159, s2: 2.34e-09,
  vertical: 2.75,
  necks: [{ f: 334, Q: 16.5, kg: 0.75 }, { f: 46.1, Q: 36.7, kg: 43.7 }],
  give: 1e-6,             // the bridge moves 1 um a newton: the strings ring each other, 30 to 45 dB down (judged, not measured)
  split: 5e-05,
  fmax: 12000,
  reach: 6,
  relief: 0.000151,
  touch: 27.1,
  pickups: { neck: 0.165, bridge: 0.034, aperture: 0.013, offCentre: 0.000183 },
  E_steel: 2e11,
};

/** The fret's speaking length: equal temperament from the bridge. */
export const fretLength = (fret, scale) => scale * pow2(-fret / 12);

/** The string's constants from its open tuning. */
export function stringConsts(s, scale, E = 2e11) {
  const mu = s.T / (2 * scale * s.f) ** 2;
  const EI = (s.B * s.T * scale * scale) / (Math.PI * Math.PI);
  const EA = E * Math.PI * (s.core / 2) ** 2;
  return { ...s, mu, EI, EA, c: Math.sqrt(s.T / mu) };
}

/** Modes per polarization for each string: those under fmax when open. */
export function modeCounts(P) {
  return P.strings.map((s) => {
    const k = stringConsts(s, P.scale);
    let n = 0;
    while (true) {
      const kn = ((n + 1) * Math.PI) / P.scale, w = k.c * kn * Math.sqrt(1 + (k.EI / k.T) * kn * kn);
      if (w / (2 * Math.PI) > P.fmax) break;
      n++;
    }
    return n;
  });
}

const BRIDGE_HZ = 1500;
const POLE_RADIUS = 3e-3;   // a pole piece's reach: how far off its field has spread (m)
const sinc = (x) => (Math.abs(x) < 1e-8 ? 1 : sin(x) / x);

/**
 * What every string shares at the frets (reach of them past the one it is stopped at; the rows' length: the most modes a
 * string has). SZ: each mode's shape at each; FH: the action's part of the gap there; QF: how far the string can be there
 * for its stretch (sum SZ^2 / n^2); and by the fret a string is stopped at (0: open): FR, the neck's bow there; BF, 2 L / pi^2
 * (with QF, the most a string can move at a fret, squared, for its G); NW, how much larger its modes' norm is than open.
 */
export function fretTables(P, row) {
  const SZ = new Float32Array(P.reach * row), FH = new Float32Array(P.frets), QF = new Float32Array(P.frets);
  const FR = new Float32Array(P.frets + 1), BF = new Float32Array(P.frets + 1), NW = new Float32Array(P.frets + 1);
  for (let j = 0; j < P.frets; j++) {
    const at = pow2(-(j + 1) / 12);
    FH[j] = 2 * (1 - at);
    if (j >= P.reach) continue;
    let q = 0;
    for (let n = 1; n <= row; n++) { const s = sin(n * Math.PI * at); SZ[j * row + n - 1] = s; q += (s * s) / (n * n); }
    QF[j] = q;
  }
  for (let f = 0; f <= P.frets; f++) {
    const at = pow2(-f / 12);
    FR[f] = sin(Math.PI * at); BF[f] = (2 * P.scale * at) / (Math.PI * Math.PI); NW[f] = pow2(f / 24);
  }
  return { SZ, FH, QF, FR, BF, NW };
}

/** The neck's mobility at a string's end, its real part (m/s a newton): what takes energy from a string at f. */
export function neckMobility(P, w) {
  let y = 0;
  for (const r of P.necks) {
    const w0 = 2 * Math.PI * r.f, a = w0 * w0 - w * w, b = (w * w0) / r.Q;
    y += (w * b) / (r.kg * (a * a + b * b));
  }
  return y;
}

/** What a pickup makes of a string's motion over its poles: a gain that keeps a small swing's level that of its velocity. */
export function pickupGain(P, si) {
  const s = stringConsts(P.strings[si], P.scale), d = 3e-3, r2 = d * d + POLE_RADIUS * POLE_RADIUS;
  return (Math.sqrt(s.mu / P.muRef) * r2 * r2 * Math.sqrt(r2)) / d;
}
export const POLE2 = POLE_RADIUS * POLE_RADIUS;

/**
 * One string's tables stopped at a fret (fs: the simulation rate; age scales the losses that grow with it), written into
 * the arrays at offset o (2N modes: N vertical, then N horizontal). Modes above fs/4 or fmax x 2 are made inert
 * (K1 = 2, K2 = 1, UDH = 0: they hold zero). Returns beta (scaled by h^2) for the tension modulation.
 */
export function stringTables(P, si, N, fret, fs, out, o, { age = 1 } = {}) {
  const L = fretLength(fret, P.scale), s = stringConsts(P.strings[si], P.scale, P.E_steel), h = 1 / fs, norm = Math.sqrt(2 / (s.mu * L));
  const { neck, bridge, aperture } = P.pickups;
  for (let pol = 0; pol < 2; pol++) {
    for (let n = 1; n <= N; n++) {
      const i = o + pol * N + n - 1, k = (n * Math.PI) / L;
      let w = s.c * k * Math.sqrt(1 + (s.EI / s.T) * k * k);
      if (pol === 1) w *= 1 + P.split;
      const f = w / (2 * Math.PI);
      // modes above a quarter of the rate are inert: there the explicit bend term (a rise in w^2) could tip the
      // step past its limit; below it, bends to 6 semitones stay stable
      if (f > 0.25 * fs || f > 2 * P.fmax) {
        out.K1[i] = 2; out.K2[i] = 1; out.UD[i] = 0; out.UDH[i] = 0; out.LAM[i] = 0; out.PA[i] = 0; out.PB[i] = 0; out.BR[i] = 0;
        continue;
      }
      // how hard the mode pulls on the bridge (N a unit), up to where the body no longer follows (~BRIDGE_HZ); up and down only
      out.BR[i] = pol === 0 && P.give ? (norm * k * P.strings[si].T) / (1 + (f / BRIDGE_HZ) ** 2) : 0;
      const dec = (P.s0 + age * (P.s1 * f + P.sn * (f / s.f) + P.s2 * f * f)) * (pol === 0 ? P.vertical : 1)
        + (pol === 0 ? (s.T / L) * neckMobility(P, w) : 0);
      // the exact frequency and decay (as the drum's modes), K1 = 2 - A1 and K2 = 1 - A2 from the doubles
      const R = exp(-dec * h), wd = Math.sqrt(Math.max(w * w - dec * dec, 0));
      const s0 = (1 - R * R) / (1 + R * R), Kt = 2 - 2 * R * cos(wd * h) * (1 + s0);
      out.K1[i] = (2 * s0 + Kt) / (1 + s0); out.K2[i] = (2 * s0) / (1 + s0);
      out.UD[i] = 1 / (1 + s0); out.UDH[i] = (h * h) / (1 + s0);
      out.LAM[i] = (k * k) / s.mu;
      const win = sinc((k * aperture) / 2), at = (x) => (x < L ? sin(k * x) : 0);
      out.PA[i] = norm * win * at(neck); out.PB[i] = norm * win * at(bridge);
    }
  }
  return (s.EA / (8 * L)) * h * h;
}

/**
 * The plucking hand's weights on one string: a force spread over width (m) at x (m from the bridge), at an angle
 * (radians from the vertical) between the polarizations. Written at offset o of out (2N modes).
 */
export function pluckWeights(P, si, N, L, x, width, angle, out, o) {
  const s = stringConsts(P.strings[si], P.scale), norm = Math.sqrt(2 / (s.mu * L)), xx = Math.min(x, 0.9 * L);
  for (let pol = 0; pol < 2; pol++) {
    const g = pol === 0 ? cos(angle) : sin(angle);
    for (let n = 1; n <= N; n++) {
      const k = (n * Math.PI) / L;
      out[o + pol * N + n - 1] = g * norm * sin(k * xx) * sinc((k * width) / 2);
    }
  }
}

/** The string's stiffness at a point (N/m): how hard a finger pulls for a given displacement there. */
export function pointStiffness(P, si, L, x) {
  const xx = Math.min(x, 0.9 * L);
  return (P.strings[si].T * L) / (xx * (L - xx));
}

/** A fresh model of an instrument (P): every string at its fret (open), tables for all; counts for the assembly. */
export function stringModel(P, fs = 48000, frets = P.strings.map(() => 0), opts = {}) {
  const Ns = modeCounts(P), M = 2 * Ns.reduce((a, b) => a + b, 0);
  const arr = () => new Float32Array(M);
  const t = { K1: arr(), K2: arr(), UD: arr(), UDH: arr(), LAM: arr(), PA: arr(), PB: arr(), BR: arr() };
  const starts = []; let o = 0;
  const betas = Ns.map((N, si) => { starts.push(o); const b = stringTables(P, si, N, frets[si], fs, t, o, opts); o += 2 * N; return b; });
  return { P, fs, h: 1 / fs, M, Ns, starts, frets: [...frets], betas, ...t, opts };
}
export const bassModel = (p = {}, fs = 48000, frets, opts) => stringModel({ ...BASS_DEFAULTS, ...p }, fs, frets, opts);
export const guitarModel = (p = {}, fs = 48000, frets, opts) => stringModel({ ...GUITAR_DEFAULTS, ...p }, fs, frets, opts);
