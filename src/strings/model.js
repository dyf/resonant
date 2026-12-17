/**
 * Strings as modes, for the bass and the guitar. Each string is pinned at the bridge and at the fret (or the nut)
 * that stops it: a stiff string of speaking length L, tension T, mass per length mu, bending stiffness EI:
 *   w_n = c k_n sqrt(1 + (EI/T) k_n^2),  k_n = n pi / L,  c = sqrt(T / mu)
 * with mode shapes sin(k_n x), x measured from the bridge (where the pickups and the plucking hand stay), in
 * two polarizations: vertical (towards the frets and the pickups' poles) and horizontal (along the body). The
 * modes are normalised to unit modal mass: displacement u(x) = sum a_n psi_n(x), psi_n = sqrt(2/(mu L)) sin k_n x.
 *
 * Losses per mode: sigma(f) = s0 + s1 f + sn f / f_open + s2 f^2 (air and the bridge, internal friction; all but s0 grow
 * as strings age; sn: by overtone, the same on every string, which is how a guitar's measure), the
 * vertical polarization a little more damped (the bridge gives that way). Tension modulation (Kirchhoff-Carrier):
 * V = EA/(8 L) (int u_x^2)^2 = beta G^2, G = sum LAM_n a_n^2, LAM_n = k_n^2 / mu, beta = EA / (8 L).
 *
 * What the engine needs for each string at each fret (stringTables): the update coefficients K1, K2, UD, UDH
 * (as the drum's), LAM, the pickups' weights PU, and where the next two frets towards the bridge are (BZ1, BZ2:
 * the vertical modes' shapes there) and how far below the string they sit (the gaps): a string swinging wide
 * enough meets them and buzzs. For each pluck, the plucking hand's weights PLK.
 *
 * The action: how high the string sits above the frets, given at the 12th fret of the open string (a12); the
 * saddle twice that above the fret plane, the string a straight line from the fret it is stopped at (or the nut)
 * to the saddle, plus a little relief (the neck's bow, deepest midway).
 *
 * An instrument (BASS_DEFAULTS, GUITAR_DEFAULTS): its scale, strings (open pitch f, tension T (N), open-string
 * inharmonicity B, the steel core's diameter, which is what stretches), losses, pickups, how far up its modes go.
 */

import { cos, exp, pow2, sin } from '../engine/math.js';

export const BASS_DEFAULTS = {
  name: 'bass', scale: 0.864, frets: 20, muRef: 0.02,   // 34" scale
  // E A D G; tensions of a medium roundwound set
  strings: [
    { name: 'E', f: 41.203, T: 185, B: 6e-5, core: 0.56e-3 },
    { name: 'A', f: 55.000, T: 195, B: 9e-5, core: 0.50e-3 },
    { name: 'D', f: 73.416, T: 190, B: 1.4e-4, core: 0.43e-3 },
    { name: 'G', f: 97.999, T: 175, B: 2.2e-4, core: 0.36e-3 },
  ],
  s0: 0.6,                // 1/s: the fundamental rings ~10 s
  s1: 2e-4, sn: 0, s2: 1.7e-6,   // 1/s per Hz and Hz^2: ~2.5 s at 1 kHz on new strings
  vertical: 1.3,          // the vertical polarization's losses relative to the horizontal's
  give: 0,                // (the guitar's strings ring each other through the bridge)
  split: 4e-4,            // the horizontal polarization's frequencies, a little higher (the bridge's stiffness)
  fmax: 5000,             // modes kept up to (Hz, open string)
  pickups: { neck: 0.20, bridge: 0.09, aperture: 0.02, horizontal: 0.15 },   // m from the bridge
  E_steel: 2e11,
};

export const GUITAR_DEFAULTS = {
  name: 'guitar', scale: 0.648, frets: 22, muRef: 0.002,   // 25.5" scale
  // E A D G B E, a light (10-46) set: three wound strings, three plain (all of the plain string stretches)
  strings: [
    { name: 'E', f: 82.407, T: 78, B: 1.0e-4, core: 0.43e-3 },
    { name: 'A', f: 110.00, T: 87, B: 6.8e-5, core: 0.40e-3 },
    { name: 'D', f: 146.83, T: 82, B: 4.7e-5, core: 0.36e-3 },
    { name: 'G', f: 196.00, T: 74, B: 1.1e-4, core: 0.43e-3 },
    { name: 'B', f: 246.94, T: 68, B: 3.9e-5, core: 0.33e-3 },
    { name: 'e', f: 329.63, T: 72, B: 1.3e-5, core: 0.254e-3 },
  ],
  // A note fades fast, then slowly: the up-and-down swing, which the pickups hear best, loses energy to the bridge, and
  // the swing along the body, which they hear a little, lingers. (Measured: two guitars, all six strings, over 3 s.)
  s0: 0.2,
  s1: 0, sn: 0.06, s2: 0,
  vertical: 2.5,
  give: 1e-6,             // the bridge moves 1 um a newton: the strings ring each other, 30 to 45 dB down (judged, not measured)
  split: 1.5e-4,          // (measured by how unevenly two guitars' notes fade)
  fmax: 7000,
  pickups: { neck: 0.165, bridge: 0.045, aperture: 0.014, horizontal: 0.15 },   // a two-humbucker guitar's poles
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
const sinc = (x) => (Math.abs(x) < 1e-8 ? 1 : sin(x) / x);

/** How far below the string at rest each of the next two frets towards the bridge sits (m; far: none there). */
export function fretGaps(P, fret, action = 1.6e-3, relief = 1.5e-4) {
  const L = fretLength(fret, P.scale), hs = 2 * action, far = 1;
  return [1, 2].map((j) => {
    if (fret + j > P.frets) return { x: 0, gap: far };
    const x = fretLength(fret + j, P.scale), bow = relief * sin((Math.PI * x) / P.scale);
    return { x, gap: hs * (1 - x / L) + bow };
  });
}

/**
 * One string's tables stopped at a fret (fs: the simulation rate; age scales s2; action, relief: m), written into
 * the arrays at offset o (2N modes: N vertical, then N horizontal). Modes above fs/4 or fmax x 2 are made inert
 * (K1 = 2, K2 = 1, UDH = 0: they hold zero). Returns beta (scaled by h^2) for the tension modulation and the two
 * frets' gaps.
 */
export function stringTables(P, si, N, fret, fs, out, o, { age = 1, pickup = 0.5, action = 1.6e-3, relief = 1.5e-4 } = {}) {
  const L = fretLength(fret, P.scale), s = stringConsts(P.strings[si], P.scale, P.E_steel), h = 1 / fs, norm = Math.sqrt(2 / (s.mu * L));
  const frets = fretGaps(P, fret, action, relief);
  const { neck, bridge, aperture, horizontal } = P.pickups;
  // how much the string moves the pickup's field: its steel, about its mass (a heavy wound string far more than a
  // thin plain one, which is why the poles are staggered), relative to the set's middle
  const mag = Math.sqrt(s.mu / P.muRef);
  for (let pol = 0; pol < 2; pol++) {
    for (let n = 1; n <= N; n++) {
      const i = o + pol * N + n - 1, k = (n * Math.PI) / L;
      let w = s.c * k * Math.sqrt(1 + (s.EI / s.T) * k * k);
      if (pol === 1) w *= 1 + P.split;
      const f = w / (2 * Math.PI);
      // modes above a quarter of the rate are inert: there the explicit bend term (a rise in w^2) could tip the
      // step past its limit; below it, bends to 6 semitones stay stable
      if (f > 0.25 * fs || f > 2 * P.fmax) {
        out.K1[i] = 2; out.K2[i] = 1; out.UD[i] = 0; out.UDH[i] = 0; out.LAM[i] = 0; out.PU[i] = 0; out.BZ1[i] = 0; out.BZ2[i] = 0; out.BR[i] = 0;
        continue;
      }
      // the frets meet the vertical swing only
      out.BZ1[i] = pol === 0 && frets[0].x ? norm * sin(k * frets[0].x) : 0;
      out.BZ2[i] = pol === 0 && frets[1].x ? norm * sin(k * frets[1].x) : 0;
      // how hard the mode pulls on the bridge (N a unit), up to where the body no longer follows (~BRIDGE_HZ); up and down only
      out.BR[i] = pol === 0 && P.give ? (norm * k * P.strings[si].T) / (1 + (f / BRIDGE_HZ) ** 2) : 0;
      const dec = (P.s0 + age * (P.s1 * f + P.sn * (f / s.f) + P.s2 * f * f)) * (pol === 0 ? P.vertical : 1);
      // the exact frequency and decay (as the drum's modes), K1 = 2 - A1 and K2 = 1 - A2 from the doubles
      const R = exp(-dec * h), wd = Math.sqrt(Math.max(w * w - dec * dec, 0));
      const s0 = (1 - R * R) / (1 + R * R), Kt = 2 - 2 * R * cos(wd * h) * (1 + s0);
      out.K1[i] = (2 * s0 + Kt) / (1 + s0); out.K2[i] = (2 * s0) / (1 + s0);
      out.UD[i] = 1 / (1 + s0); out.UDH[i] = (h * h) / (1 + s0);
      out.LAM[i] = (k * k) / s.mu;
      const win = sinc((k * aperture) / 2), at = (x) => (x < L ? sin(k * x) : 0);
      out.PU[i] = norm * win * mag * ((1 - pickup) * at(neck) + pickup * at(bridge)) * (pol === 0 ? 1 : horizontal);
    }
  }
  return { beta: (s.EA / (8 * L)) * h * h, g1: frets[0].gap, g2: frets[1].gap };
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
  const t = { K1: arr(), K2: arr(), UD: arr(), UDH: arr(), LAM: arr(), PU: arr(), BZ1: arr(), BZ2: arr(), BR: arr() };
  const starts = []; let o = 0;
  const got = Ns.map((N, si) => { starts.push(o); const b = stringTables(P, si, N, frets[si], fs, t, o, opts); o += 2 * N; return b; });
  return { P, fs, h: 1 / fs, M, Ns, starts, frets: [...frets], betas: got.map((g) => g.beta), gaps: got.map((g) => [g.g1, g.g2]), ...t, opts };
}
export const bassModel = (p = {}, fs = 48000, frets, opts) => stringModel({ ...BASS_DEFAULTS, ...p }, fs, frets, opts);
export const guitarModel = (p = {}, fs = 48000, frets, opts) => stringModel({ ...GUITAR_DEFAULTS, ...p }, fs, frets, opts);
