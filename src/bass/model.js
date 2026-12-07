/**
 * The electric bass's strings as modes. Each string is pinned at the bridge and at the fret (or the nut) that
 * stops it: a stiff string of speaking length L, tension T, mass per length mu, bending stiffness EI:
 *   w_n = c k_n sqrt(1 + (EI/T) k_n^2),  k_n = n pi / L,  c = sqrt(T / mu)
 * with mode shapes sin(k_n x), x measured from the bridge (where the pickups and the plucking hand stay), in
 * two polarizations: vertical (towards the frets and the pickups' poles) and horizontal (along the body). The
 * modes are normalised to unit modal mass: displacement u(x) = sum a_n psi_n(x), psi_n = sqrt(2/(mu L)) sin k_n x.
 *
 * Losses per mode: sigma(f) = s0 + s2 f^2 (internal friction, air and the bridge; s2 grows as strings age), the
 * vertical polarization a little more damped (the bridge gives that way). Tension modulation (Kirchhoff-Carrier):
 * V = EA/(8 L) (int u_x^2)^2 = beta G^2, G = sum LAM_n a_n^2, LAM_n = k_n^2 / mu, beta = EA / (8 L).
 *
 * What the engine needs for each string at each fret (stringTables): the update coefficients K1, K2, UD, UDH
 * (as the drum's), LAM, the pickups' weights PU; for each pluck, the plucking hand's weights PLK.
 */

export const SCALE = 0.864;                     // 34" scale, m
export const FRETS = 24;
export const BASS_DEFAULTS = {
  // E A D G, standard tuning; tensions of a medium roundwound set (N); B: open-string inharmonicity;
  // core: steel core diameter (m), the part that stretches
  strings: [
    { name: 'E', f: 41.203, T: 185, B: 6e-5, core: 0.56e-3 },
    { name: 'A', f: 55.000, T: 195, B: 9e-5, core: 0.50e-3 },
    { name: 'D', f: 73.416, T: 190, B: 1.4e-4, core: 0.43e-3 },
    { name: 'G', f: 97.999, T: 175, B: 2.2e-4, core: 0.36e-3 },
  ],
  s0: 0.6,                // 1/s: the fundamental rings ~10 s
  s2: 4e-6,               // 1/s per Hz^2: ~1.5 s at 1 kHz on new strings
  vertical: 1.3,          // the vertical polarization's losses relative to the horizontal's
  split: 4e-4,            // the horizontal polarization's frequencies, a little higher (the bridge's stiffness)
  fmax: 5000,             // modes kept up to (Hz, open string)
  pickups: { neck: 0.20, bridge: 0.09, aperture: 0.02, horizontal: 0.15 },   // m from the bridge
  E_steel: 2e11,
};

/** The fret's speaking length: equal temperament from the bridge. */
export const fretLength = (fret, scale = SCALE) => scale * 2 ** (-fret / 12);

/** The string's constants from its open tuning. */
export function stringConsts(s, scale = SCALE, E = BASS_DEFAULTS.E_steel) {
  const mu = s.T / (2 * scale * s.f) ** 2;
  const EI = (s.B * s.T * scale * scale) / (Math.PI * Math.PI);
  const EA = E * Math.PI * (s.core / 2) ** 2;
  return { ...s, mu, EI, EA, c: Math.sqrt(s.T / mu) };
}

/** Modes per polarization for each string: those under fmax when open. */
export function modeCounts(P = BASS_DEFAULTS) {
  return P.strings.map((s) => {
    const k = stringConsts(s);
    let n = 0;
    while (true) {
      const kn = ((n + 1) * Math.PI) / SCALE, w = k.c * kn * Math.sqrt(1 + (k.EI / k.T) * kn * kn);
      if (w / (2 * Math.PI) > P.fmax) break;
      n++;
    }
    return n;
  });
}

const sinc = (x) => (Math.abs(x) < 1e-8 ? 1 : Math.sin(x) / x);

/**
 * One string's tables at speaking length L (fs: the simulation rate; age scales s2), written into the arrays at
 * offset o (2N modes: N vertical, then N horizontal). Modes above 0.45 fs or fmax x 2 are made inert (K1 = 2,
 * K2 = 1, UDH = 0: they hold zero). Returns beta (scaled by h^2) for the tension modulation.
 */
export function stringTables(P, si, N, L, fs, out, o, { age = 1, pickup = 0.5 } = {}) {
  const s = stringConsts(P.strings[si]), h = 1 / fs, norm = Math.sqrt(2 / (s.mu * L));
  const { neck, bridge, aperture, horizontal } = P.pickups;
  for (let pol = 0; pol < 2; pol++) {
    for (let n = 1; n <= N; n++) {
      const i = o + pol * N + n - 1, k = (n * Math.PI) / L;
      let w = s.c * k * Math.sqrt(1 + (s.EI / s.T) * k * k);
      if (pol === 1) w *= 1 + P.split;
      const f = w / (2 * Math.PI);
      if (f > 0.45 * fs || f > 2 * P.fmax) {
        out.K1[i] = 2; out.K2[i] = 1; out.UD[i] = 0; out.UDH[i] = 0; out.LAM[i] = 0; out.PU[i] = 0;
        continue;
      }
      const dec = (P.s0 + P.s2 * age * f * f) * (pol === 0 ? P.vertical : 1);
      // the exact frequency and decay (as the drum's modes), K1 = 2 - A1 and K2 = 1 - A2 from the doubles
      const R = Math.exp(-dec * h), wd = Math.sqrt(Math.max(w * w - dec * dec, 0));
      const s0 = (1 - R * R) / (1 + R * R), Kt = 2 - 2 * R * Math.cos(wd * h) * (1 + s0);
      out.K1[i] = (2 * s0 + Kt) / (1 + s0); out.K2[i] = (2 * s0) / (1 + s0);
      out.UD[i] = 1 / (1 + s0); out.UDH[i] = (h * h) / (1 + s0);
      out.LAM[i] = (k * k) / s.mu;
      const win = sinc((k * aperture) / 2), at = (x) => (x < L ? Math.sin(k * x) : 0);
      out.PU[i] = norm * win * ((1 - pickup) * at(neck) + pickup * at(bridge)) * (pol === 0 ? 1 : horizontal);
    }
  }
  return (s.EA / (8 * L)) * h * h;
}

/**
 * The plucking hand's weights on one string: a force spread over width (m) at x (m from the bridge), at an angle
 * (radians from the vertical) between the polarizations. Written at offset o of out (2N modes).
 */
export function pluckWeights(P, si, N, L, x, width, angle, out, o) {
  const s = stringConsts(P.strings[si]), norm = Math.sqrt(2 / (s.mu * L)), xx = Math.min(x, 0.9 * L);
  for (let pol = 0; pol < 2; pol++) {
    const g = pol === 0 ? Math.cos(angle) : Math.sin(angle);
    for (let n = 1; n <= N; n++) {
      const k = (n * Math.PI) / L;
      out[o + pol * N + n - 1] = g * norm * Math.sin(k * xx) * sinc((k * width) / 2);
    }
  }
}

/** The string's stiffness at a point (N/m): how hard a finger pulls for a given displacement there. */
export function pointStiffness(P, si, L, x) {
  const xx = Math.min(x, 0.9 * L);
  return (P.strings[si].T * L) / (xx * (L - xx));
}

/** A fresh model: every string open, tables for all; counts for the assembly. */
export function bassModel(p = {}, fs = 48000, frets = [0, 0, 0, 0], opts = {}) {
  const P = { ...BASS_DEFAULTS, ...p };
  const Ns = modeCounts(P), M = 2 * Ns.reduce((a, b) => a + b, 0);
  const arr = () => new Float32Array(M);
  const t = { K1: arr(), K2: arr(), UD: arr(), UDH: arr(), LAM: arr(), PU: arr() };
  const starts = []; let o = 0;
  const betas = Ns.map((N, si) => { starts.push(o); const b = stringTables(P, si, N, fretLength(frets[si]), fs, t, o, opts); o += 2 * N; return b; });
  return { P, fs, h: 1 / fs, M, Ns, starts, frets: [...frets], betas, ...t, opts };
}
