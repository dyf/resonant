/**
 * Cymbal: a stiff plate (biharmonic operator) with a thicker bell, a mounting
 * hole, and a bounded, energy-conserving nonlinearity that throws energy from
 * low to high modes (the crash "wash"). Several steps per audio sample.
 */
export const cymbal = {
  id: 'cymbal',
  name: 'Cymbal',
  look: 1,
  output: { pickup: 'acceleration', gain: 40 },
  grid: { gpu: { G: 64, R: 25.6 }, cpu: { G: 28, R: 12 } },
  stepsPerSample: { gpu: 5, cpu: 5 },
  params: ['mu2', 's0', 's1', 'nla'],
  fields: ['dk'],                  // bending stiffness: 1 in the bell, thinner towards the edge
  carries: ['lp'],
  helpers: [
    // Bounded cubic flux: behaves like nla*a^3 for small slopes, saturates at 0.15*a (keeps the scheme stable).
    { name: 'nf', args: ['a'], body: 'let q = $nla*a*a; return a*q*0.15/(0.15 + q);' },
  ],
  mask: (x, y) => { const r = Math.hypot(x, y); return r < 1 && r > 0.1; },
  fieldValue: { dk: (x, y) => { const r = Math.hypot(x, y); return r < 0.3 ? 1 : 0.42 - (0.15 * (r - 0.3)) / 0.7; } },
  hit: { width: (hard) => 0.018 + 0.036 * (1 - hard), seconds: (hard) => 0.00006 + 0.0009 * (1 - hard), amp: 0.5 },
  finger: { damp: 0.012 },

  setParams(ui, fs, K, R) {
    const mu = (0.5 + 0.45 * ui.tension) / K;        // per-step stiffness; tones depend on K*mu only
    const T60 = 0.6 + 9 * (1 - ui.damp) ** 1.5;
    return { mu2: mu * mu, s0: 6.9 / (T60 * fs * K), s1: 3e-6 + 1e-5 * ui.damp, nla: 40 * ui.wash };
  },
  /**
   * Linear part for the modal engine (src/modal). One explicit step is
   *   (1 + s0) u' = 2u - (1 - s0) u_ - k B u + s1 L (u - u_)
   * with B and L read off this instrument's own update by probing.
   */
  modal: {
    operators: { B: { params: { mu2: 1 }, sign: -1 }, L: { params: { s1: 1 }, sign: 1 } },
    coef: (P) => ({ k: P.mu2, s0: P.s0, s1: P.s1 }),
    kMin: (K) => (0.5 / K) ** 2,               // softest plate (thickness 0): bounds which modes can be audible
    nonlinear: (P) => P.nla,                     // wash: slope-squared gain of the crash term
    carries: { lp: { op: 'L', of: 'prev' } },    // C_lp is the previous step's Laplacian
  },
  pitch: () => null,
  noPitch: ['No pitch', 'hundreds of crowded partials · try the bell'],

  update: `
    let c = U(0,0); let l = U(-1,0); let r = U(1,0); let d = U(0,-1); let t = U(0,1);
    let L2 = U(-2,0); let R2 = U(2,0); let D2 = U(0,-2); let T2 = U(0,2);
    let LU = U(-1,1); let LD = U(-1,-1); let RU = U(1,1); let RD = U(1,-1);
    let lap = l + r + d + t - 4.0*c;
    // biharmonic with variable stiffness: div-grad of (dk * Laplacian)
    let bi = F_dk(-1,0)*(L2 + c + LU + LD - 4.0*l) + F_dk(1,0)*(R2 + c + RU + RD - 4.0*r)
           + F_dk(0,-1)*(D2 + c + LD + RD - 4.0*d) + F_dk(0,1)*(T2 + c + LU + RU - 4.0*t)
           - 4.0*F_dk(0,0)*lap;
    var nl = 0.0;
    if ($nla > 0.0) { nl = nf(r - c) - nf(c - l) + nf(t - c) - nf(c - d); }
    // Extra loss where the plate bends sharply (real cymbals shed energy faster at large amplitude).
    // Without it, hard rolls at maximum thickness and wash can lock into a sustained grid-scale oscillation.
    let sd = $s0 + fingerDamp + 0.002*min(1.0, $nla*((r - l)*(r - l) + (t - d)*(t - d))/0.6);
    un = (2.0*c - (1.0 - sd)*PREV - $mu2*bi + nl + $s1*(lap - C_lp)) / (1.0 + sd) - hitF - fingerForce;
    C_lp = lap;
  `,
};
