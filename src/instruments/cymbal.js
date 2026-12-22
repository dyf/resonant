import { lit } from '../lang/geometry.js';
import { controlOf } from '../lang/control.js';
import { THICKNESS, WASH, DAMPING, MALLET, slider, about } from './controls.js';
import { tuneSource } from './tune.js';

// size: a plate's tones go as thickness / diameter^2; the grid stays the same, the stiffness per step scales
const SIZE_REF = 18;   // inches: the size the cymbal was tuned at
// the plate's radius in cells on the grid it was tuned on (the offline renders' 64). Every grid plays that plate: a
// coarser one has bigger cells, so its stiffness per step goes as (R / R_TUNED)^2 and it keeps the plate's tones (as
// many per octave), losing only those above its finest wave (a 28² grid's are above 11 kHz, a 40²'s above 22 kHz).
// With the stiffness per step fixed instead, a coarse grid was a small, stiff plate: a few dozen bare tones, a whistle.
export const R_TUNED = (64 * 12) / 28;
export const R_LEAST = (16 * 12) / 28;   // the coarsest grid anything plays (16²): the softest plate, for the modal engine's bound
const TUNE = tuneSource('cymbal', 12 / 28);
/**
 * Cymbal: a stiff plate (biharmonic operator) with a thicker bell and a
 * mounting hole. Its crash comes from the von Karman plate coupling: bending
 * stretches the plate, and the in-plane stress that builds up couples the
 * bending modes and throws energy from low to high (the "wash"). The engine
 * provides that coupling (src/engine/coupling.js), energy-stable by
 * construction; this file holds the linear plate. Several steps per audio sample.
 */
export const cymbal = {
  id: 'cymbal',
  name: 'Cymbal',
  controls: [
    slider('size', 'Size', ['14″', '22″'], 18, { min: 14, max: 22, step: 1, about: 'The diameter in inches: bigger is lower, and its tones spread further down. The kit\'s crash is 17″, its ride 21″.' }),
    THICKNESS, WASH,
    about(DAMPING, 'A hand on the metal: its lowest tones ring (60 dB down) for about 27 s at 0, 8 s at 0.25, 0.6 s at 1.'),
    about(MALLET, 'What strikes it: felt touches it for about 1 ms, a soft swell; a wood stick 0.06 ms, a bright ping.')],
  look: 1,
  prefer: 'gpu', cpuCost: 0.35,   // where Auto runs it: a big grid for the plate (a CPU thread: ~0.3 of it at 36×36, ~0.5 at 52×52)
  // a mic a hand off hears the long waves more (near), but not the lowest: below some 200 Hz the air runs round the rim
  // from one face to the other and they hardly sound. Without cancel the lows were up to 16 dB over real cymbals' (dsp.c)
  output: { pickup: 'acceleration', gain: 70, near: 1500, cancel: 200 },
  // the same plate for its grid on either backend (R / G alike), as the other instruments: with the GPU's R 25.6 a
  // grid size given to both put the mic and the strokes elsewhere on the plate, the ride 20% louder on the GPU
  grid: { gpu: { G: 64, R: (64 * 12) / 28 }, cpu: { G: 36, R: (36 * 12) / 28 } },
  stepsPerSample: { gpu: 4, cpu: 4 },   // the tests' fixed step count (48 kHz, stiffest setting); the page uses steps()
  params: ['mu2', 's0', 's1', 's2', 'vk'],
  ramps: ['mu2'],                   // glides through a batch when the control moves (engine/params.js)
  fields: ['dk'],                  // bending stiffness: 1 in the bell, thinner towards the edge
  carries: ['lp', 'bp'],
  helpers: [],
  // von Karman coupling through the lowest in-plane stress modes, strength $vk (see src/engine/coupling.js)
  // the stretching crash; VK_KIND=vk at build time swaps in the von Karman stress modes (airyModes of them; docs/instruments.md, "The cymbal's crash")
  coupling: { kind: globalThis.process?.env?.VK_KIND ?? 'stretch', airyModes: 8, strength: 'vk' },
  geometry: {   // in the instrument language (src/lang/geometry.js)
    mask: 'let r = hypot(x, y); return r < 1.0 && r > 0.1;',
    fields: { dk: 'let r = hypot(x, y); var v = 1.0; if (r >= 0.3) { v = 0.42 - (0.15*(r - 0.3))/0.7; } return v;' },
  },
  hit: { width: [0.018, 0.036], seconds: [0.00006, 0.0009], amp: 0.5 },   // width (radii) and duration (s): a + b (1 - hard)
  finger: { damp: 0.012 },

  /**
   * Fewest steps per sample that keep the explicit scheme stable: per-step
   * stiffness k = mu^2 with k * lambda_max <= 3.6 (lambda_max <= 64 on any grid),
   * i.e. mu <= 0.2375. Softer plates and higher simulation rates need fewer.
   */
  // the controls as physics, in the instrument language (src/lang/control.js): both runtimes run it
  control: {
    inputs: { tension: null, damp: null, wash: null, size: SIZE_REF },
    // stiffness scales as (SIZE_REF / size)^2, and per cell as (R / R_TUNED)^2: the same plate on any grid
    // tn: this grid's factor on the stiffness, so its lowest tones are the 64² grid's (src/instruments/tune.js)
    steps: `${TUNE} return max(2.0, ceil((((0.5 + 0.45 * tension) * pow(${lit(SIZE_REF)} / size, 2.0) * pow(R / ${lit(R_TUNED)}, 2.0) * tn * 48000.0) / fs) / 0.2375 - 1e-9));`,
    params: `
      ${TUNE}
      let r = (K * fs) / 48000.0;                       // steps per 48 kHz sample: keeps tones and decay rate-independent
      let mu = ((0.5 + 0.45 * tension) * pow(${lit(SIZE_REF)} / size, 2.0) * pow(R / ${lit(R_TUNED)}, 2.0) * tn) / r;   // per-step stiffness
      let T60 = 0.6 + 26.0 * pow(1.0 - damp, 4.5);         // ~27 s untouched; a thin crash 5 s, a ride 15 s
      // s1, the loss that grows with frequency (the metal's own, and a hand's damping); s2, the one that grows with its
      // square: the air. A plate radiates well only above its coincidence frequency, which falls as it thickens: a
      // ride's is round 8 kHz, so its highs drop fast in the first tenth of a second and the octave below rings on
      // (4 s at 4 kHz, 2 at 8), where a crash's is above the audible highs. Both tuned at 4 steps per 48 kHz sample;
      // coupling strength per step^2: 300 per (48 kHz sample)^2 at full wash
      // the losses and the stretching act per cell as well: s1's on the Laplacian goes as (R / R_TUNED)^2, s2's on the
      // biharmonic as its 4th power, and so does the stretching's force (a cube of slopes, then a divergence), so a
      // tone loses as much and a stroke spreads its energy as far on every grid
      let h2 = pow(R / ${lit(R_TUNED)}, 2.0);
      $mu2 = mu * mu; $s0 = 6.9 / (T60 * fs * K); $s1 = (((3.7e-6 + 6e-6 * damp) * 4.0) / r) * h2;
      $s2 = ((2.6e-5 * tension * tension * 4.0) / r) * h2 * h2; $vk = ((300.0 * wash) / (r * r)) * h2 * h2;`,
  },
  steps(ui, fs, R) { return controlOf(this).steps(ui, fs, R); },
  setParams(ui, fs, K, R) { return controlOf(this).setParams(ui, fs, K, R); },
  /**
   * Linear part for the modal engine (src/modal). One explicit step is
   *   (1 + s0) u' = 2u - (1 - s0) u_ - k B u + s1 L (u - u_) - s2 B (u - u_)
   * with B and L read off this instrument's own update by probing.
   */
  modal: {
    operators: { B: { params: { mu2: 1 }, sign: -1 }, L: { params: { s1: 1 }, sign: 1 } },
    coef: (P) => ({ k: P.mu2, s0: P.s0, s1: P.s1, s2: P.s2 }),
    // softest plate (thinnest, largest, on the coarsest grid): bounds which modes can be audible
    kMin: (K, fs) => ((0.5 * (SIZE_REF / 22) ** 2 * (R_LEAST / R_TUNED) ** 2) / ((K * fs) / 48000)) ** 2,
    nonlinear: (P) => P.vk,                      // wash: strength of the plate coupling
    // the previous step's Laplacian and biharmonic. A new step count retimes only L carries (engine/params.js
    // carriesFor, the hosts' retime passes): bp keeps the old step's for one step, its loss off by under 0.2% of a
    // step's change in the highest modes
    carries: { lp: { op: 'L', of: 'prev' }, bp: { op: 'B', of: 'prev' } },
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
    let sd = $s0 + fingerDamp;
    let inv = 1.0 / (1.0 + sd);
    ud = inv;
    un = (2.0*c - (1.0 - sd)*PREV - $mu2*bi + $s1*(lap - C_lp) - $s2*(bi - C_bp)) * inv - hitF - fingerForce;
    C_lp = lap;
    C_bp = bi;
  `,
};
