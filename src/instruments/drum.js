import { SHAPES } from './shapes.js';
import { controlOf } from '../lang/control.js';
import { SHAPE, DAMPING, MALLET, slider, about } from './controls.js';

/**
 * Drum: an ideal membrane (2-D wave equation) with frequency-dependent loss,
 * clamped at the rim. One simulation step per audio sample.
 */
export const drum = {
  id: 'drum',
  name: 'Drum',
  controls: [SHAPE,
    slider('tension', 'Tension', ['slack, low', 'tight, high'], 0.4, { about: 'The head\'s tension: its note from 60 to 240 Hz (round), two octaves.' }),
    about(DAMPING, 'How long it rings: its note dies away (60 dB) in about 4 s at 0, 0.15 s at 1. More also dulls the highs sooner.'),
    about(MALLET, 'What strikes it: felt touches the head for about 3.5 ms and is soft and round; a wood stick 0.25 ms, a sharp attack with more highs.')],
  look: 0,                         // drawing style: 0 = drum skin, 1 = cymbal
  prefer: 'cpu', cpuCost: 0.2,   // where Auto runs it: CPU threads play it at ~5× real time
  output: { pickup: 'displacement', gain: 1 },
  grid: { gpu: { G: 64, R: 28 }, cpu: { G: 64, R: 28 } },
  stepsPerSample: { gpu: 1, cpu: 1 },   // the tests' fixed step count (the page uses steps())
  params: ['c2', 's0', 's1'],
  ramps: ['c2'],                   // glides through a batch when the control moves (engine/params.js)
  fields: [],
  carries: ['lp'],                 // previous step's Laplacian, for the frequency-dependent loss
  helpers: [],
  geometry: { mask: SHAPES, fields: {} },   // outline by ui.shape (src/lang/geometry.js)
  // hit: width in instrument radii, contact time in seconds, strength
  hit: { width: [0.025, 0.059], seconds: [0.00025, 0.0032], amp: 0.5 },   // width (radii) and duration (s): a + b (1 - hard)
  finger: { damp: 0.03 },

  /** One step per sample unless the wave speed would pass the stability limit (high tension, low rate, fine grid). */
  // the controls as physics, in the instrument language (src/lang/control.js): both runtimes run it
  control: {
    inputs: { tension: null, damp: null },
    extra: ['_c'],
    steps: `return max(1.0, ceil((60.0 * pow(2.0, tension * 2.0) * R) / (0.3828 * fs * 0.68) - 1e-9));`,
    params: `
      let fTarget = 60.0 * pow(2.0, tension * 2.0);               // 60-240 Hz
      let c = min(0.68, (fTarget * R) / (0.3828 * fs * K));       // wave speed, cells per step (stability < 0.707)
      let T60 = 0.15 + 3.8 * pow(1.0 - damp, 1.6);
      $c2 = c * c; $s0 = 6.9 / (T60 * fs * K); $s1 = ((0.0004 + 0.0035 * damp) * 48000.0) / (fs * K); $_c = c;`,
  },
  steps(ui, fs, R) { return controlOf(this).steps(ui, fs, R); },
  setParams(ui, fs, K, R) { return controlOf(this).setParams(ui, fs, K, R); },
  /** Fundamental in Hz, or null when the shape has no closed form. */
  pitch(ui, fs, K, R, p) {
    if ((ui.shape || 'round') === 'round') return (0.3828 * p._c * fs * K) / R;   // j01 / 2π
    if (ui.shape === 'square') return (p._c * fs * K * Math.SQRT2) / (2 * 1.772 * R);
    return null;
  },
  noPitch: ['By ear', 'no formula for this shape'],

  update: `
    let c = U(0,0); let l = U(-1,0); let r = U(1,0); let d = U(0,-1); let t = U(0,1);
    let lap = l + r + d + t - 4.0*c;
    let sd = $s0 + fingerDamp;
    un = (2.0*c - (1.0 - sd)*PREV + $c2*lap + $s1*(lap - C_lp)) / (1.0 + sd) - hitF - fingerForce;
    C_lp = lap;
  `,
};
