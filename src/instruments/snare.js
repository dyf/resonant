import { lit } from '../lang/geometry.js';
import { controlOf } from '../lang/control.js';
import { DAMPING, MALLET, slider, choice, about } from './controls.js';

/**
 * Snare drum: a 14" head (the membrane of drum.js, tuned higher) with snare wires lying against it. Each
 * cell under the wires carries a bit of wire: a light mass held up against the head by the strainer
 * (a spring towards a rest position just past the head, so the wires press on it) that can only push, never
 * pull. A soft stroke moves the head less than the wires' preload and they ride along with it; a firm one
 * throws the head away from the wires faster than their spring can follow, and they slap back against it,
 * over and over: the buzz. Throwing the snares off removes them.
 *
 * The buzz is a noise only if the slaps land out of step. Each cell's bit of wire has its own frequency (a
 * fixed spread over 1..SPREAD times the base, field wk): with one frequency for every cell they all came back
 * together, and the "buzz" was a low thud on the head's tone, a tom's sound. The wires are heavy enough
 * (mr) for their slaps to carry, yet light enough to let the head ring: at two and a half times the mass they stopped its tones
 * from 250 Hz to 1 kHz in a quarter of a second. The head keeps its high partials longer than a tom's, where the slaps live.
 *
 * One head stands for both (on a real snare the wires touch the bottom head, which the air in the shell
 * drives from the struck one): the wires press on the head the stick hits. Same update on both engines.
 *
 * Displacement is in the drum's own units; positive is up, away from the wires (a stroke pushes the head down). Wire quantities per step, so the buzz doesn't change with the simulation rate:
 *   kw  the wires' base spring (times wk per cell), kc the contact stiffness (half the stiffest the explicit
 *       step allows: at the limit the wires chatter on by themselves after the head is quiet),
 *   pa  how hard the strainer presses each bit of wire on the head (the snare tension), mr the wires' mass per
 *       head mass, dw the wires' damping (they are coiled springs rubbing on each other), dc what a slap loses:
 *       a loss while a wire is pressed into the head. Without it the wires bounced on at full strength for as long as
 *       the head's note threw them, a buzz 10 dB over recorded ones at 4 and 8 kHz from 0.1 to 0.3 s.
 */
const BAND = 0.36;   // the wires cover the middle of the head, |y| < BAND radii (a 14" head, ~5" of wires)
const SPREAD = 6;    // each cell's bit of wire rings at 1..SPREAD times the strainer's base frequency
export const snare = {
  id: 'snare',
  name: 'Snare',
  controls: [
    slider('tension', 'Tension', ['fat, low', 'crisp, high'], 0.66, { about: 'The head\'s tension: its note from about 145 to 300 Hz on the drum (230 Hz by default).' }),
    choice('snares', 'Snares', [[1, 'On'], [0, 'Off']], 1, { about: 'The wires against the head: on, the buzz; off, a ringing tom-like note.' }),
    slider('wires', 'Snare tension', ['loose, long buzz', 'tight, short'], 0.5,
      { about: 'How hard the strainer holds the wires to the head: loose, they buzz long and loose; tight, short and crisp, and they choke the head sooner.' }),
    about(DAMPING, 'How long the head rings: 2.3 s at 0, 0.12 s at 1, with the snares off (the wires damp it more).'),
    about(MALLET, 'What strikes it: felt touches the head for about 2.7 ms, a wood stick 0.2 ms, with a sharper crack.'),
  ],
  look: 0,
  prefer: 'cpu', cpuCost: 0.33,   // where Auto runs it: CPU threads play it at ~3× real time
  output: { pickup: 'velocity', gain: 48 },   // a close mic: the head's velocity carries the wires' buzz
  grid: { gpu: { G: 64, R: 28 }, cpu: { G: 64, R: 28 }, fine: 88 },
  stepsPerSample: { gpu: 2, cpu: 2 },   // the tests' fixed step count (the page uses steps())
  params: ['c2', 's0', 's1', 'kw', 'kc', 'pa', 'mr', 'dw', 'dc', 'son'],
  ramps: ['c2'],                   // glides through a batch when the control moves (engine/params.js)
  fields: ['sn', 'wk'],            // 1 under the wires; each cell's wire stiffness, times the base
  carries: ['lp', 'w', 'wo'],      // previous Laplacian (loss); the wire's displacement now and a step ago
  helpers: [],
  geometry: {   // in the instrument language (src/lang/geometry.js); spot(x, y): a fixed pseudo-random number in [0, 1) for a place
    mask: 'return hypot(x, y) < 1.0;',
    fields: {
      sn: `var v = 0.0; if (abs(y) < ${lit(BAND)} && hypot(x, y) < 0.93) { v = 1.0; } return v;`,
      wk: `return pow(${lit(SPREAD)}, 2.0*spot(x, y));`,   // frequency 1..SPREAD × base, log-uniform: stiffness its square
    },
  },
  hit: { width: [0.025, 0.05], seconds: [0.0002, 0.0025], amp: 0.5 },   // width (radii) and duration (s): a + b (1 - hard)
  finger: { damp: 0.03 },

  fundamental: (ui) => 120 * 2 ** (1.3 * ui.tension),   // 120–295 Hz
  // the controls as physics, in the instrument language (src/lang/control.js): both runtimes run it
  control: {
    inputs: { tension: null, damp: null, wires: 0.5, snares: 1 },
    extra: ['_c'],
    steps: `return max(1.0, ceil((120.0 * pow(2.0, 1.3 * tension) * R) / (0.3828 * fs * 0.68) - 1e-9));`,
    params: `
      let c = min(0.68, (120.0 * pow(2.0, 1.3 * tension) * R) / (0.3828 * fs * K));
      let T60 = 0.12 + 2.2 * pow(1.0 - damp, 1.6);
      let r = (K * fs) / 48000.0;                         // steps per 48 kHz sample
      // the wires' base ring, Hz (each cell's is 1..SPREAD times it): a tight strainer holds them stiffer
      $kw = pow(6.283185307179586 * (100.0 + 100.0 * wires) / (fs * K), 2.0);
      // how hard the strainer presses each bit of wire on the head (an acceleration per step^2): tighter, harder.
      // Firm enough that the wires come to rest on the head within a few tenths of a second, as recorded ones do
      $pa = pow(6.283185307179586 * (120.0 + 380.0 * wires) / (fs * K), 2.0) * 0.045;
      // the head keeps its high partials longer than a tom's: the wires' slaps live up there
      $c2 = c * c; $s0 = 6.9 / (T60 * fs * K); $s1 = (0.15 * (0.0004 + 0.0035 * damp) * 48000.0) / (fs * K); $_c = c;
      $kc = 0.5 / (r * r); $mr = 0.2; $dw = (0.00005 + 0.0001 * wires) / r; $dc = 0.015 / r; $son = snares;`,
  },
  steps(ui, fs, R) { return controlOf(this).steps(ui, fs, R); },
  setParams(ui, fs, K, R) { return controlOf(this).setParams(ui, fs, K, R); },
  pitch(ui, fs, K, R, p) { return (0.3828 * p._c * fs * K) / R; },
  noPitch: ['By ear', ''],

  update: `
    let c = U(0,0); let l = U(-1,0); let r = U(1,0); let d = U(0,-1); let t = U(0,1);
    let lap = l + r + d + t - 4.0*c;
    let sd = $s0 + fingerDamp;
    // the wires lie below the head (positive is up, away from them): each bit is pulled up by the strainer
    // towards a rest just above the head, and the head stops it; contact pushes only, never pulls
    let on = $son * F_sn(0,0);
    let w = C_w;
    var f = 0.0;                                       // the wire is pressing into the head: a spring, and a loss on the way in and out
    if (w > c) { f = max(0.0, $kc*(w - c) + $dc*((w - C_wo) - (c - PREV))); }
    // this cell's wire: its own stiffness, and the strainer's press (the same in every cell)
    let wn = 2.0*w - C_wo - $kw*F_wk(0,0)*w + $pa - f - $dw*(w - C_wo);
    // on the head: the wires' push, less what they press with at rest (the head sits balanced against them)
    let fw = on * $mr * (f - $pa);
    un = (2.0*c - (1.0 - sd)*PREV + $c2*lap + $s1*(lap - C_lp) + fw) / (1.0 + sd) - hitF - fingerForce;
    C_lp = lap;
    C_wo = on * w;
    C_w = on * wn;
  `,
};
