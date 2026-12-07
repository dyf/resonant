import { DAMPING, MALLET, slider, choice } from './controls.js';

/**
 * Snare drum: a 14" head (the membrane of drum.js, tuned higher) with snare wires lying against it. Each
 * cell under the wires carries a bit of wire: a light mass held up against the head by the strainer
 * (a spring towards a rest position just past the head, so the wires press on it) that can only push, never
 * pull. A soft stroke moves the head less than the wires' preload and they ride along with it; a firm one
 * throws the head away from the wires faster than their spring can follow, and they slap back against it,
 * over and over, cell by cell out of step: the buzz. Throwing the snares off removes them.
 *
 * One head stands for both (on a real snare the wires touch the bottom head, which the air in the shell
 * drives from the struck one): the wires press on the head the stick hits. Same update on both engines.
 *
 * Displacement is in the drum's own units; positive is up, away from the wires (a stroke pushes the head down). Wire quantities per step, so the buzz doesn't change with the simulation rate:
 *   kw  the strainer's spring (wire stiffness to its rest), kc the contact stiffness,
 *   pre how far past the head the wires' rest lies (the snare tension), mr the wires' mass per head mass,
 *   dw  the wires' damping (they are coiled springs rubbing on each other).
 */
const BAND = 0.36;   // the wires cover the middle of the head, |y| < BAND radii (a 14" head, ~5" of wires)
export const snare = {
  id: 'snare',
  name: 'Snare',
  controls: [
    slider('tension', 'Tension', ['fat, low', 'crisp, high'], 0.55),
    choice('snares', 'Snares', [[1, 'On'], [0, 'Off']], 1),
    slider('wires', 'Snare tension', ['loose, long buzz', 'tight, short'], 0.5),
    DAMPING, MALLET,
  ],
  look: 0,
  prefer: 'cpu',                  // where Auto runs it: CPU threads play it at ~3× real time
  output: { pickup: 'velocity', gain: 8 },   // a close mic: the head's velocity carries the wires' buzz
  grid: { gpu: { G: 64, R: 28 }, cpu: { G: 64, R: 28 } },
  stepsPerSample: { gpu: 2, cpu: 2 },   // the tests' fixed step count (the page uses steps())
  params: ['c2', 's0', 's1', 'kw', 'kc', 'pre', 'mr', 'dw', 'son'],
  ramps: ['c2'],                   // glides through a batch when the control moves (engine/params.js)
  fields: ['sn'],                  // 1 under the wires
  carries: ['lp', 'w', 'wo'],      // previous Laplacian (loss); the wire's displacement now and a step ago
  helpers: [],
  mask: (x, y) => Math.hypot(x, y) < 1,
  fieldValue: { sn: (x, y) => (Math.abs(y) < BAND && Math.hypot(x, y) < 0.93 ? 1 : 0) },
  hit: { width: (hard) => 0.025 + 0.05 * (1 - hard), seconds: (hard) => 0.0002 + 0.0025 * (1 - hard), amp: 0.5 },
  finger: { damp: 0.03 },

  fundamental: (ui) => 150 * 2 ** (1.4 * ui.tension),   // 150–400 Hz
  steps(ui, fs, R) { return Math.max(1, Math.ceil((this.fundamental(ui) * R) / (0.3828 * fs * 0.68) - 1e-9)); },

  setParams(ui, fs, K, R) {
    const c = Math.min(0.68, (this.fundamental(ui) * R) / (0.3828 * fs * K));
    const T60 = 0.12 + 1.6 * (1 - ui.damp) ** 1.6;
    const r = (K * fs) / 48000;                         // steps per 48 kHz sample
    const tight = ui.wires ?? 0.5, wf = 120 + 380 * tight;   // the wires' own ring, Hz: a tight strainer holds them stiffer
    const kw = (2 * Math.PI * wf / (fs * K)) ** 2;
    return {
      c2: c * c, s0: 6.9 / (T60 * fs * K), s1: ((0.0004 + 0.0035 * ui.damp) * 48000) / (fs * K), _c: c,
      kw, kc: 1 / (r * r), pre: 0.002 + 0.01 * tight, mr: 0.1, dw: (0.0003 + 0.0006 * tight) / r, son: ui.snares ?? 1,
    };
  },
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
    let f = $kc * max(0.0, w - c);                     // the wire is pressing into the head
    let wn = 2.0*w - C_wo - $kw*(w - $pre) - f - $dw*(w - C_wo);
    // on the head: the wires' push, less what they press with at rest (the head sits balanced against them)
    let fw = on * $mr * (f - $kw*$pre);
    un = (2.0*c - (1.0 - sd)*PREV + $c2*lap + $s1*(lap - C_lp) + fw) / (1.0 + sd) - hitF - fingerForce;
    C_lp = lap;
    C_wo = on * w;
    C_w = on * wn;
  `,
};
