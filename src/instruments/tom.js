import { SHAPES } from './shapes.js';
import { kickModel, kickDisplay } from '../kick/model.js';
import { kick } from './kick.js';
import { slider, choice } from './controls.js';
import { exp, log, pow } from '../engine/math.js';   // portable: the C++ runtime computes the same (runtime/src/instruments.cpp)

/**
 * Tom: the kick's two-head model (src/kick/model.js: batter and resonant head on a rigid shell, coupled
 * through the air inside, radiating into the room) at a tom's size, with tom heads and a drumstick for the
 * beater. Heard by a close mic over the head (every mode of the batter, by Rayleigh's integral: so the ring
 * modes a stroke off the centre sets going are heard too), or from a metre in front (the heads' pumping only).
 *
 * The stick lands where you click (keys and MIDI: a third of the way out, where drummers hit toms). It is the
 * kick's beater with a stick's mass and contact: wood is stiff and quick; a felt mallet soft and slow.
 */
export const TOM_SIZES = {   // diameter x depth (inches), batter fundamental range in vacuo (Hz, slack ... tight)
  10: { d: 10, L: 8, f: [130, 260] },
  12: { d: 12, L: 9, f: [105, 210] },
  14: { d: 14, L: 12, f: [85, 170] },
  16: { d: 16, L: 16, f: [65, 135] },
};
const IN = 0.0254;

export const tom = {
  ...kick,
  id: 'tom',
  name: 'Tom',
  controls: [
    choice('size', 'Size', [[10, '10″'], [12, '12″'], [14, '14″'], [16, '16″ floor']], 12),
    slider('tension', 'Tuning', ['low, slack', 'high, tight'], 0.35),
    slider('reso', 'Bottom head', ['lower than the top', 'higher'], 0.1, { min: -1 }),
    slider('damp', 'Damping', ['open, singing', 'muffled'], 0.1),
    slider('hard', 'Stick', ['felt mallet', 'wood tip'], 0.8, { on: 'setBeater' }),
    choice('kmic', 'Microphone', [['top', 'Close, over the head'], ['front', '1 m in front']], 'top', { on: 'setKickMic' }),
  ],
  kind: 'kick',                 // the two-head modal engine, as the kick (src/kick)
  geometry: { mask: SHAPES.round, fields: {} },
  outGain: { inside: 1 / 400, front: 1 / 24, top: 1 / 440 },   // about the kick's level for a full stroke
  verb: 'hit',
  mic: 'top',

  modelParams(ui) {
    const s = TOM_SIZES[ui.size ?? 12], a = (s.d * IN) / 2, fB = s.f[0] * pow(s.f[1] / s.f[0], ui.tension);
    return {
      a, L: s.L * IN,
      sigB: 0.35, sigR: 0.26, HB: 0.254e-3, HR: 0.19e-3,   // single-ply 10 mil coated batter, 7.5 mil clear resonant head
      fB, fR: fB * pow(2, 0.5 * (ui.reso ?? 0)),
      t60: 6 * pow(0.04, ui.damp), radOff: 14, hfDb: 60 * pow(10, ui.damp),
      portR: 0,
      beatX: a / 3, beatRad: 0.025, beaterMass: 0.025,
      // (beatRad: the stick comes in at an angle and lands along its shoulder, not on a point; the air that patch
      // pushes is the attack's top: 12-17 dB under the note at 4 kHz, as close-miked toms have it)
      strikeAt: [0.05, 0.3, 0.55, 0.8, 0.92],           // the stick may land anywhere: keep the modes any of these reach
      fmaxB: 8000, fmaxR: 2500, fmaxCav: 2000,
      maxModes: 900,
      mic: [a / 3, 0, 0.1], frontDist: 1,
      topMic: [0.75, 0.06, 2.2],                        // a close mic 6 cm over the head, near the rim, off to one side
    };
  },
  /** Stick contact: a felt mallet (soft) to a wooden tip (stiff, quick). */
  beater(hard) {
    return { K: exp((1 - hard) * log(2e7) + hard * log(1.5e9)), p: 2.2 - 0.7 * hard, lam: 0.25 - 0.15 * hard };
  },
  speed: (vel) => 5 * vel,
  hold: 15,                     // the finger: the stick pressed into the head (a dead stroke)
  build(ui, fs) { return kickModel(this.modelParams(ui), fs); },
  display: (model, grid) => kickDisplay(model, grid, 900),
};
