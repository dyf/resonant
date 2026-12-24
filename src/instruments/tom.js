import { SHAPES } from './shapes.js';
import { kickModel, kickDisplay } from '../kick/model.js';
import { kick } from './kick.js';
import { slider, choice } from './controls.js';
import { exp, log, pow } from '../engine/math.js';   // portable: the C++ runtime computes the same (runtime/src/instruments.cpp)

/**
 * Tom: two heads on a rigid shell, coupled through the air inside, radiating into the room (src/kick/model.js), at a
 * tom's size and struck by a drumstick. With all of the model's physics (whole): lugs not quite equally tight, the
 * bottom head and the air both ways round, each shape radiating as it does, the shell giving on its mount, the
 * plastic's loss and its friction as the head stretches, and the time sound takes from the head to the mic.
 *
 * Its values were fitted to recorded toms (Virtuosity Drums, a high and a low one, each struck hard and softly; the
 * stick, its speed and the mic too). Heard by a mic over the kit, as those were, close over the head, or from a metre
 * in front (the heads' pumping only).
 *
 * The stick lands where you click (keys and MIDI: a quarter of the way out, where drummers hit toms). Wood is stiff and
 * quick; a felt mallet soft and slow.
 */
/** The two fitted drums: the heads (kg/m2, m), the plastic's loss (dB/s, levelling off at Hz) and friction (s), what the mount takes (1/s), how it is turned (rad). */
const HIGH = {
  sigB: 0.6, sigR: 0.419, HB: 0.000268, HR: 0.000261, hfDb: 191.0, hfLevel: 2223.0, friction: 0.000182,
  mount: [0.061, 1.86, 0.502], lugTurn: 1.04,
};
const LOW = {
  sigB: 0.597, sigR: 0.374, HB: 0.00026, HR: 0.000167, hfDb: 154.0, hfLevel: 1670.0, friction: 0.0022,
  mount: [0.0, 3.63, 3.15], lugTurn: 0.913,
};
/** Where the mic over the kit is to each (m from the drum's axis, m up, angle), and the close one (fraction of the radius, m up, angle). */
const OVER_HIGH = [0.458, 0.417, 0.05], OVER_LOW = [0.281, 0.379, 0.737], CLOSE = [0.75, 0.06, 2.2];
export const TOM_SIZES = {   // diameter x depth (inches), batter fundamental range in vacuo (Hz, slack ... tight), its heads, its place under the mic
  10: { d: 10, L: 8, f: [105, 260], heads: HIGH, over: OVER_HIGH },
  12: { d: 12, L: 7.3, f: [84, 210], heads: HIGH, over: OVER_HIGH },
  14: { d: 14, L: 12.3, f: [70, 170], heads: LOW, over: OVER_LOW },
  16: { d: 16, L: 16, f: [52, 135], heads: LOW, over: OVER_LOW },
};
const IN = 0.0254;

export const tom = {
  ...kick,
  id: 'tom',
  name: 'Tom',
  controls: [
    choice('size', 'Size', [[10, '10″'], [12, '12″'], [14, '14″'], [16, '16″ floor']], 12,
      { about: 'The head\'s diameter in inches, each with its shell\'s depth (8″ to 16″ deep). Bigger is lower: at the kit\'s tuning 10″ is 137 Hz, 12″ 110 Hz, the 16″ floor tom 57 Hz.' }),
    slider('tension', 'Tuning', ['low, slack', 'high, tight'], 0.35, { about: 'The top head\'s tension: an octave and a third of range for each size.' }),
    slider('reso', 'Bottom head', ['lower than the top', 'higher'], 0.51,
      { min: -1, about: 'The bottom head\'s tuning against the top, up to half an octave lower (-1) or higher (1): most drummers have it a few semitones higher. The two heads and the air in the shell make the note.' }),
    slider('damp', 'Damping', ['open, singing', 'muffled'], 0, { about: 'Muffling on the head: with none (0) the bare head dies as recorded toms\' do; at 1 the note is gone (60 dB) in a quarter of a second.' }),
    slider('hard', 'Stick', ['felt mallet', 'wood tip'], 0.8, { on: 'setBeater', about: 'What strikes it: a felt mallet is soft and round; a wood tip has a sharp attack.' }),
    choice('kmic', 'Microphone', [['over', 'Over the kit'], ['top', 'Close, over the head'], ['front', '1 m in front']], 'over',
      { on: 'setKickMic', about: 'Where it is heard from: over the kit, 40 cm above the head and off to one side; close, 6 cm over the head by the rim, for the stick\'s attack; 1 m in front, rounder and darker.' }),
  ],
  kind: 'kick',                 // the two-head modal engine, as the kick (src/kick)
  geometry: { mask: SHAPES.round, fields: {} },
  outGain: { inside: 1 / 400, front: 1 / 24, top: 1 / 440, over: 1 / 100 },   // about the kick's level for a full stroke
  verb: 'hit',
  mic: 'over',

  modelParams(ui) {
    const s = TOM_SIZES[ui.size ?? 12], a = (s.d * IN) / 2, fB = s.f[0] * pow(s.f[1] / s.f[0], ui.tension), damp = ui.damp;
    return {
      a, L: s.L * IN, ...s.heads, whole: 1, lugSpread: 0.25,
      fB, fR: fB * pow(2, 0.5 * (ui.reso ?? 0)),
      t60: 6.0 * pow(0.04, damp), hfDb: s.heads.hfDb * pow(10, damp),
      portR: 0,
      beatX: a * 0.239, beatRad: 0.013, beaterMass: 0.0146,   // the stick's tip: what it covers, and as heavy as it acts
      strikeAt: [0.05, 0.3, 0.55, 0.8, 0.92],           // the stick may land anywhere: keep the modes any of these reach
      fmaxB: 8000, fmaxR: 2500, fmaxCav: 2000,
      maxModes: 1200,                                   // (a slack 16" head with 700 lost its ring at 4 kHz)
      mic: [a / 3, 0, 0.1], frontDist: 1,
      topMic: ui.kmic === 'top' ? CLOSE : [s.over[0] / a, s.over[1], s.over[2]],
    };
  },
  /** Stick contact: a felt mallet (soft) to a wooden tip (stiff, quick). */
  beater(hard) {
    return { K: exp((1 - hard) * log(2e7) + hard * log(1740000000.0)), p: 2.352 - 0.43 * hard, lam: 0.265 - 0.16 * hard };
  },
  speed: (vel) => 10.0 * vel,
  hold: 15,                     // the finger: the stick pressed into the head (a dead stroke)
  build(ui, fs) { return kickModel(this.modelParams(ui), fs); },
  display: (model, grid) => kickDisplay(model, grid, 900),
};
