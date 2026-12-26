import { kickModel, kickDisplay } from '../kick/model.js';
import { tom } from './tom.js';
import { slider, choice } from './controls.js';
import { exp, log, pow } from '../engine/math.js';   // portable: the C++ runtime computes the same (runtime/src/instruments.cpp)

/**
 * Snare drum: a tom's two heads, shell and air (tom.js, src/kick/model.js) at a 14" snare's size, its thin bottom head
 * with 20 steel wires lying across it (src/parts/components.js wires). Each wire is a string of its own, held by the
 * strainer a little past the head so that it presses on it; the head throws the wires off and they slap back, all along
 * their length and never quite together: the buzz. A mic over the kit hears that from below, off the floor.
 *
 * Its values were fitted to a recorded snare (Virtuosity Drums) struck hard and softly, with its wires on and thrown off:
 * one drum for all four; the stick, its speed, the mic and the floor too.
 */
const MIC = [1.824, 0.958, 0.911], CLOSE = [0.75, 0.06, 2.2];   // over the kit, and close: fraction of the radius from the axis, m up, angle

export const snare = {
  ...tom,
  id: 'snare',
  name: 'Snare',
  controls: [
    slider('tension', 'Tension', ['fat, low', 'crisp, high'], 0.55, { about: 'The top head\'s tension: its note in a vacuum from 180 to 340 Hz (255 Hz by default); the air on it brings that down by about a quarter.' }),
    slider('reso', 'Bottom head', ['looser', 'tighter'], 0.5, { about: 'The bottom head\'s tuning against the top: from a major third above it to nearly an octave. It is a fifth above by default, as on the recorded drum.' }),
    choice('snares', 'Snares', [[1, 'On'], [0, 'Off']], 1, { about: 'The 20 steel wires against the bottom head: on, the buzz; off, a ringing tom-like note.' }),
    slider('wires', 'Snare tension', ['loose', 'tight'], 0.5, { about: 'How tightly the strainer pulls the wires, from a quarter to four times the recorded drum\'s tension. Tighter wires press harder on the head and come back to it sooner.' }),
    slider('damp', 'Damping', ['open', 'muffled'], 0, { about: 'Muffling on the heads: with none (0) they die as the recorded drum\'s do.' }),
    slider('hard', 'Stick', ['felt mallet', 'wood tip'], 0.8, { on: 'setBeater', about: 'What strikes it: a felt mallet is soft and round; a wood tip has a sharp crack.' }),
    choice('kmic', 'Microphone', [['over', 'Over the kit'], ['top', 'Close, over the head'], ['front', '1 m in front']], 'over',
      { on: 'setKickMic', about: 'Where it is heard from: over the kit, a metre above the head and off to one side; close, 6 cm over the head by the rim; 1 m in front (the heads\' pumping only: no buzz).' }),
  ],
  cpuCost: 0.6,                 // live (detail); its wires are most of that
  // how high its bottom head goes (kHz): the wires rattle it at every pitch, and its shapes to 17 kHz take more than a thread in
  // the page. Live as far as there is room (Auto's steps, src/app/quality.js), offline all the way
  detail: { live: 6, fine: 17, min: 4, max: 17 },
  cpuOnly: true,                // there is no GPU engine for the wires: they read too much memory each sample for one
  outGain: { inside: 1 / 400, front: 1 / 24, top: 1 / 440, over: 1 / 100 },

  modelParams(ui) {
    const a = 0.1681, fB = 255.3 * pow(1.889, ui.tension - 0.55), damp = ui.damp, on = (ui.snares ?? 1) > 0;
    return {
      a, L: 0.1004, sigB: 0.6, sigR: 0.09369, HB: 0.0002423, HR: 0.00007311,
      whole: 1, lugSpread: 0.25, lugTurn: 3.563, mount: [0.2822, 36.46, 0.129], airMass: 1,
      fB, fR: fB * 1.513 * pow(1.5, (ui.reso ?? 0.5) - 0.5),
      t60: 3.418 * pow(0.04, damp), hfDb: 290.9 * pow(10, damp), hfLevel: 2885, friction: 0.0007958,
      portR: 0, beatX: a * 0.264, beatRad: 0.00557, beaterMass: 0.01266,
      strikeAt: [0.05, 0.3, 0.55, 0.8, 0.92],
      fmaxB: 14000, fmaxR: on ? 17000 : 4000, fmaxCav: 2000, maxModes: 4000,
      mic: [a / 3, 0, 0.1], frontDist: 1, topMic: ui.kmic === 'top' ? CLOSE : MIC, floor: [0.594, 0.9292],
      // kg, Hz, m, N/m, s, 1/s, m2/s, share, m
      wires: on ? [0.02866, 28.9 * pow(4, (ui.wires ?? 0.5) - 0.5), 0.00002973, 23400, 4.076e-7, 0.5, 0.0003199, 0.5304, 0.2419] : [0, 0, 0, 0, 0, 0, 0, 0, 0],
    };
  },
  /** Stick contact: a felt mallet (soft) to a wooden tip (stiff, quick); 0.8: the recorded drum's stick. */
  beater(hard) {
    return { K: exp((1 - hard / 0.8) * log(2e7) + (hard / 0.8) * log(1767000000)), p: 2.3 - Math.min(hard, 0.8), lam: 0.265 - 0.114375 * hard };
  },
  speed: (vel) => 12 * vel,
  hold: 15,
  build(ui, fs) { return kickModel(this.modelParams(ui), fs); },
  display: (model, grid) => kickDisplay(model, grid, 900),
};
