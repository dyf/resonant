import { tom } from './tom.js';
import { slider, choice } from './controls.js';

/**
 * Snare drum: a tom's two heads, shell and air (tom.js, runtime/src/kick.cpp) at a 14" snare's size, its thin bottom head
 * with 20 steel wires lying across it (src/parts/components.js wires). Each wire is a string of its own, held by the
 * strainer a little past the head so that it presses on it; the head throws the wires off and they slap back, all along
 * their length and never quite together: the buzz. A mic over the kit hears that from below, off the floor.
 *
 * Its values were fitted to a recorded snare (Virtuosity Drums) struck hard and softly, with its wires on and thrown off:
 * one drum for all four; the stick, its speed, the mic and the floor too (runtime/src/instruments.cpp snareParams).
 */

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
};
