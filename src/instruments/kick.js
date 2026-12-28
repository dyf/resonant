import { SHAPES } from './shapes.js';
import { slider, choice } from './controls.js';

/**
 * Kick drum: a modal instrument (the drum2 assembly, src/parts/drum2.js), not a grid one, so it is not in
 * INSTRUMENTS (whose members the code generators compile). The page draws the
 * batter head on a display grid from the model's low modes. What its controls set in the drum, and its beater,
 * is the engine's: runtime/src/instruments.cpp (kickModelParams, kickBeater).
 */
export const kick = {
  id: 'kick',
  name: 'Kick',
  controls: [
    slider('tension', 'Batter tuning', ['slack, low', 'tight, high'], 0.45,
      { about: 'The struck head\'s tension. The foot leaves the beater on the head, as most drummers do, so the beater\'s weight sets the thump as much as the head: it moves only from about 35 to 38 Hz.' }),
    slider('reso', 'Front head', ['lower than the batter', 'higher'], 0.67,
      { min: -1, about: 'The front head\'s tuning against the batter, up to an octave and a half lower (-1) or higher (1). The two heads and the air between them make the note.' }),
    choice('port', 'Port in the front head', [[0, 'None'], [4, '4″'], [6.7, '6.7″']], 6.7,
      { about: 'A hole in the front head, its diameter in inches: it lets the air inside out. On a muffled drum it changes little.' }),
    choice('kmic', 'Microphone', [['inside', 'Inside'], ['front', '1 m in front']], 'inside',
      { on: 'setKickMic', about: 'Where it is heard from: inside, 17 cm off the batter, for the thump and the click; 1 m in front, both heads in the open, with more middle and a softer click.' }),
    slider('damp', 'Muffling', ['ringing', 'muffled'], 0.45,
      { about: 'A pillow inside, against both heads: it stops the air in the shell, and drags on the heads\' slow motion more than on their fast. With none (0) the drum booms on for seconds; at 0.45 it is as muffled as the recorded kick it was fitted to.' }),
    slider('hard', 'Beater', ['felt', 'plastic'], 0.7, { about: 'The beater\'s face: felt is soft, with less click; plastic is hard, with a sharp click at 4-8 kHz.' }),
  ],
  kind: 'kick',
  cpuOnly: true, prefer: 'cpu', cpuCost: 0.3,   // its modes run at ~6× real time on a CPU thread; a GPU was slower
  look: 0,
  grid: { gpu: { G: 64, R: 28 }, cpu: { G: 64, R: 28 } },   // drawing only
  fields: [], carries: [], params: [],
  geometry: { mask: SHAPES.round, fields: {} },
  steps: () => 1,
  noPitch: ['', ''],
};
