import { DAMPING, MALLET, slider, hold, about } from './controls.js';
import { DRUM_GESTURES, PEDAL_GESTURES } from './gestures.js';

/** Hi-hat: two 14" cymbals face to face, laid out side by side on the grid (the top one left). Its physics, and what its controls set
 *  in it, is the engine's: runtime/src/hihat_spec.cpp and hihat_step.cpp. */
export const hihat = {
  id: 'hihat',
  name: 'Hi-hat',
  controls: [
    slider('tension', 'Thickness', ['thin, dark', 'thick, bright'], 0.4, { about: 'From 0.75 mm to 1.8 mm of bronze, 630 to 1530 g for each 14″ cymbal: thicker is higher and brighter. By default 1.07 mm, 900 g.' }),
    slider('wash', 'Wash', ['clean', 'crashy shimmer'], 0.5, { about: 'How much the metal stretches as it bends, which spreads a hit\'s energy into a shimmer. 0.5 is what bronze does, 0 rings clean, 1 is four times as much.' }),
    slider('pedal', 'Pedal', ['open', 'closed, pressed'], 0.58, { on: 'rod',
      about: 'Where the foot holds the pedal: 0 the foot up, the cymbals 6 mm clear of each other; 0.58 open as it is mostly played, a fifth of a millimetre apart; 0.61 half open, sizzling as they touch; closed from about 0.7; 1 pressed 1.5 mm together. A score moves it with the pedal gesture.' }),
    hold('foot', 'Foot (or hold F)', 'Chick: hold to close', 'foot',
      { about: 'The foot coming down while held, the cymbals clapping shut (the "chick"), and back up when let go.' }),
    { ...about(DAMPING, 'A hand on the metal: at 0 nothing touches it, and open its lowest tones ring (60 dB down) for about 30 s; 0.4 s at 1.'), def: 0 },
    { ...about(MALLET, 'What strikes it: a wood stick touches it for a fifth of a millisecond, a bright tick; a felt tip for twelve times as long.'), def: 1, on: 'params' }],
  look: 2,
  prefer: 'gpu', cpuCost: 1.8,   // where Auto runs it: on the page a CPU thread plays it at half real time, threads together or the GPU in time
  gestures: [...DRUM_GESTURES, ...PEDAL_GESTURES],
  grid: { gpu: { G: 72, R: 34.875 }, cpu: { G: 72, R: 34.875 }, min: 72 },   // (as the engine's)
  draw: { xc: 16 / 31, rd: 13.75 / 31 },   // each disc's middle and radius, of the grid's R
  noPitch: ['No pitch', 'two cymbals clashing · pedal to open and close'],
};
