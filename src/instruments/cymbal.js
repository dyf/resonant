import { DAMPING, MALLET, choice, slider, about } from './controls.js';

/** Cymbal: a dished, hammered bronze plate, a crash or a ride. Its physics, and what its controls set in it, is the engine's:
 *  runtime/src/cymbal_spec.cpp and cymbal_step.cpp. */
export const cymbal = {
  id: 'cymbal',
  name: 'Cymbal',
  controls: [
    choice('shape', 'Kind', [['crash', 'Crash'], ['ride', 'Ride']], 'crash', { on: 'rebuild',
      about: 'Which cymbal it is made as: a crash, evenly made, that swells, or a ride, more unevenly hammered, that pings.' }),
    slider('size', 'Size', ['14″', '22″'], 18, { min: 14, max: 22, step: 1, about: 'The diameter in inches: bigger is lower, and its tones spread further down. The kit\'s crash is 17″, its ride 21″.' }),
    slider('tension', 'Thickness', ['thin, dark', 'thick, bright'], 0.4, { about: 'From 0.5 mm to 2 mm of bronze: thicker is higher and brighter. The kit\'s crash is 0.7 mm, its ride 1.6 mm.' }),
    slider('wash', 'Wash', ['clean ping', 'crashy shimmer'], 0.5, { about: 'How much the metal stretches as it bends, which spreads a hit\'s energy into a shimmer that builds after the stroke. 0.5 is as the recorded cymbals do, 0 rings clean, 1 is four times as much.' }),
    { ...about(DAMPING, 'A hand on the metal: at 0 nothing touches it and its lowest tones ring (60 dB down) for 20 to 40 s; about 0.5 s at 1.'), def: 0 },
    { ...about(MALLET, 'What strikes it: a felt tip touches it for several milliseconds, a soft swell; a wood stick for about half of one, a bright ping.'), def: 1, on: 'params' }],
  look: 1,
  prefer: 'gpu', cpuCost: 0.35,   // where Auto runs it: a big grid for the plate
  grid: { gpu: { G: 48, R: 20.625 }, cpu: { G: 36, R: 15.46875 }, min: 36 },   // (as the engine's)
  noPitch: ['No pitch', 'hundreds of crowded partials · try the bell'],
};
