import { SHAPE, DAMPING, MALLET, slider, about } from './controls.js';

/** Drum: an ideal membrane, clamped at the rim. Its physics, and what its controls set in it, is the engine's: runtime/src/drum_spec.cpp. */
export const drum = {
  id: 'drum',
  name: 'Drum',
  controls: [SHAPE,
    slider('tension', 'Tension', ['slack, low', 'tight, high'], 0.4, { about: 'The head\'s tension: its note from 60 to 240 Hz (round), two octaves.' }),
    about(DAMPING, 'How long it rings: its note dies away (60 dB) in about 4 s at 0, 0.15 s at 1. More also dulls the highs sooner.'),
    about(MALLET, 'What strikes it: felt touches the head for about 3.5 ms and is soft and round; a wood stick 0.25 ms, a sharp attack with more highs.')],
  look: 0,                         // drawing style: 0 = drum skin, 1 = cymbal
  prefer: 'cpu', cpuCost: 0.2,   // where Auto runs it: CPU threads play it at ~5× real time
  grid: { gpu: { G: 64, R: 28 }, cpu: { G: 64, R: 28 } },
  /** Its lowest note (Hz), or null when its shape has no formula: a round one's is 0.3828 of its waves' speed over its radius, a square
   *  one's 1 / sqrt 2 of that over its side, 1.772 radii. */
  pitch(ui) {
    const round = 60 * 2 ** (2 * ui.tension), speed = round / 0.3828;
    return { round, square: (Math.SQRT1_2 * speed) / 1.772 }[ui.shape || 'round'] ?? null;
  },
  noPitch: ['By ear', 'no formula for this shape'],
};
