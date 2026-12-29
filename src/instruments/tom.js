import { SHAPES } from './shapes.js';
import { kick } from './kick.js';
import { slider, choice } from './controls.js';

/**
 * Tom: two heads on a rigid shell, coupled through the air inside, radiating into the room (runtime/src/drum_model.cpp), at a
 * tom's size and struck by a drumstick. With all of the model's physics (whole): lugs not quite equally tight, the
 * bottom head and the air both ways round, each shape radiating as it does, the shell giving on its mount, the
 * plastic's loss and its friction as the head stretches, and the time sound takes from the head to the mic.
 *
 * Its values were fitted to recorded toms (Virtuosity Drums, a high and a low one, each struck hard and softly; the
 * stick, its speed and the mic too: runtime/src/instruments.cpp drumParams). Heard by a mic over the kit, as those
 * were, close over the head, or from a metre in front (the heads' pumping only).
 *
 * The stick lands where you click (keys and MIDI: a quarter of the way out, where drummers hit toms). Wood is stiff and
 * quick; a felt mallet soft and slow.
 */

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
  kind: 'kick',                 // the two-head modal engine, as the kick
  geometry: { mask: SHAPES.round, fields: {} },
  verb: 'hit',
};
