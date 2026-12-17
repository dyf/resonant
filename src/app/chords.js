import { CHORDS, guitar } from '../instruments/strings.js';
import { slider, choice } from '../instruments/controls.js';

/**
 * The guitar from the computer's keys: the number row strums ten chords, down, or up with shift; S scratches the
 * strings of the chord played last. Which ten is a choice (CHORD_SETS), and all of them can be moved up the neck
 * together, as behind a capo. These are the page's own controls: a score names its chords or their frets itself.
 */

const named = (...names) => names.map((name) => ({ name, frets: CHORDS[name] }));
export const CHORD_SETS = {
  basic: named('E5', 'G5', 'A5', 'C5', 'D5', 'Em', 'G', 'C', 'D', 'Am'),
  // funk's sevenths and ninths, then chords on the four thin strings, all between the 7th and 12th frets
  funk: [...named('Am7', 'A7', 'D9', 'E9', 'A9'),
    { name: 'Am', frets: [null, null, 7, 9, 10, 8] }, { name: 'F', frets: [null, null, 10, 10, 10, 8] },
    { name: 'C', frets: [null, null, 10, 9, 8, 8] }, { name: 'G', frets: [null, null, 12, 12, 12, 10] },
    { name: 'Em', frets: [null, null, 9, 9, 8, 7] }],
};
export const CHORD_KEYS = ['Digit1', 'Digit2', 'Digit3', 'Digit4', 'Digit5', 'Digit6', 'Digit7', 'Digit8', 'Digit9', 'Digit0'];
export const SCRATCH_KEY = 'KeyS';

/** How far up the neck every chord still fits. */
export const MOST_UP = guitar.maxFret - Math.max(...Object.values(CHORD_SETS).flat().flatMap((c) => c.frets));

export const CHORD_CONTROLS = [
  choice('chordSet', 'Chords on keys 1 to 0', [['basic', 'Power, open'], ['funk', 'Funk, high']], 'basic'),
  slider('neck', 'Up the neck', ['where they are', `${MOST_UP} frets up`], 0, { max: MOST_UP, step: 1 }),
];

/** What a chord's frets are called, if they are one of the sets' or the named shapes; or undefined. */
export const chordName = (frets) => [...Object.entries(CHORDS).map(([name, f]) => ({ name, frets: f })), ...CHORD_SETS.funk]
  .find((c) => c.frets.length === frets.length && c.frets.every((f, s) => f === (frets[s] ?? null)))?.name;

const NOTES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
/** The set's chords, moved up the neck by up frets: [{ name, frets }], one a key. */
export const chordsOn = ({ chordSet, neck: up }) => CHORD_SETS[chordSet].map(({ name, frets }) => ({
  name: NOTES[(NOTES.indexOf(name[0]) + up) % 12] + name.slice(1),   // (the sets' roots are all naturals)
  frets: frets.map((f) => (f == null ? null : f + up)),
}));
