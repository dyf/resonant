import { slider, choice } from './controls.js';
import { BASS_NECK, GUITAR_NECK } from '../strings/necks.js';

/**
 * String instruments: the electric bass and the electric guitar, their strings as modes (src/strings), plucked,
 * fretted and damped by the hands, heard through magnetic pickups and an amp (src/dsp). Played by
 * notes: a note picks a string and a fret (near where the fretting hand already is, on a string not already
 * holding a note), and the hands do what a player's do: the fretting finger stops the string, the plucking finger
 * (or pick) pulls it and lets go, and lifting the finger damps it. The guitar also strums chords. The hands, the
 * placing, and what the controls set are the engine's: runtime/src/instruments.cpp.
 */

const NAMES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
const noteName = (p) => `${NAMES[p % 12]}${Math.floor(p / 12) - 1}`;
const hz = (p) => 440 * 2 ** ((p - 69) / 12);

// controls both string instruments have
const LEGATO = choice('legato', 'Legato', [['hammer', 'Hammer-on'], ['slide', 'Slide']], 'hammer',
  { on: 'next', about: 'How a note played while another rings on the same string gets there: a hammer-on or pull-off, or a slide along the neck.' });
const ACTION_CONTROL = (def) => slider('action', 'Action', ['low, buzzy', 'high, clean'], def,
  { on: 'setStrings', about: 'How high the strings sit over the frets: 0.5 mm at the 12th fret, rattling against them, to 2.7 mm, clean.' });
const PICKUPS = (def) => slider('pickup', 'Pickups', ['neck', 'bridge'], def,
  { on: 'setStrings', about: 'The blend of the two pickups: the neck\'s is warm and full, the bridge\'s thin and bright.' });
const AGE = (def) => slider('age', 'Strings', ['new, bright', 'old, dull'], def,
  { on: 'setStrings', about: 'How old the strings are: new ones ring bright; old ones lose their highs up to 8 times as fast.' });

function stringSpec({ id, name, neck, open, controls }) {
  return {
    id, name, kind: 'strings', cpuOnly: true, prefer: 'cpu', cpuCost: 0.1, open, controls,
    maxFret: neck.frets, scale: neck.scale, stringNames: neck.strings, pickups: [neck.pickups.neck, neck.pickups.bridge],
    gestures: ['note', 'chord', 'bend'],
    noteName, hz,
  };
}

export const bass = stringSpec({
  id: 'bass', name: 'Bass', neck: BASS_NECK, open: [28, 33, 38, 43],
  controls: [
    choice('hand', 'Plucking', [['finger', 'Fingers'], ['pick', 'Pick'], ['thumb', 'Thumb, muted'], ['slap', 'Slap and pop']], 'finger',
      { on: 'next', about: 'How the strings are played: fingers, round; a pick, brighter, every note rattling a little on the frets; the thumb with the palm resting by the bridge, short and dark; slap and pop, the thumb hitting the low strings and a finger snapping the high ones onto the frets.' }),
    LEGATO,
    slider('where', 'Plucking spot', ['over the neck', 'by the bridge'], 0.73,
      { on: 'next', about: 'Where the string is plucked: 20 cm from the bridge (over the neck pickup), warm and round, to 4 cm, thin and bright.' }),
    ACTION_CONTROL(0.34),
    PICKUPS(0.67),
    AGE(0.25),
    slider('tone', 'Tone', ['dark', 'bright'], 0.3, { on: 'setAmp', about: 'The amp\'s treble: dark and thumpy, to bright, with the strings\' zing.' }),
    slider('drive', 'Amp', ['clean', 'driven'], 0.15, { on: 'setAmp', about: 'How hard the amp is driven: clean, to a growl that thickens loud notes.' }),
  ],
});

export const guitar = stringSpec({
  id: 'guitar', name: 'Guitar', neck: GUITAR_NECK, open: [40, 45, 50, 55, 59, 64],
  controls: [
    choice('hand', 'Plucking', [['pick', 'Pick'], ['finger', 'Fingers']], 'pick',
      { on: 'next', about: 'How the strings are played: a pick, bright, every note rattling a little on the frets; fingers, softer and rounder.' }),
    LEGATO,
    slider('palm', 'Palm mute', ['open', 'chugging'], 0,
      { on: 'next', about: 'The picking hand\'s palm resting on the strings by the bridge: 0 rings open; more is shorter and thicker, the metal chug.' }),
    ACTION_CONTROL(0.25),
    slider('where', 'Picking spot', ['over the neck', 'by the bridge'], 0.46,
      { on: 'next', about: 'Where the string is picked: 16 cm from the bridge (over the neck pickup), warm, to 3 cm, thin and bright.' }),
    PICKUPS(0.69),
    slider('drive', 'Gain', ['clean', 'high gain'], 0.25, { on: 'setAmp', about: 'How hard the amp is driven: clean, crunch, to high-gain distortion.' }),
    slider('mid', 'Mids', ['scooped', 'pushed'], 0.5, { on: 'setAmp', about: 'The amp\'s middle: scooped is hollow, pushed cuts through a mix.' }),
    slider('tone', 'Treble', ['dark', 'bright'], 0.55, { on: 'setAmp', about: 'The amp\'s treble: dark and warm, to bright and cutting.' }),
    AGE(0.2),
  ],
});

/** Chord shapes for the guitar, low E to high e (null: not played). The sevenths and ninths are funk's usual shapes: the
 * top four strings of a barre at the 5th fret, and the ninth on five strings. */
export const CHORDS = {
  E5: [0, 2, 2, null, null, null], G5: [3, 5, 5, null, null, null], A5: [null, 0, 2, 2, null, null],
  C5: [null, 3, 5, 5, null, null], D5: [null, 5, 7, 7, null, null], F5: [1, 3, 3, null, null, null],
  Em: [0, 2, 2, 0, 0, 0], G: [3, 2, 0, 0, 0, 3], C: [null, 3, 2, 0, 1, 0], D: [null, null, 0, 2, 3, 2], Am: [null, 0, 2, 2, 1, 0],
  A7: [null, null, 5, 6, 5, 5], Am7: [null, null, 5, 5, 5, 5],
  D9: [null, 5, 4, 5, 5, 5], E9: [null, 7, 6, 7, 7, 7], A9: [null, 12, 11, 12, 12, 12],
};
