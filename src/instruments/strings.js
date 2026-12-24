import { slider, choice } from './controls.js';
import { BASS_DEFAULTS, GUITAR_DEFAULTS, fretLength, pointStiffness } from '../strings/model.js';
import { pow } from '../engine/math.js';   // portable: the C++ runtime computes the same (runtime/src/instruments.cpp)

/**
 * String instruments: the electric bass and the electric guitar, their strings as modes (src/strings), plucked,
 * fretted and damped by the hands, heard through magnetic pickups and an amp (src/dsp). Played by
 * notes: a note picks a string and a fret (near where the fretting hand already is, on a string not already
 * holding a note), and the hands do what a player's do: the fretting finger stops the string, the plucking finger
 * (or pick) pulls it and lets go, and lifting the finger damps it. The guitar also strums chords.
 */

const NAMES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
const noteName = (p) => `${NAMES[p % 12]}${Math.floor(p / 12) - 1}`;
const hz = (p) => 440 * 2 ** ((p - 69) / 12);

/** How each plucking style holds the string: width (m), angle from the vertical, how long it pulls (s), force cap (N),
 * how long the string takes to slip off it (s). The fingers' and the pick's fitted to recordings (docs/instruments.md). */
export const HANDS = {
  finger: { width: 0.024, angle: 0.61, time: 0.018, cap: 14, slip: 2.46e-3 },
  pick: { width: 0.0031, angle: 1.39, time: 0.0085, cap: 14, slip: 2.65e-5 },   // mostly along the body: pushed at the frets, every note rattles
  thumb: { width: 0.02, angle: 0.45, time: 0.02, cap: 12, slip: 2.46e-3, palm: 7 },   // the palm resting on the strings at the bridge
  // slap: the thumb strikes the low strings down onto the frets over the end of the neck; pop: a finger hooks a
  // high string up and lets it snap back onto them. Both hard and short, so the string rattles on the frets.
  slap: { width: 0.018, angle: Math.PI, time: 0.0012, cap: 40, slip: 0, at: 0.27, disp: 6e-3 },
  pop: { width: 0.01, angle: 0, time: 0.004, cap: 30, slip: 0, at: 0.22, disp: 5e-3 },
};
const ACTION = (a) => (0.5 + 2.2 * a) * 1e-3;     // the action control: 0.5 mm (rattles) .. 2.7 mm (clean) at the 12th fret

// controls both string instruments have
const LEGATO = choice('legato', 'Legato', [['hammer', 'Hammer-on'], ['slide', 'Slide']], 'hammer',
  { on: 'next', about: 'How a note played while another rings on the same string gets there: a hammer-on or pull-off, or a slide along the neck.' });
const ACTION_CONTROL = (def) => slider('action', 'Action', ['low, buzzy', 'high, clean'], def,
  { on: 'setStrings', about: 'How high the strings sit over the frets: 0.5 mm at the 12th fret, rattling against them, to 2.7 mm, clean.' });
const PICKUPS = (def) => slider('pickup', 'Pickups', ['neck', 'bridge'], def,
  { on: 'setStrings', about: 'The blend of the two pickups: the neck\'s is warm and full, the bridge\'s thin and bright.' });
const AGE = (def) => slider('age', 'Strings', ['new, bright', 'old, dull'], def,
  { on: 'setStrings', about: 'How old the strings are: new ones ring bright; old ones lose their highs up to 8 times as fast.' });

function stringSpec({ id, name, def, open, prefer, cpuCost, controls, outGain, inGain, ampKind, hand, spot, disp, where, pickup, action, tone, age }) {
  return {
    id, name, kind: 'strings', prefer, cpuCost, def, open, ampKind, outGain,
    maxFret: def.frets, scale: def.scale, stringNames: def.strings.map((s) => s.name),
    gestures: ['note', 'chord', 'bend'],
    controls,
    /** The string tables' options from the controls: the pickup blend, the strings' age (more high loss; 1, the fitted strings', at its default). */
    tables: (ui) => ({ pickup: ui.pickup ?? pickup, age: pow(8, (ui.age ?? age) - age), action: ACTION(ui.action ?? action) }),
    amp: (ui) => ({ kind: ampKind, tone: ui.tone ?? tone, drive: ui.drive ?? 0.15, mid: ui.mid ?? 0.5, inGain }),
    /**
     * A note's string and fret: the strings that can play it (fret 0..maxFret), not one holding another note, the
     * one nearest the hand's position (the last fret played), preferring open strings a little and the string just
     * played less.
     */
    place(pitch, hand = 3, last = -1, busy = [], legato = -1) {
      let best = null;
      open.forEach((o, s) => {
        const fret = pitch - o;
        if (fret < 0 || fret > def.frets || (busy[s] && s !== legato)) return;
        // legato: the string already ringing, if the note is within reach on it
        const cost = Math.abs(fret - hand) - (fret === 0 ? 1.5 : 0) + (s === last ? 0.3 : 0) - (s === legato && Math.abs(fret - hand) <= 7 ? 20 : 0);
        if (!best || cost < best.cost) best = { s, fret, cost };
      });
      return best;
    },
    /** How the hand plucks string s at its fret, at velocity vel (0..1): the engine's pluck. */
    pluckHow(ui, s, fret, vel) {
      let style = ui.hand ?? hand;
      if (style === 'slap') style = s < def.strings.length / 2 ? 'slap' : 'pop';   // thumb on the low strings, pop the high
      const H = HANDS[style] ?? HANDS.finger, L = fretLength(fret, def.scale);
      const x = Math.min(H.at ?? where(ui.where ?? spot), 0.8 * L);
      // the force for a displacement that grows with velocity (a ghost note .. dug in), whatever the string
      const d = H.disp ? H.disp * (0.3 + 0.7 * vel) : disp[0] + (disp[1] - disp[0]) * vel * vel, k = pointStiffness(def, s, L, x);
      return { x, width: H.width, angle: H.angle, time: H.time * (1.3 - 0.5 * vel), force: Math.min(H.cap, k * d), slip: H.slip };
    },
    /** Damping (1/s) on a string while a note rings (the palm, if muting), and once it is let go. */
    holdDamp: (ui) => (HANDS[ui.hand ?? hand]?.palm ?? 0) + 30 * pow(ui.palm ?? 0, 1.5),
    /** Legato (a note while another rings on the string): 'hammer' (hammer-on, pull-off) or 'slide'. */
    legato: (ui) => ui.legato ?? 'hammer',
    /** A pull-off plucks a little as the finger leaves the string. */
    pullHow(ui, s, fret) { return { ...this.pluckHow(ui, s, fret, 0.35), angle: 0.3 }; },
    releaseDamp: (fret) => (fret > 0 ? 35 : 18),               // a lifted finger damps hard; an open string is muted by another
    noteName, hz,
  };
}

export const bass = stringSpec({
  id: 'bass', name: 'Bass', def: BASS_DEFAULTS, open: [28, 33, 38, 43], prefer: 'cpu', cpuCost: 0.1, ampKind: 'bass',
  outGain: 0.5, inGain: 4.4, hand: 'finger', spot: 0.74, pickup: 0.66, action: 0.38, tone: 0.3, age: 0.25,
  where: (w) => 0.2 - 0.16 * w,                    // 20 cm (over the neck pickup) .. 4 cm from the bridge
  disp: [3e-4, 3e-3],                              // ~0.3 mm (ghost) .. 3 mm (dug in)
  controls: [
    choice('hand', 'Plucking', [['finger', 'Fingers'], ['pick', 'Pick'], ['thumb', 'Thumb, muted'], ['slap', 'Slap and pop']], 'finger',
      { on: 'next', about: 'How the strings are played: fingers, round; a pick, brighter, every note rattling a little on the frets; the thumb with the palm resting by the bridge, short and dark; slap and pop, the thumb hitting the low strings and a finger snapping the high ones onto the frets.' }),
    LEGATO,
    slider('where', 'Plucking spot', ['over the neck', 'by the bridge'], 0.74,
      { on: 'next', about: 'Where the string is plucked: 20 cm from the bridge (over the neck pickup), warm and round, to 4 cm, thin and bright.' }),
    ACTION_CONTROL(0.38),
    PICKUPS(0.66),
    AGE(0.25),
    slider('tone', 'Tone', ['dark', 'bright'], 0.3, { on: 'setAmp', about: 'The amp\'s treble: dark and thumpy, to bright, with the strings\' zing.' }),
    slider('drive', 'Amp', ['clean', 'driven'], 0.15, { on: 'setAmp', about: 'How hard the amp is driven: clean, to a growl that thickens loud notes.' }),
  ],
});

export const guitar = stringSpec({
  id: 'guitar', name: 'Guitar', def: GUITAR_DEFAULTS, open: [40, 45, 50, 55, 59, 64], prefer: 'cpu', cpuCost: 0.1, ampKind: 'guitar',
  outGain: 0.28, inGain: 0.05, hand: 'pick', spot: 0.46, pickup: 0.69, action: 0.25, tone: 0.55, age: 0.2,
  where: (w) => 0.16 - 0.13 * w,                   // 16 cm (over the neck pickup) .. 3 cm from the bridge
  disp: [2e-4, 4.5e-3],                            // 0.2 mm .. 4.5 mm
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
