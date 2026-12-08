import { slider, choice } from './controls.js';
import { BASS_DEFAULTS, GUITAR_DEFAULTS, fretLength, pointStiffness } from '../strings/model.js';

/**
 * String instruments: the electric bass and the electric guitar, their strings as modes (src/strings), plucked,
 * fretted and damped by the hands, heard through magnetic pickups and an amp (src/strings/amp.js). Played by
 * notes: a note picks a string and a fret (near where the fretting hand already is, on a string not already
 * holding a note), and the hands do what a player's do: the fretting finger stops the string, the plucking finger
 * (or pick) pulls it and lets go, and lifting the finger damps it. The guitar also strums chords.
 */

const NAMES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
const noteName = (p) => `${NAMES[p % 12]}${Math.floor(p / 12) - 1}`;
const hz = (p) => 440 * 2 ** ((p - 69) / 12);

/** How each plucking style holds the string: width (m), angle from the vertical, how long it pulls (s), force cap (N). */
const HANDS = {
  finger: { width: 0.012, angle: 1.25, time: 0.012, cap: 12 },
  pick: { width: 0.002, angle: 0.8, time: 0.003, cap: 14 },
  thumb: { width: 0.02, angle: 0.45, time: 0.02, cap: 12, palm: 7 },   // the palm resting on the strings at the bridge
};

function stringSpec({ id, name, def, open, prefer, controls, outGain, inGain, ampKind, hand, spot, disp, where }) {
  return {
    id, name, kind: 'strings', prefer, def, open, ampKind, outGain,
    maxFret: def.frets, scale: def.scale, stringNames: def.strings.map((s) => s.name),
    gestures: ['note', 'chord'],
    controls,
    /** The string tables' options from the controls: the pickup blend, the strings' age (more high loss). */
    tables: (ui) => ({ pickup: ui.pickup ?? 0.4, age: 1 + 7 * (ui.age ?? 0.25) ** 1.5 }),
    amp: (ui) => ({ kind: ampKind, tone: ui.tone ?? 0.6, drive: ui.drive ?? 0.15, mid: ui.mid ?? 0.5, inGain }),
    /**
     * A note's string and fret: the strings that can play it (fret 0..maxFret), not one holding another note, the
     * one nearest the hand's position (the last fret played), preferring open strings a little and the string just
     * played less.
     */
    place(pitch, hand = 3, last = -1, busy = []) {
      let best = null;
      open.forEach((o, s) => {
        const fret = pitch - o;
        if (fret < 0 || fret > def.frets || busy[s]) return;
        const cost = Math.abs(fret - hand) - (fret === 0 ? 1.5 : 0) + (s === last ? 0.3 : 0);
        if (!best || cost < best.cost) best = { s, fret, cost };
      });
      return best;
    },
    /** How the hand plucks string s at its fret, at velocity vel (0..1): the engine's pluck. */
    pluckHow(ui, s, fret, vel) {
      const H = HANDS[ui.hand ?? hand] ?? HANDS.finger, L = fretLength(fret, def.scale);
      const x = where(ui.where ?? spot);
      // the force for a displacement that grows with velocity (a ghost note .. dug in), whatever the string
      const d = disp[0] + (disp[1] - disp[0]) * vel * vel, k = pointStiffness(def, s, L, x);
      return { x, width: H.width, angle: H.angle, time: H.time * (1.3 - 0.5 * vel), force: Math.min(H.cap, k * d) };
    },
    /** Damping (1/s) on a string while a note rings (the palm, if muting), and once it is let go. */
    holdDamp: (ui) => (HANDS[ui.hand ?? hand]?.palm ?? 0) + 30 * (ui.palm ?? 0) ** 1.5,
    releaseDamp: (fret) => (fret > 0 ? 35 : 18),               // a lifted finger damps hard; an open string is muted by another
    noteName, hz,
  };
}

export const bass = stringSpec({
  id: 'bass', name: 'Bass', def: BASS_DEFAULTS, open: [28, 33, 38, 43], prefer: 'cpu', ampKind: 'bass',
  outGain: 0.5, inGain: 1, hand: 'finger', spot: 0.45,
  where: (w) => 0.2 - 0.16 * w,                    // 20 cm (over the neck pickup) .. 4 cm from the bridge
  disp: [3e-4, 3e-3],                              // ~0.3 mm (ghost) .. 3 mm (dug in)
  controls: [
    choice('hand', 'Plucking', [['finger', 'Fingers'], ['pick', 'Pick'], ['thumb', 'Thumb, palm muted']], 'finger', { on: 'next' }),
    slider('where', 'Plucking spot', ['over the neck', 'by the bridge'], 0.45, { on: 'next' }),
    slider('pickup', 'Pickups', ['neck', 'bridge'], 0.4, { on: 'setStrings' }),
    slider('age', 'Strings', ['new, bright', 'old, dull'], 0.25, { on: 'setStrings' }),
    slider('tone', 'Tone', ['dark', 'bright'], 0.6, { on: 'setAmp' }),
    slider('drive', 'Amp', ['clean', 'driven'], 0.15, { on: 'setAmp' }),
  ],
});

export const guitar = stringSpec({
  id: 'guitar', name: 'Guitar', def: GUITAR_DEFAULTS, open: [40, 45, 50, 55, 59, 64], prefer: 'cpu', ampKind: 'guitar',
  outGain: 0.35, inGain: 0.06, hand: 'pick', spot: 0.5,
  where: (w) => 0.16 - 0.13 * w,                   // 16 cm (over the neck pickup) .. 3 cm from the bridge
  disp: [2e-4, 2e-3],
  controls: [
    choice('hand', 'Plucking', [['pick', 'Pick'], ['finger', 'Fingers']], 'pick', { on: 'next' }),
    slider('palm', 'Palm mute', ['open', 'chugging'], 0, { on: 'next' }),
    slider('where', 'Picking spot', ['over the neck', 'by the bridge'], 0.5, { on: 'next' }),
    slider('pickup', 'Pickups', ['neck', 'bridge'], 0.75, { on: 'setStrings' }),
    slider('drive', 'Gain', ['clean', 'high gain'], 0.55, { on: 'setAmp' }),
    slider('mid', 'Mids', ['scooped', 'pushed'], 0.5, { on: 'setAmp' }),
    slider('tone', 'Treble', ['dark', 'bright'], 0.55, { on: 'setAmp' }),
    slider('age', 'Strings', ['new, bright', 'old, dull'], 0.2, { on: 'setStrings' }),
  ],
});

/** Chord shapes for the guitar, low E to high e (null: not played). */
export const CHORDS = {
  E5: [0, 2, 2, null, null, null], G5: [3, 5, 5, null, null, null], A5: [null, 0, 2, 2, null, null],
  C5: [null, 3, 5, 5, null, null], D5: [null, 5, 7, 7, null, null], F5: [1, 3, 3, null, null, null],
  Em: [0, 2, 2, 0, 0, 0], G: [3, 2, 0, 0, 0, 3], C: [null, 3, 2, 0, 1, 0], D: [null, null, 0, 2, 3, 2], Am: [null, 0, 2, 2, 1, 0],
};
