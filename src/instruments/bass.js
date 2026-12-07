import { slider, choice } from './controls.js';
import { BASS_DEFAULTS, SCALE, fretLength, pointStiffness } from '../bass/model.js';

/**
 * Electric bass: four strings as modes (src/bass), plucked, fretted and damped by the hands, heard through two
 * magnetic pickups and an amp (src/bass/amp.js). Played by notes: a note picks a string and a fret (near where
 * the hand already is), and the hands do what a bassist's do: the fretting finger stops the string, the plucking
 * finger (or pick) pulls it and lets go, and lifting the finger damps it.
 */
export const OPEN = [28, 33, 38, 43];               // MIDI notes of the open strings: E1 A1 D2 G2
export const MAX_FRET = 20;

/** How each plucking style holds the string: width (m), angle from the vertical, how long it pulls (s), force (N). */
const HANDS = {
  finger: { width: 0.012, angle: 1.25, time: 0.012, force: [0.6, 6] },
  pick: { width: 0.002, angle: 0.8, time: 0.003, force: [0.8, 7] },
  thumb: { width: 0.02, angle: 0.45, time: 0.02, force: [0.8, 6], palm: 7 },   // the palm resting on the strings at the bridge
};

export const bass = {
  id: 'bass',
  name: 'Bass',
  kind: 'bass',
  prefer: 'cpu',            // four strings of modes run at ~20x real time on a CPU thread
  gestures: ['note'],
  controls: [
    choice('hand', 'Plucking', [['finger', 'Fingers'], ['pick', 'Pick'], ['thumb', 'Thumb, palm muted']], 'finger', { on: 'next' }),
    slider('where', 'Plucking spot', ['over the neck', 'by the bridge'], 0.45, { on: 'next' }),
    slider('pickup', 'Pickups', ['neck', 'bridge'], 0.4, { on: 'setStrings' }),
    slider('age', 'Strings', ['new, bright', 'old, dull'], 0.25, { on: 'setStrings' }),
    slider('tone', 'Tone', ['dark', 'bright'], 0.6, { on: 'setAmp' }),
    slider('drive', 'Amp', ['clean', 'driven'], 0.15, { on: 'setAmp' }),
  ],
  outGain: 0.5,
  noPitch: ['', ''],

  /** The string tables' options from the controls: the pickup blend, the strings' age (more high loss). */
  tables: (ui) => ({ pickup: ui.pickup ?? 0.4, age: 1 + 7 * (ui.age ?? 0.25) ** 1.5 }),
  amp: (ui) => ({ tone: ui.tone ?? 0.6, drive: ui.drive ?? 0.15 }),

  /**
   * A note's string and fret: the strings that can play it (fret 0..MAX_FRET), the one nearest the hand's
   * position (the last fret played), preferring open strings a little and the string just played less.
   */
  place(pitch, hand = 3, last = -1) {
    let best = null;
    OPEN.forEach((o, s) => {
      const fret = pitch - o;
      if (fret < 0 || fret > MAX_FRET) return;
      const cost = Math.abs(fret - hand) - (fret === 0 ? 1.5 : 0) + (s === last ? 0.3 : 0);
      if (!best || cost < best.cost) best = { s, fret, cost };
    });
    return best;
  },
  /** How the hand plucks string s at its fret, at velocity vel (0..1): the engine's pluck. */
  pluckHow(ui, s, fret, vel) {
    const H = HANDS[ui.hand] ?? HANDS.finger, L = fretLength(fret);
    const x = 0.2 - 0.16 * (ui.where ?? 0.45);                  // 20 cm (over the neck pickup) .. 4 cm from the bridge
    // the force for a displacement that grows with velocity: ~0.3 mm (ghost) .. 3 mm (dug in), whatever the string
    const disp = 3e-4 + 2.7e-3 * vel * vel, k = pointStiffness(BASS_DEFAULTS, s, L, x);
    const force = Math.min(H.force[1] * 2, k * disp);
    return { x, width: H.width, angle: H.angle, time: H.time * (1.3 - 0.5 * vel), force };
  },
  /** Damping (1/s) on a string: while a note rings (the palm, if muting), and once it is let go. */
  holdDamp: (ui) => HANDS[ui.hand]?.palm ?? 0,
  releaseDamp: (fret) => (fret > 0 ? 35 : 18),               // a lifted finger damps hard; an open string is muted by another
  noteName(pitch) { return `${['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'][pitch % 12]}${Math.floor(pitch / 12) - 1}`; },
  hz: (pitch) => 440 * 2 ** ((pitch - 69) / 12),
  scale: SCALE,
};
