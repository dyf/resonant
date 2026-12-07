/**
 * The kit: its pieces, each an instrument (src/instruments) with settings of its own. Two pieces can share an
 * instrument (the crash and the ride are both the cymbal, at different sizes, thicknesses and wash).
 *
 *   inst     the instrument it is
 *   name     as the page names it
 *   preset   its settings over the instrument's control defaults
 *   mic      where its microphone starts (instrument units)
 *   gain, pan  its place in the mix (pan -1 left ... 1 right, as the drummer hears it)
 *   key      the computer key that plays it, if any; at: where that stroke lands (instrument units)
 *   gm       General MIDI notes that play it: note -> [where (null: at), velocity scale]
 */
export const PIECES = {
  kick: {
    inst: 'kick', name: 'Kick', mic: [0.18, 0], gain: 1, pan: 0, key: 'KeyJ', at: [0.11, 0],   // the beater a little off centre
    gm: { 35: [null, 1], 36: [null, 1] },
  },
  snare: {
    inst: 'snare', name: 'Snare', mic: [0.35, 0.5], gain: 0.9, pan: -0.1, key: 'KeyK', at: [0.2, 0.15],
    gm: {
      37: [[0.88, 0.2], 0.4],                                // side stick: a light hit near the rim
      38: [null, 1], 40: [[0.6, 0.3], 1],                    // snare, rim shot
    },
  },
  hihat: {
    inst: 'hihat', name: 'Hi-hat', mic: [-0.86, -0.1], gain: 0.8, pan: -0.45, key: 'KeyL', at: [-0.72, 0.05],
    gm: { 42: [null, 1], 46: [null, 1], 22: [null, 1], 26: [null, 1] },   // closed, open; Roland's edge notes
  },
  tom1: {
    inst: 'tom', name: 'Tom 1', preset: { size: 10, tension: 0.5 }, gain: 0.85, pan: -0.2, key: 'KeyU',
    gm: { 50: [null, 1], 48: [null, 1] },                    // high tom, hi-mid tom
  },
  tom2: {
    inst: 'tom', name: 'Tom 2', preset: { size: 12, tension: 0.45 }, gain: 0.85, pan: 0.1, key: 'KeyI',
    gm: { 47: [null, 1], 45: [null, 1] },                    // low-mid tom, low tom
  },
  floor: {
    inst: 'tom', name: 'Floor', preset: { size: 16, tension: 0.4 }, gain: 0.9, pan: 0.35, key: 'KeyO',
    gm: { 43: [null, 1], 41: [null, 1] },                    // high floor tom, low floor tom
  },
  crash: {
    inst: 'cymbal', name: 'Crash', preset: { size: 17, tension: 0.3, wash: 0.75, damp: 0.3 },
    mic: [0.55, -0.3], gain: 0.8, pan: -0.25, key: 'Semicolon', at: [0.75, -0.1],
    gm: { 49: [null, 1], 57: [null, 1], 52: [null, 1], 55: [[0.7, 0.1], 0.8] },   // crash 1 and 2, china, splash
  },
  ride: {
    inst: 'cymbal', name: 'Ride', preset: { size: 21, tension: 0.7, wash: 0.25, damp: 0.25, hard: 0.8 },
    mic: [0.5, 0.35], gain: 0.75, pan: 0.5, key: 'Quote', at: [0.5, 0.1],
    gm: { 51: [[0.5, 0.1], 0.85], 59: [[0.5, 0.1], 0.85], 53: [[0.12, 0.05], 0.9] },   // ride, ride 2, bell
  },
  drum: {   // the shaped drum: no key, no notes: for playing with on its own
    inst: 'drum', name: 'Drum', mic: [0.3, -0.15], gain: 0.9, pan: 0,
  },
};
/** The hi-hat pedal note: a chick, not a stroke. */
export const PEDAL_NOTE = 44;

/** General MIDI note -> [piece, where, velocity scale]. */
export function gmMap(pieces = PIECES) {
  const m = new Map();
  for (const [id, p] of Object.entries(pieces)) for (const [n, [where, scale]] of Object.entries(p.gm ?? {})) m.set(+n, [id, where, scale]);
  return m;
}
/** The key hint: which key plays what. */
export const keyName = (code) => ({ Semicolon: ';', Quote: "'" })[code] ?? code.replace(/^Key/, '');
