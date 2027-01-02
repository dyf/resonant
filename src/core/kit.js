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
 *   spots    places on it a player aims for, by the names the notation has for them (docs/notation.md)
 *   gm       General MIDI notes that play it: note -> [where (null: at), velocity scale, gesture (strike)]
 *   cc       MIDI controllers that move it: controller -> gesture (the hi-hat's pedal on controller 4)
 */
export const PIECES = {
  kick: {
    inst: 'kick', name: 'Kick', mic: [0.18, 0], gain: 1, pan: 0, key: 'KeyJ', at: [0.02, 0],   // the beater a little off centre
    gm: { 35: [null, 1], 36: [null, 1] },
  },
  snare: {
    inst: 'snare', name: 'Snare', mic: [0.35, 0.5], gain: 1.62, pan: -0.1, key: 'KeyK', at: [0.2112, 0.1584],
    spots: { side: [0.88, 0.2], rim: [0.6, 0.3] },             // a side stick's, a rim shot's
    gm: {
      37: [[0.88, 0.2], 0.4],                                // side stick: a light hit near the rim
      38: [null, 1], 40: [[0.6, 0.3], 1],                    // snare, rim shot
    },
  },
  hihat: {
    inst: 'hihat', name: 'Hi-hat', mic: [-0.2939, -0.2152], gain: 1.0, pan: -0.45, key: 'KeyL', at: [-0.830, 0],   // struck and heard as the recorded one
    gm: { 42: [null, 1], 46: [null, 1], 22: [null, 1], 26: [null, 1], 44: [null, 1, 'foot'] },   // closed, open, Roland's edge notes; the pedal
    cc: { 4: 'pedal' },                                    // the foot controller: the pedal's position
  },
  tom1: {
    inst: 'tom', name: 'Tom 1', preset: { size: 10, tension: 0.35 }, gain: 1.05, pan: -0.2, key: 'KeyU',
    gm: { 50: [null, 1], 48: [null, 1] },                    // high tom, hi-mid tom
  },
  tom2: {
    inst: 'tom', name: 'Tom 2', preset: { size: 12, tension: 0.35 }, gain: 1.05, pan: 0.1, key: 'KeyI',
    gm: { 47: [null, 1], 45: [null, 1] },                    // low-mid tom, low tom
  },
  floor: {
    inst: 'tom', name: 'Floor', preset: { size: 16, tension: 0.25 }, gain: 1.15, pan: 0.35, key: 'KeyO',
    gm: { 43: [null, 1], 41: [null, 1] },                    // high floor tom, low floor tom
  },
  crash: {
    inst: 'cymbal', name: 'Crash', preset: { shape: 'crash', size: 17, tension: 0.2742 },   // 0.73 mm of bronze
    mic: [0.7656, 0.2021], gain: 0.99, pan: -0.25, key: 'Semicolon', at: [-0.921, 0],   // struck and heard as the recorded one
    gm: { 49: [null, 1], 57: [null, 1], 52: [null, 1], 55: [[0.7, 0.1], 0.8] },   // crash 1 and 2, china, splash
  },
  ride: {
    inst: 'cymbal', name: 'Ride', preset: { shape: 'ride', size: 21, tension: 0.856 },   // 1.64 mm
    // (its gain: heard well under the snare. Its click is far taller than the rest of it, so it sounds louder than its energy says)
    mic: [0.6706, 0.9996], gain: 0.45, pan: 0.5, key: 'Quote', at: [-0.481, 0], spots: { bell: [0.12, 0.05] },
    gm: { 51: [null, 0.85], 59: [null, 0.85], 53: [[0.12, 0.05], 0.9] },   // ride, ride 2, bell
  },
  drum: {   // the shaped drum: no key, no notes: for playing with on its own
    inst: 'drum', name: 'Drum', mic: [0.3, -0.15], gain: 0.9, pan: 0,
  },
  bass: {   // notes, not strokes: MIDI notes on any channel but the drums' (10) and the guitar's (2), and BASS_KEYS
    inst: 'bass', name: 'Bass', gain: 0.8, pan: 0, melodic: 'rest',
  },
  guitar: {   // notes on MIDI channel 2, and chords from the number row (src/app/chords.js)
    inst: 'guitar', name: 'Guitar', gain: 0.18, pan: 0.3, melodic: 1,
  },
  piano: {   // notes on MIDI channel 3
    inst: 'piano', name: 'Piano', gain: 0.75, pan: 0, melodic: 2,
  },
};
/** The bottom row of keys plays the bass: E minor pentatonic from low E, two octaves. */
export const BASS_KEYS = { KeyZ: 28, KeyX: 31, KeyC: 33, KeyV: 35, KeyB: 38, KeyN: 40, KeyM: 43, Comma: 45, Period: 47, Slash: 50 };
/**
 * MIDI to gestures: notes -> {piece, where, scale, gesture}; controllers -> {piece, gesture}; melodic: which piece
 * plays the notes on a channel other than the drums' (10): melodic(channel 0..15) -> piece or null; pedals: a piano's
 * three (controller -> which), on its channel.
 */
export function midiMap(pieces = PIECES) {
  const notes = new Map(), cc = new Map(), mel = Object.entries(pieces).filter(([, p]) => p.melodic != null);
  const byCh = new Map(mel.filter(([, p]) => typeof p.melodic === 'number').map(([id, p]) => [p.melodic, id])), rest = mel.find(([, p]) => p.melodic === 'rest')?.[0] ?? null;
  const melodic = (ch) => (ch === 9 ? null : byCh.get(ch) ?? rest);
  for (const [id, p] of Object.entries(pieces)) {
    for (const [n, [where, scale, gesture = 'strike']] of Object.entries(p.gm ?? {})) notes.set(+n, { piece: id, where, scale, gesture });
    for (const [c, gesture] of Object.entries(p.cc ?? {})) cc.set(+c, { piece: id, gesture });
  }
  const piano = Object.keys(pieces).find((id) => pieces[id].inst === 'piano') ?? null;
  return { notes, cc, melodic, piano, pedals: new Map([[64, 'sustain'], [66, 'sostenuto'], [67, 'soft']]) };
}
/** The key hint: which key plays what. */
export const keyName = (code) => ({ Semicolon: ';', Quote: "'" })[code] ?? code.replace(/^Key/, '');
