import { test } from 'node:test';
import assert from 'node:assert/strict';
import { VOICES } from '../../src/core/voices.js';
import { SIM_VOICES } from '../../src/cpu/sim.js';
import { bass, guitar, CHORDS } from '../../src/instruments/strings.js';
import { wasmInstance } from './helpers.js';

// What a string voice's hands do for notes, chords and bends (src/core/voices.js StringBase), recorded instead of
// sent to an engine; and the CPU voice's timing of what it is sent (src/cpu/sim.js)
const StringBase = Object.getPrototypeOf(VOICES.strings.cpu);
class Rec extends StringBase {
  constructor(spec, ui = {}) {
    super('r', spec, { changed() {}, audio: { post() {} } });
    this.log = []; this.start({ simRate: 48000, ...ui });
  }
  sendNote(at, s, fret, how, hold, later = 0) { this.log.push({ t: 'note', s, fret, pluck: !!how, later }); }
  sendOff(at, s, damp) { this.log.push({ t: 'off', s, damp }); }
  sendBend(at, s, semis, vib) { this.log.push({ t: 'bend', s, semis, vib }); }
  take() { const l = this.log; this.log = []; return l; }
}
const E1 = 28;

test('voice: a note is placed near the hand, plucked; letting go damps its string', () => {
  const v = new Rec(bass);
  v.noteOn({ pitch: E1 + 5 });                     // A1: open A string, or E at 5
  const [n] = v.take();
  assert.equal(n.t, 'note'); assert.ok(n.pluck);
  assert.equal(bass.open[n.s] + n.fret, E1 + 5);
  v.noteOff({ pitch: E1 + 5 });
  assert.deepEqual(v.take(), [{ t: 'off', s: n.s, damp: bass.releaseDamp(n.fret) }]);
  v.noteOff({ pitch: E1 + 5 });                    // again: nothing
  assert.deepEqual(v.take(), []);
});

test('voice: a note while one rings within reach is legato: a hammer-on, then a pull-off back on release', () => {
  const v = new Rec(bass);
  v.noteOn({ pitch: E1 + 3, s: 0, fret: 3 }); v.take();
  v.noteOn({ pitch: E1 + 5 });                     // on the same string, two frets up: hammered, not plucked
  assert.deepEqual(v.take(), [{ t: 'note', s: 0, fret: 5, pluck: false, later: 0 }]);
  v.noteOff({ pitch: E1 + 5 });                    // back to the note still held: a pull-off (a little pluck)
  assert.deepEqual(v.take(), [{ t: 'note', s: 0, fret: 3, pluck: true, later: 0 }]);
  v.noteOff({ pitch: E1 + 3 });
  assert.equal(v.take()[0].t, 'off');
});

test('voice: legato as slides goes a fret at a time, in order, ending on the note', () => {
  const v = new Rec(bass, { legato: 'slide' });
  v.noteOn({ pitch: E1 + 3, s: 0, fret: 3 }); v.take();
  v.noteOn({ pitch: E1 + 7 });
  const l = v.take();
  assert.deepEqual(l.map((e) => e.fret), [4, 5, 6, 7]);
  assert.ok(l.every((e) => !e.pluck && e.s === 0));
  assert.ok(l.every((e, i) => i === 0 || e.later > l[i - 1].later));
});

test('voice: a chord strums the strings low to high (or up), mutes the others, and lets go of them all', () => {
  const v = new Rec(guitar);
  v.noteOn({ pitch: 40 + 12 + 5, s: 5, fret: 5 }); v.take();   // something ringing on the high e
  v.chordStrum({ frets: CHORDS.A5, vel: 0.85, name: 'A5' });
  const l = v.take();
  assert.deepEqual(l.filter((e) => e.t === 'off').map((e) => e.s), [5], 'the high e, not in the chord, is muted');
  const notes = l.filter((e) => e.t === 'note');
  assert.deepEqual(notes.map((e) => e.s), [1, 2, 3]);
  assert.deepEqual(notes.map((e) => e.fret), [0, 2, 2]);
  assert.ok(notes[0].later < notes[1].later && notes[1].later < notes[2].later, 'a strum, not a block');
  v.chordStrum({ frets: CHORDS.A5, up: true }); assert.deepEqual(v.take().filter((e) => e.t === 'note').map((e) => e.s), [3, 2, 1]);
  v.chordOff({});
  assert.deepEqual(v.take().map((e) => e.s).sort(), [1, 2, 3]);
});

test('voice: a bend goes to the strings ringing; a note played after it on another string is bent too', () => {
  const v = new Rec(guitar);
  v.noteOn({ pitch: 55 + 7, s: 3, fret: 7 }); v.take();
  v.bendTo({ semis: 2, vib: 0.3 });
  assert.deepEqual(v.take(), [{ t: 'bend', s: 3, semis: 2, vib: 0.3 }]);
  v.noteOn({ pitch: 59 + 8, s: 4, fret: 8 });
  assert.deepEqual(v.take().map((e) => e.t), ['bend', 'note'], 'the new string takes the bend before it is plucked');
  v.bendTo({ semis: 0 });
  assert.deepEqual(v.take().map((e) => e.s).sort(), [3, 4]);
});

test('cpu voice: a note sent for a time ahead sounds from that sample, not before', () => {
  const now = { t: 0 }, host = { rate: 48000, now: () => now.t }, posts = [];
  const tables = bass.tables({}), amp = { kind: bass.ampKind, ...bass.amp({}) };
  const v = new SIM_VOICES.strings('b', (m) => posts.push(m), wasmInstance(), { fs: 48000, inst: 'bass', tables, amp, gain: bass.outGain }, host);
  v.onMessage({ t: 'note', at: 0.05, s: 0, fret: 0, how: bass.pluckHow({}, 0, 0, 0.8), hold: 0 });
  const out = new Float32Array(128 * 38);
  for (let i = 0; i < out.length; i += 128) { const b = new Float32Array(128); v.mixInto(b, 128); out.set(b, i); now.t += 128 / 48000; }
  const first = out.findIndex((x) => Math.abs(x) > 1e-4);
  // the note at 50 ms; the converter's delay is a few samples (the same rate: none)
  assert.ok(first >= 2400 && first < 2400 + 64, `first sound at sample ${first}`);
});
