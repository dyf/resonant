/**
 * The session, its voices, the mix and the offline renderer (runtime/src/session.cpp) against src/core (docs/native.md,
 * step 3, module 9). Needs npm run runtime.
 *
 * Scores rendered by the JavaScript's Offline and by the C++ one, compared to the bit: the mix and every stem. The
 * scores play every piece and every gesture (strokes placed by the seeded scatter and by hand, presses, the hi-hat's
 * pedal and foot, notes with legato, slides and pull-offs, bends, chords down and up) and change settings mid-score
 * in each way a control can (new parameters, a rebuild with its modes cached or not, the pedal, a voice's setters,
 * the mic, the master, the sample rate). The C++ renders twice: its session beside the mix, and with every message
 * between them crossing the wire as bytes and back (resonant/wire.hpp), as between the page and the audio thread.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Offline, masterGainOf, panGainsOf } from './session-helpers.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const MOD = join(ROOT, 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

/** The C++ render of a score: { left, right, stems }; wire: its messages cross the wire to the mix and back. */
function native(score, rate, seed, wire = false) {
  const sp = rt.stringToNewUTF8(JSON.stringify(score));
  const o = rt._rs_offline_render(sp, rate, seed, 1, wire ? 1 : 0);
  rt._free(sp);
  try {
    const err = rt.UTF8ToString(rt._rs_rendered_error(o));
    if (err) throw new Error(err);
    const n = rt._rs_rendered_length(o), f32 = (p) => new Float32Array(rt.HEAPU8.buffer, p, n).slice();
    const stems = {};
    for (let i = 0; i < rt._rs_rendered_stems(o); i++) stems[rt.UTF8ToString(rt._rs_rendered_stem_name(o, i))] = f32(rt._rs_rendered_stem(o, i));
    return { left: f32(rt._rs_rendered_left(o)), right: f32(rt._rs_rendered_right(o)), stems };
  } finally { rt._rs_rendered_free(o); }
}
async function js(score, rate, seed) {
  const r = await Offline.create({ rate, seed });
  try { return await r.render(score, { stems: true }); } finally { r.close(); }
}
/** The first sample where two buffers differ (as bits), or -1. */
function firstDiff(a, b) {
  if (a.length !== b.length) return Math.min(a.length, b.length);
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return i;
  return -1;
}
const peak = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
async function same(name, score, { rate = 48000, seed = score.seed ?? 1 } = {}) {
  const a = await js(score, rate, seed);
  for (const wire of [false, true]) bitsEqual(wire ? `${name} (over the wire)` : name, a, native(score, rate, seed, wire));
  return a;
}
function bitsEqual(name, a, b) {
  assert.deepEqual(Object.keys(b.stems).sort(), Object.keys(a.stems).sort(), `${name}: stems`);
  for (const [p, x] of Object.entries(a.stems)) {
    const i = firstDiff(x, b.stems[p]);
    assert.equal(i, -1, `${name}: stem ${p} differs from sample ${i} (${x[i]} against ${b.stems[p][i]})`);
    assert.ok(peak(x) > 0, `${name}: stem ${p} is silent`);
  }
  for (const ch of ['left', 'right']) {
    const i = firstDiff(a[ch], b[ch]);
    assert.equal(i, -1, `${name}: ${ch} differs from sample ${i} (${a[ch][i]} against ${b[ch][i]})`);
  }
}
const hit = (t, piece, vel = 1, more = {}) => ({ t, piece, gesture: 'strike', vel, ...more });

test('session: the master gain', { skip }, () => {
  for (let i = 0; i <= 100; i++) assert.equal(rt._rs_master_gain(i / 100), masterGainOf(i / 100));
});

test('session: the pan, over every pan and level', { skip }, () => {
  const o = rt._malloc(16);
  try {
    for (let i = 0; i <= 20000; i++) for (const gain of [1, 0.85, 0.9, 1.3]) {
      const pan = i / 10000 - 1;
      rt._rs_pan_gains(gain, pan, o);
      assert.deepEqual([...new Float64Array(rt.HEAPU8.buffer, o, 2)], panGainsOf(gain, pan), `gain ${gain}, pan ${pan}`);
    }
  } finally { rt._free(o); }
});

test('session: every piece, struck where its player lands, alone and together', { skip, timeout: 900000 }, async () => {
  const play = (piece, t) => piece === 'bass' ? [{ t, piece, gesture: 'note', on: true, pitch: 40, vel: 0.9 }]
    : piece === 'guitar' ? [{ t, piece, gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9 }] : [hit(t, piece)];
  const pieces = ['kick', 'snare', 'hihat', 'tom1', 'floor', 'crash', 'ride', 'drum', 'bass', 'guitar'];
  await same('all', { seconds: 0.5, seed: 3, kit: Object.fromEntries(pieces.map((p) => [p, {}])), events: pieces.flatMap((p, i) => play(p, 0.01 * i)) });
});

test('session: the groove example', { skip, timeout: 900000 }, async () => {
  const score = JSON.parse(readFileSync(join(ROOT, 'examples', 'groove.json'), 'utf8'));
  await same('groove', { ...score, seconds: 2.5 });
});

test('session: drum gestures and settings mid-score', { skip, timeout: 900000 }, async () => {
  await same('drums', {
    seconds: 1.6, seed: 11, master: { volume: 0.5, room: 0.3 },
    kit: { snare: { tension: 0.3, mic: [0.1, -0.2] }, hihat: { pedal: 0.2 }, drum: { shape: 'star' }, ride: { hard: 0.2 } },
    events: [
      hit(0, 'snare', 0.9), hit(0.02, 'drum', 1, { u: [0.1, 0.05] }), hit(0.03, 'ride', 0.7, { where: [0.5, 0.2] }),
      hit(0.06, 'drum', 0.7, { where: [0.62, 0] }),   // near the star's edge: the scatter tries again
      { t: 0.1, piece: 'hihat', gesture: 'strike', vel: 0.8 },
      { t: 0.2, piece: 'hihat', gesture: 'pedal', value: 0.9, follow: true },
      { t: 0.25, piece: 'hihat', gesture: 'strike', u: [0.3, 0], vel: 0.6 },
      { t: 0.3, piece: 'hihat', gesture: 'foot', down: true },
      { t: 0.3, piece: 'hihat', gesture: 'pedal', value: 0.3, follow: true },   // the foot holds it; the rod moves at the following rate
      { t: 0.3, piece: 'hihat', gesture: 'foot', down: true },                   // the foot already down: nothing
      { t: 0.45, piece: 'hihat', gesture: 'foot', down: false },
      { t: 0.5, piece: 'hihat', set: { pedal: 0.6 } },
      { t: 0.35, piece: 'snare', set: { tension: 0.8, damp: 0.4, hard: 0.1 } }, hit(0.4, 'snare'),
      { t: 0.5, piece: 'ride', gesture: 'press', on: true, u: [0.4, 0.1], rub: 0.5 },
      { t: 0.7, piece: 'ride', gesture: 'press', on: false },
      { t: 0.55, piece: 'drum', set: { shape: 'heart' } }, hit(0.6, 'drum', 0.8),   // a rebuild
      { t: 0.65, piece: 'snare', set: { mic: [-0.3, 0.3] } }, hit(0.7, 'snare', 0.5),
      { t: 0.8, piece: 'crash', set: { gridSize: { cpu: 24 } } }, hit(0.85, 'crash'),   // a new grid: no modes this render
      { t: 0.9, piece: 'drum', set: { vol: 0.8, room: 0.05 } },
      { t: 0.95, piece: 'drum', gesture: 'press', on: true, u: [0, 0] }, { t: 1.1, piece: 'drum', gesture: 'press', on: false },
      { t: 1.15, piece: 'hihat', gesture: 'pedal', value: 0.1 },   // the pedal where the foot left it, kept over the rebuild
      { t: 1.2, piece: 'snare', set: { simRate: 44100 } }, hit(1.25, 'snare'), hit(1.3, 'hihat', 0.9),
    ],
  });
});

test('session: the kick and toms', { skip, timeout: 900000 }, async () => {
  await same('kick', {
    seconds: 1.2, seed: 5, kit: { kick: { kmic: 'front' }, tom1: { size: 14, kmic: 'front' } },
    events: [
      hit(0, 'kick'), hit(0.05, 'tom1', 0.7, { u: [0.4, -0.3] }), ...[0.1, 0.12, 0.14, 0.16, 0.18].map((t, i) => hit(t, 'kick', 0.5, { where: [0.99 * Math.cos(i), 0.99 * Math.sin(i)] })),   // the scatter, at the drawing's edge
      { t: 0.2, piece: 'kick', set: { hard: 0.9 } }, hit(0.25, 'kick', 0.6),
      { t: 0.3, piece: 'kick', set: { kmic: 'inside' } }, { t: 0.3, piece: 'tom1', set: { kmic: 'top' } },
      { t: 0.35, piece: 'kick', set: { tension: 0.7, reso: 0.3 } }, hit(0.4, 'kick'),
      { t: 0.5, piece: 'tom1', gesture: 'press', on: true, u: [0.2, 0.1] }, { t: 0.7, piece: 'tom1', gesture: 'press', on: false },
      { t: 0.75, piece: 'tom1', gesture: 'press', on: true, u: [0.2, 0.1], rub: 1 },
      { t: 0.8, piece: 'tom1', set: { tension: 0.2 } }, hit(0.85, 'tom1'),
    ],
  });
});

test('session: notes, legato, bends and chords', { skip, timeout: 900000 }, async () => {
  const note = (t, piece, pitch, on = true, more = {}) => ({ t, piece, gesture: 'note', on, pitch, ...more });
  await same('strings', {
    seconds: 1.8, seed: 9, kit: { bass: { legato: 'slide' }, guitar: { palm: 0.3 } },
    events: [
      note(0, 'bass', 40, true, { vel: 0.9 }), note(0.15, 'bass', 43), note(0.3, 'bass', 43, false), note(0.35, 'bass', 40, false),
      note(0.4, 'bass', 45, true, { s: 2, fret: 5 }), { t: 0.5, piece: 'bass', gesture: 'bend', semis: 1, vib: 0.2 },
      note(0.6, 'bass', 47, true, { slide: true }), note(0.7, 'bass', 47, false), note(0.75, 'bass', 45, false),
      { t: 0.8, piece: 'bass', set: { legato: 'hammer', tone: 0.3 } }, note(0.82, 'bass', 33), note(0.9, 'bass', 35), note(0.95, 'bass', 35, false),
      { t: 0, piece: 'guitar', gesture: 'chord', on: true, frets: [null, 3, 2, 0, 1, 0], vel: 0.7, name: 'C' },
      { t: 0.4, piece: 'guitar', gesture: 'chord', on: true, frets: [3, 2, 0, 0, 0, 3], vel: 0.95, up: true },
      { t: 0.5, piece: 'guitar', gesture: 'chord', on: true, frets: [null, 3, 2, 0, 1, 0] },   // the low string, ringing, damped
      { t: 0.6, piece: 'guitar', gesture: 'chord', on: false },
      { t: 0.65, piece: 'guitar', set: { action: 0.7, drive: 0.8, age: 0.5 } },
      note(0.7, 'guitar', 64, true, { vel: 0.8 }), { t: 0.8, piece: 'guitar', gesture: 'bend', semis: 2 },
      note(0.9, 'guitar', 67), note(1.0, 'guitar', 67, false), note(1.1, 'guitar', 64, false),
      { t: 1.12, piece: 'guitar', gesture: 'bend', semis: 1 },   // nothing held: the last string played
      { t: 1.15, piece: 'guitar', gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0] }, { t: 1.4, piece: 'guitar', gesture: 'chord', on: false },
      // a slide on a string still ringing that was not the last played
      note(1.0, 'bass', 31, true, { s: 0, fret: 3 }), note(1.05, 'bass', 35, true, { s: 1, fret: 2 }),
      note(1.1, 'bass', 33, true, { s: 0, fret: 5, slide: true }), note(1.3, 'bass', 33, false), note(1.3, 'bass', 35, false), note(1.3, 'bass', 31, false),
    ],
  });
});

test('session: another output rate, seed and tail', { skip, timeout: 900000 }, async () => {
  await same('44.1', { tail: 0.4, kit: { snare: { simRate: 96000 }, bass: {} }, events: [hit(0, 'snare'), hit(0.1, 'snare', 0.4), { t: 0.12, piece: 'bass', gesture: 'note', on: true, pitch: 36 }] }, { rate: 44100, seed: 77 });
});

test('session: modes cached for a rebuild mid-score, and ties in time', { skip, timeout: 900000 }, async () => {
  // the ride rebuilt with a new outline: the same grid, so its modes come at once, and play its ringing
  const ties = ['kick', 'snare', 'hihat', 'tom1', 'floor', 'crash', 'drum'].flatMap((p) => [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65].map((v) => hit(0.6, p, v)));
  await same('cached', {
    seconds: 2.4, seed: 21, kit: { ride: {}, crash: {} },
    events: [
      hit(0, 'ride', 0.6), { t: 0.3, piece: 'ride', set: { shape: 'square' } }, hit(0.35, 'ride', 0.5),
      { t: 0.5, piece: 'crash', set: { shape: 'heart' } }, hit(0.55, 'crash', 0.4),
      ...ties,   // events at one time keep the score's order (they draw the scatter in turn)
    ],
  });
});
