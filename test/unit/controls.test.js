import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { kick } from '../../src/instruments/kick.js';
import { tom } from '../../src/instruments/tom.js';
import { bass, guitar } from '../../src/instruments/strings.js';
import { defaultsFor } from '../../src/instruments/controls.js';

const ALL = { ...INSTRUMENTS, kick, tom, bass, guitar };
const ON = new Set(['params', 'rebuild', 'next', 'rod']);

test('every instrument declares well-formed controls', () => {
  for (const spec of Object.values(ALL)) {
    assert.ok(spec.controls?.length, `${spec.id} has controls`);
    const ids = spec.controls.map((c) => c.id);
    assert.equal(new Set(ids).size, ids.length, `${spec.id}: control ids are unique`);
    for (const c of spec.controls) {
      assert.ok(['slider', 'choice', 'hold'].includes(c.kind), c.id);
      assert.ok(c.label, c.id);
      if (c.kind === 'slider') assert.ok(c.min <= c.def && c.def <= c.max && c.lo && c.hi, `${spec.id}.${c.id}`);
      if (c.kind === 'choice') assert.ok(c.options.some(([v]) => v === c.def), `${spec.id}.${c.id}: default is an option`);
      if (c.kind !== 'hold') assert.ok(ON.has(c.on) || /^set[A-Z]/.test(c.on), `${spec.id}.${c.id}: on ${c.on}`);
    }
  }
});

test('the defaults are the settings the instruments were tuned with', () => {
  assert.deepEqual(defaultsFor(INSTRUMENTS.drum), { shape: 'round', tension: 0.4, damp: 0.3, hard: 0.55 });
  assert.deepEqual(defaultsFor(INSTRUMENTS.cymbal), { shape: 'round', size: 18, tension: 0.4, wash: 0.6, damp: 0.3, hard: 0.55 });
  assert.deepEqual(defaultsFor(INSTRUMENTS.hihat), { shape: 'round', tension: 0.4, wash: 0.6, pedal: 0.15, damp: 0.3, hard: 0.55 });
  assert.deepEqual(defaultsFor(kick), { shape: 'round', tension: 0.45, reso: 0.2, port: 0, kmic: 'inside', damp: 0.45, hard: 0.7 });
});

test("each instrument's physics runs on its defaults alone", () => {
  for (const spec of Object.values(INSTRUMENTS)) {
    const ui = defaultsFor(spec), { R } = spec.grid.cpu, K = spec.steps(ui, 48000, R);
    const P = spec.setParams(ui, 48000, K, R);
    for (const [k, v] of Object.entries(P)) if (typeof v === 'number') assert.ok(Number.isFinite(v), `${spec.id}.${k} = ${v}`);
  }
  const m = kick.build(defaultsFor(kick), 48000);
  assert.ok(m.M > 0);
});

test("the kit's pieces: each is an instrument with settings its controls have", async () => {
  const { PIECES, midiMap } = await import('../../src/core/kit.js');
  const keys = new Set();
  for (const [id, p] of Object.entries(PIECES)) {
    const spec = ALL[p.inst];
    assert.ok(spec, `${id}: instrument ${p.inst}`);
    const ids = new Set(spec.controls.map((c) => c.id));
    for (const k of Object.keys(p.preset ?? {})) assert.ok(ids.has(k), `${id}: preset ${k} is one of its controls`);
    if (p.key) { assert.ok(!keys.has(p.key), `${id}: key ${p.key} is its own`); keys.add(p.key); }
  }
  const { BASS_KEYS, GUITAR_KEYS } = await import('../../src/core/kit.js');
  for (const k of [...Object.keys(BASS_KEYS), ...Object.keys(GUITAR_KEYS)]) assert.ok(!keys.has(k), `the bass's key ${k} plays nothing else`);
  const notes = Object.values(PIECES).flatMap((p) => Object.keys(p.gm ?? {}));
  assert.equal(new Set(notes).size, notes.length, 'a note plays one piece');
  const map = midiMap();
  for (const { piece, gesture } of [...map.notes.values(), ...map.cc.values()]) {
    assert.ok((ALL[PIECES[piece].inst].gestures ?? ['strike', 'press']).includes(gesture), `${piece} takes ${gesture}`);
  }
});

test('a larger cymbal is lower: the ride rings below the crash', () => {
  const { cymbal } = INSTRUMENTS, K = 4, R = 12;
  const mu2 = (size) => cymbal.setParams({ tension: 0.4, damp: 0.3, wash: 0, size }, 48000, K, R).mu2;
  assert.ok(Math.abs(Math.sqrt(mu2(21) / mu2(17)) - (17 / 21) ** 2) < 1e-12);
  assert.ok(cymbal.steps({ tension: 1, size: 14 }, 48000) > cymbal.steps({ tension: 1, size: 22 }, 48000));
});
