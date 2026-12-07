import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { kick } from '../../src/instruments/kick.js';
import { defaultsFor } from '../../src/instruments/controls.js';

const ALL = { ...INSTRUMENTS, kick };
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
  assert.deepEqual(defaultsFor(INSTRUMENTS.cymbal), { shape: 'round', tension: 0.4, wash: 0.6, damp: 0.3, hard: 0.55 });
  assert.deepEqual(defaultsFor(INSTRUMENTS.hihat), { shape: 'round', tension: 0.4, wash: 0.6, pedal: 0.15, damp: 0.3, hard: 0.55 });
  assert.deepEqual(defaultsFor(kick), { shape: 'round', tension: 0.4, reso: 0.2, port: 0, kmic: 'inside', damp: 0.3, hard: 0.55 });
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
