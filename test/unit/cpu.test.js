import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GRIDS, buildGrid, Excitation, cppCore } from '../grids.js';
import { goldens, maxAbs, rms } from './helpers.js';

for (const g of goldens()) {
  test(`CPU engine matches the NumPy reference: ${g.name}`, async () => {
    const spec = GRIDS[g.instrument];
    const grid = buildGrid(spec, g.G, g.R, { shape: g.shape });
    assert.equal(grid.ix.length, g.cells, 'same inside cells as the reference');
    const P = spec.setParams(g.ui, g.fs, g.K, g.R);
    for (const n of spec.params) assert.ok(Math.abs(P[n] - g.params[n]) <= 1e-12 + 1e-9 * Math.abs(g.params[n]), `param ${n}`);
    const core = cppCore(spec, grid);
    const ex = new Excitation(); ex.mk = g.mic;
    for (const h of g.hits) ex.hit(h);
    const out = [];
    while (out.length < g.samples) out.push(...core.run(Math.min(128, g.samples - out.length), g.params, ex, g.K, g.fs));
    const peak = maxAbs(g.expected), err = maxAbs(out.map((v, i) => v - g.expected[i]));
    assert.ok(err <= (g.tolerance ?? 1e-4) * peak, `max error ${err.toExponential(2)} vs peak ${peak.toExponential(2)}`);
  });
}

test('the CPU engine switches grid sizes cleanly', () => {
  const spec = GRIDS.drum, core = cppCore(spec), ui = { tension: 0.4, damp: 0.3, shape: 'round' };
  const runOnce = (G) => {
    const grid = buildGrid(spec, G, (28 * G) / 64, ui); core.setup(grid);
    const ex = new Excitation(); ex.mk = grid.ix[grid.ix.length >> 1];
    ex.hit({ x: G / 2 + 3, y: G / 2, w: 1.5, amp: 0.5, durS: 10 }, 0);
    return Array.from(core.run(256, spec.setParams(ui, 48000, 1, (28 * G) / 64), ex, 1, 48000));
  };
  const a = runOnce(64); runOnce(96); runOnce(24);
  assert.deepEqual(runOnce(64), a, 'same result after visiting other sizes');
});

test('cymbal: hard rolls at maximum thickness and wash fade away afterwards', async () => {
  const spec = GRIDS.cymbal, ui = { tension: 1, damp: 0, wash: 1 };
  const level = (a, t) => rms(a, Math.round(t * 48000), 4800);
  for (const [G, amp] of [[28, 0.5], [28, 1.5], [40, 0.5]]) {        // 0.5 is the page's strongest hit; 1.5 is margin
    const R = (12 * G) / 28, grid = buildGrid(spec, G, R, ui), core = cppCore(spec, grid);
    // the grid's own step count (the plate per cell is softer on a coarser grid: fewer steps)
    const K = spec.steps(ui, 48000, R), P = spec.setParams(ui, 48000, K, R), ex = new Excitation(); ex.mk = grid.ix[grid.ix.length >> 2];
    const out = [];
    for (let b = 0; b < 1900; b++) {                        // 5.1 s; 17 hard hits during the first 0.35 s
      if (b < 130 && b % 8 === 0) ex.hit({ x: G / 2 + R * 0.5 * Math.cos(b), y: G / 2 + R * 0.5 * Math.sin(b), w: 0.7, amp, durS: 3 }, ex.samp);
      out.push(...core.run(128, P, ex, K, 48000));
    }
    assert.ok(out.every(Number.isFinite), 'no NaN or infinity');
    const a = level(out, 0.5), b = level(out, 1.4), c = level(out, 5.0);
    // a locked plate stays flat or grows; a healthy one keeps falling (slowly at zero damping: T60 is ~10 s). Judged
    // to 5 s: the wash is chaotic, and over a second its level can hold, or rise a little, and then fall again
    // (by stroke angle, from 1.4 to 2.3 s, a fall of 0.57 to 1.06, either kernel build; from 0.5 to 1.4 s, 0.86)
    assert.ok(c < 0.5 * Math.max(a, b), `G=${G} amp=${amp}: keeps fading (${a.toExponential(1)} -> ${b.toExponential(1)} -> ${c.toExponential(1)})`);
  }
});

test('drum: rolls stay stable and the finger mutes the ring', () => {
  const spec = GRIDS.drum, ui = { tension: 0.4, damp: 0, shape: 'round' }, G = 64, R = 28;
  const play = (mute) => {
    const grid = buildGrid(spec, G, R, ui), core = cppCore(spec); core.setup(grid);
    const P = spec.setParams(ui, 48000, 1, R), ex = new Excitation(); ex.mk = grid.ix[grid.ix.length >> 2]; ex.frad = 0.05 * R;
    const out = [];
    for (let b = 0; b < 200; b++) {
      if (b < 60 && b % 6 === 0) ex.hit({ x: G / 2 + 5, y: G / 2 - 3, w: 2, amp: 0.8, durS: 20 }, ex.samp);
      if (b === 100 && mute) { ex.finger = true; ex.fpos = [G / 2, G / 2]; }
      out.push(...core.run(128, P, ex, 1, 48000));
    }
    return out;
  };
  const open = play(false), muted = play(true);
  assert.ok(open.every(Number.isFinite) && muted.every(Number.isFinite));
  assert.ok(rms(muted, 22000, 3000) < 0.7 * rms(open, 22000, 3000), 'pressing the centre damps the drum');
});

test('two cores of one instrument, run in turns, do not touch each other', () => {
  const spec = GRIDS.drum, ui = { tension: 0.5, damp: 0.3 }, G = 48, R = (28 * G) / 64, K = 2;
  const grid = buildGrid(spec, G, R, ui), P = spec.setParams(ui, 48000, K, R);
  const play = (core, hit) => {
    const ex = new Excitation(); ex.mk = grid.ix[grid.ix.length >> 2];
    if (hit) ex.hit({ x: G / 2 + 2, y: G / 2, w: 1.5, amp: 0.5, durS: 10 }, 0);
    return () => Array.from(core.run(128, P, ex, K, 48000));
  };
  const solo = (hit) => {   // each alone, in a core of its own
    const core = cppCore(spec); core.setup(grid);
    const run = play(core, hit), out = [];
    for (let b = 0; b < 20; b++) out.push(...run());
    core.close();
    return out;
  };
  const want = solo(true), still = solo(false);
  // two at once, run in turns: one struck, one not
  const a = cppCore(spec), b = cppCore(spec);
  a.setup(grid); b.setup(grid);
  const ra = play(a, true), rb = play(b, false), got = [], quiet = [];
  for (let k = 0; k < 20; k++) { got.push(...ra()); quiet.push(...rb()); }
  assert.deepEqual(got, want, 'the struck one sounds as it does alone');
  assert.deepEqual(quiet, still, 'the other sounds as it does alone, unstruck');
  a.close(); b.close();
});
