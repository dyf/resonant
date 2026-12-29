/**
 * The drum's, the cymbal's and the hi-hat's controls as physics (runtime/src/*_spec.cpp). Needs npm run runtime.
 *
 * Over thousands of random settings (some unset, some physical values given), rates and grid scales: every parameter is finite, and
 * they and the step count are as they were, to the bit, frozen (test/fixtures/control.json). And the portable log and pow.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { rt, skip } from '../engine.js';
import { GRIDS } from '../grids.js';
import { frozen } from '../fixtures/frozen.js';

/** A small seeded generator, so a failure repeats. */
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

test('the portable log is fdlibm\'s to the bit, and pow as good as Math.pow', { skip }, () => {
  const r = rng(7), xs = [0, -0, -1, 1, 2, Math.E, 5e-324, 1e-310, Infinity, -Infinity, NaN, 1 + 2 ** -30, 1 - 2 ** -30];
  for (let i = 0; i < 20000; i++) xs.push(Math.exp((r() - 0.5) * 1400), 1 + (r() - 0.5) * 1e-5, r() * 4);
  for (const x of xs) assert.ok(Object.is(rt._rs_pm_log(x), Math.log(x)), `log(${x}): ${rt._rs_pm_log(x)}, and V8's (fdlibm's) is ${Math.log(x)}`);
  for (const [a, b] of [[0, 1.6], [0, -1], [-2, 2], [-2, 0.5], [2, 2], [3, 0], [NaN, 0], [2, NaN]]) assert.ok(Object.is(rt._rs_pm_pow(a, b), a ** b), `pow(${a}, ${b})`);
  const pow = (a, b) => { const p = rt._rs_pm_pow(a, b); assert.ok(Math.abs(p / a ** b - 1) < 2e-14, `pow(${a}, ${b}): ${p} vs ${a ** b}`); return p; };
  const some = [];
  for (let i = 0; i < 20000; i++) some.push(pow(r() * 3, (r() - 0.5) * 8), pow(r() * 3, Math.round((r() - 0.5) * 20)));
  frozen('control')('pow', some);
});

for (const spec of Object.values(GRIDS)) {
  test(`the controls set what they did: ${spec.id}`, { skip }, () => {
    const check = frozen('control'), r = rng(spec.id.length * 101), controls = INSTRUMENTS[spec.id].controls, rates = [8000, 22050, 44100, 48000, 96000, 192000];
    let steps = [], params = [];
    for (let i = 1; i <= 4000; i++) {
      // each input anywhere in its control's range, or (now and then) at an end, or unset
      const ui = {};
      for (const n of spec.inputs) {
        const { min, max } = controls.find((x) => x.id === n), u = r();
        if (u >= 0.1) ui[n] = u < 0.15 ? min : u < 0.2 ? max : min + (max - min) * r();
      }
      // a cymbal's shape, and some of its physical values: a quarter to four times the fitted one (JavaScript's own 4 ** x
      // differs between systems in its last digit)
      ui.shape = spec.shapes[Math.floor(r() * spec.shapes.length)];
      for (const p of spec.physics) if (r() < 0.2) ui[`physics.${p.id}`] = Math.min(p.max, Math.max(p.min, p.value[spec.shapes.indexOf(ui.shape)] * rt._rs_pm_pow(4, 2 * r() - 1)));
      const fs = i % 3 ? rates[i % rates.length] : 8000 + r() * 184000, R = spec.grid.cpu.R * (0.5 + r()), K = spec.steps(ui, fs, R);
      steps.push(K);
      for (const k of [K, K + 1]) {
        const P = spec.setParams(ui, fs, k, R);
        for (const [n, v] of Object.entries(P)) if (!Number.isFinite(v)) assert.fail(`${spec.id}.${n} is ${v} at ${JSON.stringify(ui)}, ${fs}, ${k}, ${R}`);
        params.push(P);
      }
      if (i % 500) continue;
      check(`${spec.id} to ${i}: steps`, steps);
      check(`${spec.id} to ${i}: parameters`, params);
      steps = []; params = [];
    }
  });
}

test('a setting not given is its control\'s default', { skip }, () => {
  for (const spec of Object.values(GRIDS)) for (const n of spec.inputs) {
    const { def } = INSTRUMENTS[spec.id].controls.find((c) => c.id === n), at = (ui) => spec.setParams(ui, 48000, 6, spec.grid.cpu.R);
    assert.deepEqual(at({}), at({ [n]: def }), `${spec.id}'s ${n}`);
  }
});
