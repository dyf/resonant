/**
 * The controls as physics (src/lang/control.js), compiled into the C++ runtime (dist/kit_control.inc), against the
 * JavaScript the same source compiles to (docs/native.md, step 3, module 9). Needs npm run runtime.
 *
 * Every grid instrument over thousands of random settings, rates and grid scales: the step count and every
 * parameter to the bit, through the generated functions and through stepsFor and paramsFor (whose unset settings
 * take the inputs' defaults), the physical values given or not; the inputs, their defaults and the outputs as declared; and the portable log and pow.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { controlInputs, controlOutputs, controlOf } from '../../src/lang/control.js';
import { ownValues } from '../../src/lang/own.js';
import { log, pow } from '../../src/engine/math.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();
const specIndex = (id) => { for (let s = 0; s < rt._rs_spec_count(); s++) if (rt.UTF8ToString(rt._rs_spec_id(s)) === id) return s; return -1; };
const f64 = (p, n) => new Float64Array(rt.HEAPU8.buffer, p, n);
const put = (xs) => { const p = rt._malloc(8 * Math.max(1, xs.length)); f64(p, xs.length).set(xs); return p; };
const str = (s) => rt.stringToNewUTF8(s);

/** A small seeded generator, so a failure repeats. */
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

test('the portable log and pow agree', { skip }, () => {
  const r = rng(7), xs = [0, -0, -1, 1, 2, Math.E, 5e-324, 1e-310, Infinity, -Infinity, NaN, 1 + 2 ** -30, 1 - 2 ** -30];
  for (let i = 0; i < 20000; i++) xs.push(Math.exp((r() - 0.5) * 1400), 1 + (r() - 0.5) * 1e-5, r() * 4);
  for (const x of xs) assert.ok(Object.is(rt._rs_pm_log(x), log(x)), `log(${x}): ${rt._rs_pm_log(x)} vs ${log(x)}`);
  for (const x of xs.slice(0, 3000)) assert.ok(Object.is(log(x), Math.log(x)), `log(${x}) is V8's (fdlibm's) too`);
  const pairs = [[2, 2], [3, -3], [0, 1.6], [0, -1], [-2, 2], [-2, 0.5], [0.5, 64], [1.0001, 65], [NaN, 0], [2, NaN]];
  for (let i = 0; i < 20000; i++) pairs.push([r() * 3, (r() - 0.5) * 8], [r() * 3, Math.round((r() - 0.5) * 20)]);
  for (const [a, b] of pairs) assert.ok(Object.is(rt._rs_pm_pow(a, b), pow(a, b)), `pow(${a}, ${b}): ${rt._rs_pm_pow(a, b)} vs ${pow(a, b)}`);
});

for (const spec of Object.values(INSTRUMENTS)) {
  test(`the controls agree: ${spec.id}`, { skip }, () => {
    const s = specIndex(spec.id), inputs = controlInputs(spec), outputs = controlOutputs(spec), js = controlOf(spec);
    assert.equal(rt._rs_control_inputs(s), inputs.length);
    inputs.forEach(([n, d], i) => {
      assert.equal(rt.UTF8ToString(rt._rs_control_input(s, i)), n);
      assert.ok(Object.is(rt._rs_control_default(s, i), d), `${n}'s default`);
    });
    assert.equal(rt._rs_control_outputs(s), outputs.length);
    const r = rng(spec.id.length * 101), out = rt._malloc(8 * outputs.length), own = (spec.physics ?? []).map((p) => `physics.${p.id}`);
    const kinds = spec.controls?.find((c) => c.id === 'shape')?.options.length ?? 1, all = [...inputs.map(([n]) => n), ...(own.length ? ['shape', ...own] : [])], names = str(all.join(','));
    const rates = [8000, 22050, 44100, 48000, 96000, 192000];
    for (let i = 0; i < 4000; i++) {
      // each input anywhere in its control's range, or (now and then) at an end, or unset
      const ui = {};
      for (const [n, d] of inputs) {
        const c = spec.controls?.find((x) => x.id === n), lo = c?.min ?? 0, hi = c?.max ?? 1, u = r();
        if (u < 0.1) continue;
        ui[n] = u < 0.15 ? lo : u < 0.2 ? hi : lo + (hi - lo) * r();
        if (!c && d === 1 && r() < 0.5) ui[n] = Math.round(ui[n]);   // a switch (the snare's wires on or off)
      }
      if (own.length) {   // (a cymbal's shape, and some of its values: a quarter to four times the fitted one)
        ui.shape = Math.floor(r() * kinds);
        for (const p of spec.physics) if (r() < 0.2) ui[`physics.${p.id}`] = Math.min(p.max, Math.max(p.min, p.value[ui.shape] * 4 ** (2 * r() - 1)));
      }
      const fs = i % 3 ? rates[i % rates.length] : 8000 + r() * 184000, R = spec.grid.cpu.R * (0.5 + r());
      const vals = [...inputs.map(([n, d]) => ui[n] ?? d), ...ownValues(spec, ui)], vp = put(vals), want = js.steps(ui, fs, R);
      assert.ok(Object.is(rt._rs_control_steps(s, vp, fs, R), want), `${spec.id} steps at ${JSON.stringify(ui)}, ${fs}, ${R}`);
      const vu = put(all.map((n) => ui[n] ?? NaN));
      assert.equal(rt._rs_steps_for(s, names, vu, all.length, fs, R), want, 'stepsFor');
      for (const K of [want, want + 1]) {
        const P = js.setParams(ui, fs, K, R), where = `${spec.id} at ${JSON.stringify(ui)}, ${fs}, ${K}, ${R}`;
        assert.deepEqual(Object.keys(P).sort(), [...outputs].sort());
        rt._rs_control_params(s, vp, fs, K, R, out);
        outputs.forEach((n, j) => assert.ok(Object.is(f64(out, outputs.length)[j], P[n]), `${where}: ${n} ${f64(out, outputs.length)[j]} vs ${P[n]}`));
        f64(out, outputs.length).fill(NaN);
        assert.equal(rt._rs_params_for(s, names, vu, all.length, fs, K, R, out), outputs.length, 'paramsFor: how many');
        outputs.forEach((n, j) => assert.ok(Object.is(f64(out, outputs.length)[j], P[n]), `${where}: paramsFor ${n}`));
      }
      rt._free(vp); rt._free(vu);
    }
    rt._free(out); rt._free(names);
  });
}
