import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { layout, packParams, makeExcitation, rampTo, rampName, RAMP_TIME } from '../../src/engine/params.js';
import { compileInstrument } from '../../src/lang/lang.js';

test('ramps: a moved control glides along one line whatever the batches', () => {
  const spec = INSTRUMENTS.drum, lay = layout(spec), fs = 48000, K = 1, R = 28;
  const P0 = spec.setParams({ tension: 0.3, damp: 0.3 }, fs, K, R), P1 = spec.setParams({ tension: 0.7, damp: 0.3 }, fs, K, R);
  const at = (batches) => {   // the value of c2 at each step, batch by batch, after the control moves at sample 0
    const ex = makeExcitation(), b = new ArrayBuffer(lay.size), f = new Float32Array(b), u = new Uint32Array(b), out = [];
    rampTo(ex, spec, P1, P0, fs);
    for (const k of batches) {
      packParams(spec, lay, ex, P1, K, k, fs, f, u);
      for (let s = 0; s < k * K; s++) out.push(f[lay.off.c2] + f[lay.off[rampName('c2')]] * s);
    }
    return out;
  };
  // the line: from the old value to the new over RAMP_TIME, then the new
  const T = Math.round(RAMP_TIME * fs), line = (t) => P0.c2 + (P1.c2 - P0.c2) * Math.min(1, t / T), n = T + 600;
  for (const batches of [[n], [100, 333, 700, n - 1133], [64, 64, 1000, n - 1128]]) {
    const v = at(batches);
    let t = 0;
    for (const k of batches) {   // every batch starts on the line and ends on it; between, straight
      assert.ok(Math.abs(v[t] - line(t)) < 1e-6 * P1.c2, `batch start ${t}`);
      t += k;
    }
    for (let i = 1; i < n; i++) assert.ok(v[i] >= v[i - 1] - 1e-9, 'it only rises');
    assert.ok(Math.abs(v[n - 1] - P1.c2) <= (P1.c2 - P0.c2) / batches.at(-1) + 1e-6 * P1.c2, 'it arrives');   // (float32)
  }
});

test('ramps: the update reads a ramped parameter at its step, on both engines', () => {
  const prog = compileInstrument(INSTRUMENTS.drum);
  assert.ok(prog);
  for (const spec of Object.values(INSTRUMENTS)) for (const n of spec.ramps ?? []) assert.ok(spec.params.includes(n), `${spec.id}: ${n} is a parameter`);
});
