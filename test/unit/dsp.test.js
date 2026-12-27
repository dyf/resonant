import { test } from 'node:test';
import assert from 'node:assert/strict';
import { skip, StringAmp, Resampler, Limiter, Pickup, Bus } from '../engine.js';
import { StringAmp as RefAmp } from './ref/amp.js';
import { Resampler as RefRs } from './ref/resample.js';
import { Limiter as RefLim } from './ref/limiter.js';

// The engine's signal processing (runtime/src/dsp.cpp on the C in src/dsp/dsp.c), against the JavaScript it replaced: the same numbers as the JavaScript it replaced (kept in ./ref),
// to float32 rounding (the C sums in a different order)
const noise = (n, a = 0.3, seed = 1) => { let s = seed; return Float32Array.from({ length: n }, () => { s = (s * 16807) % 2147483647; return a * (2 * (s / 2147483647) - 1); }); };
const worst = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const peakOf = (a) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

for (const kind of ['bass', 'guitar']) {
  for (const knobs of [{}, { drive: 0.9, tone: 0.2, mid: 0.8, inGain: 3 }]) {
    test(`dsp: ${kind} amp ${JSON.stringify(knobs)} matches the JavaScript amp`, { skip }, () => {
      const fs = 44100, x = noise(20000, 0.05), c = new StringAmp(fs, kind), r = new RefAmp(fs, kind);
      c.set(knobs); r.set(knobs);
      // in two calls, from outside the instance's memory: state carries over
      const y = x.slice(); c.run(y.subarray(0, 7000)); c.run(y.subarray(7000));
      const z = Float64Array.from(x); r.run(z);
      const e = worst(y, z), p = peakOf(z);
      assert.ok(p > 1e-3 && e < 1e-4 * Math.max(1, p), `error ${e} on peak ${p}`);
    });
  }
}

for (const [a, b] of [[40000, 48000], [48000, 44100], [32000, 48000], [96000, 48000]]) {
  test(`dsp: resampler ${a} -> ${b} matches the JavaScript one, in uneven blocks`, { skip }, () => {
    const c = new Resampler(a, b), r = new RefRs(a, b), x = noise(30000);
    const yc = [], yr = [];
    for (let i = 0, k = 0; i < x.length; k++) {
      const n = [17, 128, 5000, 1, 900][k % 5], s = x.subarray(i, i + n); i += n;
      yc.push(...c.push(s)); yr.push(...r.push(s));
    }
    assert.equal(yc.length, yr.length);
    assert.ok(worst(yc, yr) < 1e-4, `error ${worst(yc, yr)}`);
  });
}

test('dsp: limiter matches the JavaScript one', { skip }, () => {
  const sr = 48000, n = sr, l = noise(n, 2, 3), r = noise(n, 0.5, 7);
  const c = new Limiter(sr), q = new RefLim(sr);
  const l1 = l.slice(), r1 = r.slice(), l2 = l.slice(), r2 = r.slice();
  c.run(l1, r1); q.run(l2, r2);
  assert.ok(worst(l1, l2) < 1e-4 && worst(r1, r2) < 1e-4, `error ${worst(l1, l2)}`);
  assert.ok(Math.abs(c.minGain - q.minGain) < 1e-6);
  c.minGain = 1; assert.equal(c.minGain, 1);
});

test('dsp: pickup differences and gain', { skip }, () => {
  const p = new Pickup(1, 2), x = Float32Array.from([1, 3, 6, 10]);
  p.run(x.subarray(0, 2)); p.run(x.subarray(2));
  assert.deepEqual([...x], [2, 4, 6, 8]);
  // an acceleration with half the velocity added: (0, 1, 3, 6, 10) accelerates by 1, its velocity 1, 2, 3, 4
  const q = new Pickup(2, 2, 0.5), y = Float32Array.from([1, 3, 6, 10]);
  q.run(y.subarray(0, 2)); q.run(y.subarray(2));
  assert.deepEqual([...y], [3, 4, 5, 6]);
});

test('dsp: the bus passes a quiet tone (with a little room), blocks DC and stays under the ceiling', { skip }, () => {
  const sr = 48000, bus = new Bus(sr);
  bus.set(1, 0);
  let last = 0, top = 0;
  for (let b = 0; b < 400; b++) {
    const [l, r, wet] = bus.views(128);
    for (let i = 0; i < 128; i++) { const t = b * 128 + i; l[i] = r[i] = 0.5 + (b > 200 ? 3 : 0.2) * Math.sin(t * 0.05); wet[i] = 0; }
    bus.run(128);
    const [L] = bus.views(128);
    if (b === 199) last = L.reduce((s, v) => s + v, 0) / 128;
    if (b > 205) top = Math.max(top, peakOf(L));
  }
  assert.ok(Math.abs(last) < 0.05, `DC left ${last}`);
  assert.ok(top <= 0.97 + 1e-6 && top > 0.8, `peak ${top}`);
  assert.ok(bus.limiter.minGain < 0.5);
});
