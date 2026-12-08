import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Limiter as CLimiter } from '../../src/dsp/dsp.js';
import { wasmInstance } from './helpers.js';

class Limiter extends CLimiter { constructor(sr, o) { super(wasmInstance(), sr, o); } }

const sr = 48000;
const tone = (amp, n = sr / 2, f = 110) => Float32Array.from({ length: n }, (_, i) => amp * Math.sin((2 * Math.PI * f * i) / sr));
const peak = (x, from = 0) => x.subarray(from).reduce((m, v) => Math.max(m, Math.abs(v)), 0);

test('limiter: quiet passes untouched (delayed); loud is turned down under the ceiling, not clipped', () => {
  const q = new Limiter(sr), l = tone(0.5), r = tone(0.5), ref = tone(0.5);
  q.run(l, r);
  for (let i = q.L; i < l.length; i++) assert.ok(Math.abs(l[i] - ref[i - q.L]) < 1e-6);
  const z = new Limiter(sr), a = tone(4), b = tone(4);
  z.run(a, b);
  assert.ok(peak(a) <= 0.97 + 1e-6, `peak ${peak(a)}`);
  assert.ok(peak(a, sr / 4) > 0.8, 'about at the ceiling, not crushed');
  assert.ok(z.minGain < 0.3);
  // nearly sinusoidal still: the gain moves slowly against the tone (its third harmonic small)
  const s = a.subarray(sr / 4, sr / 4 + 4800); let h1r = 0, h1i = 0, h3r = 0, h3i = 0;
  s.forEach((v, i) => { const w = (2 * Math.PI * 110 * i) / sr; h1r += v * Math.cos(w); h1i += v * Math.sin(w); h3r += v * Math.cos(3 * w); h3i += v * Math.sin(3 * w); });
  assert.ok(Math.hypot(h3r, h3i) < 0.03 * Math.hypot(h1r, h1i), 'third harmonic under 3%');
});

test('limiter: a sudden hit is caught by the look-ahead; the gain comes back', () => {
  const z = new Limiter(sr), n = sr, l = new Float32Array(n), r = new Float32Array(n);
  for (let i = 0; i < n; i++) l[i] = r[i] = 0.3 * Math.sin((2 * Math.PI * 220 * i) / sr) + (i >= 1000 && i < 1100 ? 3 : 0);
  z.run(l, r);
  assert.ok(peak(l) <= 0.97 + 1e-6);
  assert.ok(Math.abs(l[n - 100]) < 0.31 && z.g > 0.99, 'recovered');
});
