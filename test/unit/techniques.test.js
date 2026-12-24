import { test } from 'node:test';
import assert from 'node:assert/strict';
import { skip, StringEngine } from '../engine.js';
import { guitarModel, bassModel } from '../../src/strings/model.js';
import { guitar, bass } from '../../src/instruments/strings.js';
import { rms } from './helpers.js';

const fs = 48000;
const make = (m) => { const e = new StringEngine(); e.setModel(m); return e; };
const G = (opts) => make(guitarModel({}, fs, undefined, opts));
const cents = (f, ref) => 1200 * Math.log2(f / ref);
const pick = { force: 0.6, x: 0.09, width: 0.002, time: 0.003 };
function peakHz(x, i0, n, lo, hi, step = 0.02) {
  let best = 0, bf = 0;
  for (let f = lo; f <= hi; f += step) {
    let re = 0, im = 0; const d = (2 * Math.PI * f) / fs;
    for (let i = 0; i < n; i++) { const w = x[i0 + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n)); re += w * Math.cos(d * i); im += w * Math.sin(d * i); }
    if (re * re + im * im > best) { best = re * re + im * im; bf = f; }
  }
  return bf;
}
/** Energy in the third difference (above a few kHz) over the signal's. */
const hiss = (y, a, b) => { let e = 0, t = 0; for (let i = a + 3; i < b; i++) { const d = y[i] - 3 * y[i - 1] + 3 * y[i - 2] - y[i - 3]; e += d * d; t += y[i] * y[i]; } return e / t; };

test('a bend lands on its pitch; vibrato swings either side', { skip }, () => {
  const e = G(); e.fret(3, 7); e.pluck(3, pick); e.run(fs / 4);
  e.bend(3, 2);
  const x = Float32Array.from(e.run(fs).pickup), want = 196 * 2 ** (9 / 12);
  assert.ok(Math.abs(cents(peakHz(x, fs / 2, 16384, want * 0.97, want * 1.03), want)) < 3);
  const v = G(); v.fret(3, 7); v.pluck(3, pick); v.bend(3, 0, 0.5);
  const y = Float32Array.from(v.run(fs).pickup), f0 = 196 * 2 ** (7 / 12);
  const fr = Array.from({ length: 9 }, (_, k) => peakHz(y, fs / 2 + k * 1000, 2048, f0 * 0.94, f0 * 1.06, 0.1));
  assert.ok(cents(Math.max(...fr), f0) > 35 && cents(Math.min(...fr), f0) < -35, fr.map((f) => f.toFixed(1)).join(' '));
});

test('a slide goes a fret at a time and ends on its note; a hammer-on keeps it ringing', { skip }, () => {
  const e = G(); e.fret(1, 2); e.pluck(1, { ...pick, force: 1 }); e.run(fs / 4);
  e.slide(1, 9, 0.15);
  const x = Float32Array.from(e.run(fs).pickup), want = 110 * 2 ** (9 / 12);
  assert.ok(Math.abs(cents(peakHz(x, fs / 2, 16384, want * 0.97, want * 1.03), want)) < 3);
  assert.equal(e.model.frets[1], 9);
  assert.ok(rms(x, fs / 2, 4800) > 0.02);
  // within the slide, the pitch passes the frets between: at mid-slide it is neither the start nor the end
  const s = G(); s.fret(1, 2); s.pluck(1, { ...pick, force: 1 }); s.run(fs / 4); s.slide(1, 9, 0.6);
  const y = Float32Array.from(s.run(fs).pickup), mid = peakHz(y, 0.27 * fs, 4096, 120, 190, 0.2);
  assert.ok(mid > 125 && mid < 180, `mid-slide ${mid.toFixed(1)} Hz`);
});

test('the frets: a string swinging wide rattles on them; a gentle one never meets them', { skip }, () => {
  const hard = { force: 5, x: 0.09, width: 0.002, time: 0.003, angle: 0.1 };
  const out = (Kf, how, action) => { const e = G({ action }); e.c.set('Kf', Kf); e.fret(0, 3); e.pluck(0, how); return Float32Array.from(e.run(fs / 2).pickup); };
  assert.ok(hiss(out(3e6, hard, 0.6e-3), 2400, 19200) > 100 * hiss(out(0, hard, 0.6e-3), 2400, 19200), 'rattles');
  const soft = { ...pick, force: 0.2, angle: 0.8 }, a = out(3e6, soft, 2.5e-3), b = out(0, soft, 2.5e-3);
  assert.deepEqual(Array.from(a), Array.from(b));
  assert.ok(a.every(Number.isFinite));
});

test('slap and pop: the bass rattles; legato placement keeps to the ringing string', { skip }, () => {
  const e = make(bassModel({}, fs));
  e.pluck(0, bass.pluckHow({ hand: 'slap' }, 0, 0, 0.9));
  e.pluck(3, bass.pluckHow({ hand: 'slap' }, 3, 0, 0.9), 4800);
  const y = Float32Array.from(e.run(fs).pickup);
  const f = make(bassModel({}, fs)); f.c.set('Kf', 0);   // the same without its frets
  f.pluck(0, bass.pluckHow({ hand: 'slap' }, 0, 0, 0.9));
  f.pluck(3, bass.pluckHow({ hand: 'slap' }, 3, 0, 0.9), 4800);
  const z = Float32Array.from(f.run(fs).pickup);
  assert.ok(y.every(Number.isFinite) && hiss(y, 200, 4800) > 10 * hiss(z, 200, 4800));
  assert.equal(bass.pluckHow({ hand: 'slap' }, 0, 0, 1).angle, Math.PI);
  assert.equal(bass.pluckHow({ hand: 'slap' }, 3, 0, 1).angle, 0);
  // A2 (45) from the E string ringing at fret 3: on the E string (fret 5), not the open A
  assert.deepEqual([guitar.place(45, 3, 0, [40, null, null, null, null, null], 0)].map((p) => [p.s, p.fret]), [[0, 5]]);
  assert.deepEqual([guitar.place(45, 3, 0, [null, null, null, null, null, null], -1)].map((p) => [p.s, p.fret]), [[1, 0]]);
});

test('bends stop at 4 semitones; a hard pluck on one string leaves another string\'s pitch alone', async () => {
  const bent = (semis) => { const e = G(); e.fret(5, 12); e.pluck(5, { force: 1, x: 0.03, width: 0.002, time: 0.002 }); e.bend(5, semis); return e.run(fs).pickup; };
  const twelve = bent(12);
  assert.deepEqual(Array.from(twelve), Array.from(bent(4)), 'a bend of 12 semitones goes as far as one of 4');
  assert.ok(twelve.every((v) => Number.isFinite(v) && Math.abs(v) < 100));
  // the G string alone, and with the low E slammed at the same moment: the G string's own motion is the same
  const alone = G(); alone.c.set('give', 0);   // (a bridge that doesn't: strings ring each other through it)
  alone.pluck(3, pick); alone.run(fs / 2);
  const both = G(); both.c.set('give', 0); both.pluck(3, pick); both.pluck(0, { force: 6, x: 0.09, width: 0.002, time: 0.003, angle: 1.2 }); both.run(fs / 2);
  const span = (e) => e.c.array('u').subarray(e.model.starts[3], e.model.starts[3] + 2 * e.model.Ns[3]);
  const a = span(alone), b = span(both);
  let d = 0, n = 0; for (let i = 0; i < a.length; i++) { d = Math.max(d, Math.abs(a[i] - b[i])); n = Math.max(n, Math.abs(a[i])); }
  assert.ok(d <= 1e-6 * n, `the G string moved ${d} of ${n}`);
});
