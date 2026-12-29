import { test } from 'node:test';
import assert from 'node:assert/strict';
import { skip, StringEngine, StringAmp, strings } from '../engine.js';
import { CHORDS } from '../../src/instruments/strings.js';
import { rms } from './helpers.js';

const fs = 48000;
const STRINGS = [['E', 82.407], ['A', 110], ['D', 146.83], ['G', 196], ['B', 246.94], ['e', 329.63]];   // each open string's pitch (Hz)
const guitar = strings('guitar');
const make = () => { const e = new StringEngine(); e.setModel(guitar.model({ fs })); return e; };
const cents = (f, ref) => 1200 * Math.log2(f / ref);
function peakHz(x, i0, n, lo, hi, step = 0.01) {
  let best = 0, bf = 0;
  for (let f = lo; f <= hi; f += step) {
    let re = 0, im = 0; const d = (2 * Math.PI * f) / fs;
    for (let i = 0; i < n; i++) { const w = x[i0 + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n)); re += w * Math.cos(d * i); im += w * Math.sin(d * i); }
    if (re * re + im * im > best) { best = re * re + im * im; bf = f; }
  }
  return bf;
}

test('guitar: open strings and fretted notes in tune (a soft pick)', { skip }, () => {
  STRINGS.forEach(([name, hz], i) => {
    for (const fret of [0, 7]) {
      const e = make(); e.fret(i, fret); e.pluck(i, { force: 0.3, x: 0.09, width: 0.002, time: 0.003 });
      const x = Float32Array.from(e.run(fs).pickup), want = hz * 2 ** (fret / 12);
      const f = peakHz(x, fs / 4, 16384, want * 0.98, want * 1.02);
      assert.ok(Math.abs(cents(f, want)) < 3, `${name} fret ${fret}: ${f.toFixed(2)} Hz vs ${want.toFixed(2)}`);
    }
  });
});

test('guitar: a strummed chord rings on every string; strings out of the shape stay quiet', { skip }, () => {
  const e = make(), shape = CHORDS.A5;
  shape.forEach((f, s) => { if (f == null) return; if (f) e.fret(s, f, 0); e.pluck(s, guitar.pluckHow({ hand: 'pick' }, s, f, 0.9), 200 * s); });
  assert.equal(e.events.length, 3 + 2);
  const x = Float32Array.from(e.run(fs).pickup);
  assert.ok(x.every(Number.isFinite) && rms(x, 2400, 4800) > 0.1);
  // the strings left alone move only as the bridge moves them
  const u = e.u, m = e.model, most = (s) => u.subarray(m.starts[s], m.starts[s] + 2 * m.Ns[s]).reduce((a, v) => Math.max(a, Math.abs(v)), 0);
  for (const s of [0, 4, 5]) assert.ok(most(s) > 0 && most(s) < 0.1 * most(2), `string ${s} untouched: ${most(s)} of ${most(2)}`);
});

test('guitar: palm muting shortens the note; many changes in one run all happen', { skip }, () => {
  const ring = make(), mute = make();
  for (const e of [ring, mute]) e.fret(0, 0);
  mute.damp(0, guitar.holdDamp({ hand: 'pick', palm: 1 }));
  for (const e of [ring, mute]) e.pluck(0, { force: 1.5, x: 0.05, width: 0.002, time: 0.003 });
  const a = Float32Array.from(ring.run(fs).pickup), b = Float32Array.from(mute.run(fs).pickup);
  assert.ok(rms(b, 0.5 * fs, 4800) < rms(a, 0.5 * fs, 4800) / 10, 'palm muted: 20 dB down half a second on');
  // twenty plucks in one run: every string sounds
  const e = make();
  for (let k = 0; k < 20; k++) e.pluck(k % 6, { force: 0.8 }, 100 * k);
  const y = Float32Array.from(e.run(fs / 2).pickup);
  assert.ok(y.every(Number.isFinite) && rms(y, 2000, 4000) > 0.05);
  const u = e.u, m = e.model;
  for (let s = 0; s < 6; s++) assert.ok(u.subarray(m.starts[s], m.starts[s] + 2 * m.Ns[s]).some((v) => v !== 0), `string ${s} plucked`);
});

test('guitar: a change holds from its sample, whole, wherever the runs are cut', { skip }, () => {
  const go = (cuts) => {
    const e = make(), out = [];
    e.pluck(1, { force: 1.5 }, 0); e.fret(1, 5, 300); e.pluck(1, { force: 1 }, 420); e.slide(1, 9, 0.02, 700); e.bend(1, 1, 0.2, 1500);
    for (const n of cuts) out.push(...e.run(n).pickup);
    return out;
  };
  const whole = go([4000]);
  assert.ok(rms(Float32Array.from(whole), 500, 3000) > 0.01);
  // (to rounding: sums may be carried from one sample to the next. A string stretched as stiffly as its next fret's was 1e-3 off)
  for (const cuts of [Array(4000).fill(1), [300, 120, 280, 800, 2500]]) {
    const off = go(cuts).reduce((m, x, i) => Math.max(m, Math.abs(x - whole[i])), 0);
    assert.ok(off < 2e-5, `${cuts.length} runs: ${off} apart`);
  }
});

test('guitar: changes past a run wait for a later one; a slide over many runs leaves the other strings playable', { skip }, () => {
  const e = make(), m = e.model, moved = (s) => e.u.subarray(m.starts[s], m.starts[s] + 2 * m.Ns[s]).some((v) => v !== 0);
  e.pluck(2, { force: 0.8 }, 300);                       // in the third block
  e.run(128);
  assert.ok(!moved(2), 'not yet');
  e.run(128); e.run(128);
  assert.ok(moved(2), 'plucked in a later run');
  e.pluck(0, { force: 0.8 });
  e.slide(0, 12, 0.25);                                  // twelve steps over 12000 samples
  for (let k = 0; k < 20; k++) e.run(128);
  e.pluck(4, { force: 0.8 }); e.damp(1, 30);
  e.run(128);
  assert.ok(moved(4), 'a pluck during the slide');
  for (let k = 0; k < 80; k++) e.run(128);
  assert.equal(e.events.length, 0, 'the slide done');
});

test('guitar amp: finite and about as loud clean as driven', { skip }, () => {
  const x = new Float32Array(fs); for (let i = 0; i < fs; i++) x[i] = 5 * Math.sin((2 * Math.PI * 110 * i) / fs) * Math.exp(-i / 20000);
  const levels = [0, 0.5, 1].map((drive) => { const a = new StringAmp(fs, 'guitar'); a.set(guitar.amp({ drive })); const y = a.run(x.slice()); assert.ok(y.every(Number.isFinite)); return rms(y, 0, fs); });
  assert.ok(Math.max(...levels) / Math.min(...levels) < 4, levels.join(' '));
});
