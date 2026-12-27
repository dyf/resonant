import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rt, skip, StringEngine, strings } from '../engine.js';
import { rms } from './helpers.js';

const fs = 48000;
const STRINGS = [['E', 41.203], ['A', 55], ['D', 73.416], ['G', 97.999]];   // each open string's pitch (Hz)
const bass = () => { const e = new StringEngine(); e.setModel(strings('bass').model({ fs })); return e; };
const cents = (f, ref) => 1200 * Math.log2(f / ref);

/** Strongest frequency between lo and hi in x[i0, i0 + n) (Hann window, fine steps). */
function peakHz(x, i0, n, lo, hi, step = 0.005) {
  let best = 0, bf = 0;
  for (let f = lo; f <= hi; f += step) {
    let re = 0, im = 0; const d = (2 * Math.PI * f) / fs;
    for (let i = 0; i < n; i++) { const w = x[i0 + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n)); re += w * Math.cos(d * i); im += w * Math.sin(d * i); }
    if (re * re + im * im > best) { best = re * re + im * im; bf = f; }
  }
  return bf;
}

test('bass: each open string and its 12th fret sound in tune (a soft pluck)', { skip }, () => {
  STRINGS.forEach(([name, hz], i) => {
    for (const fret of [0, 12]) {
      const e = bass(); e.fret(i, fret); e.pluck(i, { force: 0.3 });
      const x = Float32Array.from(e.run(fs * 1.5).pickup), want = hz * 2 ** (fret / 12);
      const f = peakHz(x, fs / 4, 32768, want * 0.98, want * 1.02);
      // within 3 cents: inharmonicity raises it a fraction of a cent, and the swing along the body is 2.3 cents
      // higher than the one up and down (the fitted split)
      assert.ok(Math.abs(cents(f, want)) < 3, `${name} fret ${fret}: ${f.toFixed(3)} Hz vs ${want.toFixed(3)} (${cents(f, want).toFixed(2)} cents)`);
    }
  });
});

test('bass: a hard pluck starts sharp and settles (tension modulation)', { skip }, () => {
  const e = bass(); e.pluck(0, { force: 6 });   // about 6 mm: the hardest pluck in the recordings the bass is fitted to
  const x = Float32Array.from(e.run(fs * 3).pickup);
  const early = peakHz(x, 0, 16384, 40, 43), late = peakHz(x, 2 * fs, 32768, 40, 43);
  assert.ok(cents(early, late) > 2, `early ${early.toFixed(3)} Hz, late ${late.toFixed(3)} Hz`);
  assert.ok(cents(early, late) < 40);
});

test('bass: a muting hand stops a ringing string; a free one rings for seconds', { skip }, () => {
  const e = bass(); e.pluck(1, { force: 4 });
  const ring = Float32Array.from(e.run(fs).pickup);
  const free = bass(); free.pluck(1, { force: 4 });
  const ringing = Float32Array.from(free.run(2 * fs).pickup);
  e.damp(1, 40);
  const muted = Float32Array.from(e.run(fs).pickup);
  const a = rms(ring, fs - 4800, 4800);
  assert.ok(rms(muted, fs / 2 - 4800, 4800) < a / 100, 'muted 0.5 s later: 40 dB down');
  assert.ok(rms(ringing, 2 * fs - 4800, 4800) > a / 10, 'free: within 20 dB a second later');
});

test('bass: a hammer-on keeps the string ringing at the new note; stable at any force', { skip }, () => {
  const e = bass(); e.pluck(0, { force: 1 });   // (softly: a wide swing stretches the string and starts sharp)
  e.run(fs / 2);
  e.fret(0, 7);
  const x = Float32Array.from(e.run(fs).pickup), want = 41.203 * 2 ** (7 / 12);
  assert.ok(Math.abs(cents(peakHz(x, 4800, 32768, want * 0.97, want * 1.03), want)) < 5);
  assert.ok(rms(x, 0, 4800) > 0.01);
  for (const force of [0.01, 30]) {
    const h = bass(); h.fret(3, 20); h.pluck(3, { force, x: 0.03, width: 0.002, time: 0.002 });
    const y = h.run(fs).pickup;
    assert.ok(y.every(Number.isFinite) && rms(y, fs - 4800, 4800) < rms(y, 0, 4800), `force ${force}`);
  }
  assert.ok(Math.abs(rt._rs_fret_length(12, 0.864) - 0.432) < 1e-3);
});
