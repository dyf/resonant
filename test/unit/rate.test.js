import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { makeExcitation, addHit, makeOutput, retime, carriesFor } from '../../src/engine/params.js';
import { Resampler } from '../engine.js';
import { coupledCore, rms } from './helpers.js';

/** Strongest frequency between lo and hi Hz (DFT on a 0.5 Hz grid, Hann window). */
function peakHz(x, fs, lo, hi) {
  const n = x.length, w = x.map((v, i) => v * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n)));
  let best = 0, bf = 0;
  for (let f = lo; f <= hi; f += 0.5) {
    let re = 0, im = 0; const d = (2 * Math.PI * f) / fs;
    for (let i = 0; i < n; i++) { re += w[i] * Math.cos(d * i); im += w[i] * Math.sin(d * i); }
    if (re * re + im * im > best) { best = re * re + im * im; bf = f; }
  }
  return bf;
}

/** Hit an instrument once at simulation rate fs; the output as the page hears it (after makeOutput). */
async function hitAt(id, ui, fs, seconds) {
  const spec = INSTRUMENTS[id], { G, R } = spec.grid.cpu, grid = buildGrid(spec, G, R, ui);
  const K = spec.steps(ui, fs, R), P = spec.setParams(ui, fs, K, R), core = await coupledCore(spec, grid), out = makeOutput(spec, fs);
  const ex = makeExcitation(); ex.mk = grid.ix[Math.floor(grid.ix.length * 0.37)];
  addHit(ex, { x: G / 2 + 0.23 * G, y: G / 2 + 1, w: 1.5, amp: 0.4, durS: Math.round(fs * 0.0008) }, 0);
  const a = [], n = Math.round(fs * seconds);
  while (a.length < n) a.push(...out(core.run(Math.min(256, n - a.length), P, ex, K, fs)));
  return { a, K };
}

test('the resampler passes a tone unchanged in pitch and level, and is exact at equal rates', () => {
  const same = new Resampler(48000, 48000), x = Float32Array.from({ length: 100 }, (_, i) => Math.sin(i));
  assert.deepEqual(Array.from(same.push(x)), Array.from(x));
  for (const [a, b] of [[40000, 48000], [32000, 44100], [48000, 44100]]) {
    const rs = new Resampler(a, b), f = 3000, y = [];
    for (let blk = 0; blk < 40; blk++) y.push(...rs.push(Float32Array.from({ length: 397 }, (_, i) => Math.sin((2 * Math.PI * f * (blk * 397 + i)) / a))));
    const tail = y.slice(2000, 2000 + 4096);
    assert.ok(Math.abs(peakHz(tail, b, 2900, 3100) - f) <= 1, `${a}→${b}: pitch`);
    assert.ok(Math.abs(rms(tail, 0, tail.length) * Math.SQRT2 - 1) < 0.01, `${a}→${b}: level`);
    assert.ok(Math.abs(y.length - (40 * 397 * b) / a) < 64, `${a}→${b}: sample count`);
  }
});

for (const [id, ui, lo, hi] of [
  ['drum', { tension: 0.4, damp: 0.3, shape: 'round' }, 60, 400],
  ['cymbal', { tension: 0.4, damp: 0.3, wash: 0 }, 150, 1500],
]) {
  test(`${id}: same pitch, loudness and decay at 40 kHz as at 48 kHz`, async () => {
    const A = await hitAt(id, ui, 48000, 0.6), B = await hitAt(id, ui, 40000, 0.6);
    const seg = (r, fs, t) => r.a.slice(Math.round(fs * t), Math.round(fs * t) + Math.round(fs * 0.25));
    const fa = peakHz(seg(A, 48000, 0.1), 48000, lo, hi), fb = peakHz(seg(B, 40000, 0.1), 40000, lo, hi);
    assert.ok(Math.abs(fa - fb) / fa < 0.02, `strongest partial ${fa} Hz vs ${fb} Hz`);
    const lv = (r, fs, t) => rms(r.a, Math.round(fs * t), Math.round(fs * 0.05));
    const la = lv(A, 48000, 0.05), lb = lv(B, 40000, 0.05);
    assert.ok(Math.abs(Math.log(la / lb)) < Math.log(1.3), `level ${la.toExponential(2)} vs ${lb.toExponential(2)}`);
    const da = lv(A, 48000, 0.5) / la, db = lv(B, 40000, 0.5) / lb;
    assert.ok(Math.abs(Math.log(da / db)) < Math.log(1.3), `decay ${da.toFixed(3)} vs ${db.toFixed(3)}`);
  });
}

test('cymbal: changing the step count mid-ring keeps the sound going smoothly', async () => {
  const spec = INSTRUMENTS.cymbal, ui = { tension: 0.4, damp: 0.3, wash: 0.6 }, fs = 48000;
  // the grid this was written on: its levels either side of a switch, 512 samples each, are steady here (where the
  // stroke and mic sit on another grid, two tones beating in them can move them by more than a click would)
  const G = 28, R = 12, grid = buildGrid(spec, G, R, ui);
  // K for each 60 blocks: the sound of a stroke through them
  const play = async (Ks) => {
    const c = await coupledCore(spec, grid), ex = makeExcitation(), out = [];
    ex.mk = grid.ix[Math.floor(grid.ix.length * 0.37)];
    addHit(ex, { x: G / 2 + 6, y: G / 2 + 1, w: 1.5, amp: 0.4, durS: 40 }, 0);
    let K = Ks[0];
    for (const K2 of Ks) {
      if (K2 !== K) {
        const st = c.getState(), prev = retime(st.cur, st.prev, K2 / K);
        c.setState({ cur: st.cur, prev, carries: carriesFor(spec, grid, st.cur, prev) });
        c.retimeSticks(K2 / K);
        K = K2;
      }
      const P = spec.setParams(ui, fs, K, R);
      for (let i = 0; i < 60; i++) out.push(...c.run(128, P, ex, K, fs));
    }
    return out;
  };
  // no click at a switch: just after it, it is as loud as the same run without that switch (as just before, it need not
  // be: a few low tones beat, up to 3 times as loud from one 5 ms to the next; nor, later, as a run of another step
  // count all along, whose tones have drifted from its by then)
  const [none, one, two] = await Promise.all([play([3, 3]), play([3, 5, 5]), play([3, 5, 3])]);
  for (const [at, without, w] of [[60 * 128, none, one], [120 * 128, one, two]]) {
    const want = rms(without, at, 512), after = rms(w, at, 512);
    assert.ok(Math.abs(Math.log(after / want)) < Math.log(1.1), `level ${want.toExponential(2)} without the switch, ${after.toExponential(2)} with it`);
  }
  assert.ok(two.every(Number.isFinite));
});
