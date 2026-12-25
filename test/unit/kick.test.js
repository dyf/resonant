import { test } from 'node:test';
import assert from 'node:assert/strict';
import { besselJ, besselJZeros, besselJpZeros } from '../../src/kick/bessel.js';
import { kickModel } from '../../src/kick/model.js';
import { skip, KickEngine } from '../engine.js';
import { kick } from '../../src/instruments/kick.js';
import { eigh } from '../../src/modal/eigh.js';
import { rms } from './helpers.js';

const UI = { tension: 0.4, damp: 0.3, hard: 0.55, reso: 0.2, port: 0 };

function play(ui, { fs = 48000, v = kick.speed(1), hold = 0, seconds = 1, model } = {}) {
  const e = new KickEngine();
  e.setModel(model ?? kick.build(ui, fs)); e.setBeater(kick.beater(ui.hard)); e.stroke(v, hold);
  return e.run(Math.round(fs * seconds));
}

/** Strongest frequency between lo and hi in x[i0, i0 + n) (Hann window, 0.25 Hz steps). */
function peakHz(x, fs, i0, n, lo, hi) {
  let best = 0, bf = 0;
  for (let f = lo; f <= hi; f += 0.25) {
    let re = 0, im = 0; const d = (2 * Math.PI * f) / fs;
    for (let i = 0; i < n; i++) { const w = x[i0 + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n)); re += w * Math.cos(d * i); im += w * Math.sin(d * i); }
    if (re * re + im * im > best) { best = re * re + im * im; bf = f; }
  }
  return bf;
}

test('Bessel functions and zeros match reference values', { skip }, () => {
  for (const [m, x, want] of [[0, 0.5, 0.938469807240813], [3, 10.3, 0.1251569291051932], [40, 250.7, -0.01075876419168025], [12, 33.3, -0.14176858670873543]]) {
    assert.ok(Math.abs(besselJ(m, x) - want) < 1e-12, `J_${m}(${x})`);
  }
  assert.deepEqual(besselJZeros(0, 9).map((z) => +z.toFixed(8)), [2.40482556, 5.52007811, 8.65372791]);
  assert.deepEqual(besselJpZeros(1, 6).map((z) => +z.toFixed(8)), [1.84118378, 5.33144277]);
});

test('kick: the coupled heads-and-air frequencies match the NumPy prototype', { skip }, () => {
  // the lowest coupled modes (m <= 2 heads below 800 Hz, all air modes) of a 22 x 16 kick, heads at 50 and 55 Hz in vacuo
  const m = kickModel({ fB: 50, fR: 55 });
  const sel = []; m.kept.forEach((md, i) => { if (md.m <= 2 && m.W[i] < 2 * Math.PI * 800) sel.push(i); });
  const n = sel.length + m.NC, A = new Float64Array(n * n), pos = new Map(sel.map((i, r) => [i, r]));
  sel.forEach((i, r) => { A[r * n + r] = m.W[i] ** 2; });
  for (let k = 0; k < m.NC; k++) {
    const c = new Float64Array(sel.length);
    for (let o = m.rowPtr[k]; o < m.rowPtr[k + 1]; o++) { const r = pos.get(m.col[o]); if (r !== undefined) c[r] = m.val[o]; }
    const q = sel.length + k; A[q * n + q] = m.CW[k] ** 2;
    for (let r = 0; r < sel.length; r++) { A[r * n + q] = A[q * n + r] = m.CW[k] * c[r]; for (let s = 0; s < sel.length; s++) A[r * n + s] += c[r] * c[s]; }
  }
  const f = Array.from(eigh(A, n).values).map((v) => Math.sqrt(Math.max(v, 0)) / (2 * Math.PI)).filter((x) => x > 1).slice(0, 11);
  const want = [44.8, 72.2, 77.1, 102.0, 102.1, 110.0, 114.7, 142.0, 154.2, 168.1, 173.5];   // test/../kickproto validate (NumPy, SciPy Bessel)
  f.forEach((x, i) => assert.ok(Math.abs(x - want[i]) < 0.15, `mode ${i}: ${x.toFixed(2)} Hz vs ${want[i]} Hz`));
});

test('kick: stable and decaying at every corner of the controls', { skip }, () => {
  for (const tension of [0, 1]) for (const damp of [0, 1]) for (const hard of [0, 1]) for (const [reso, port] of [[-1, 6.7], [1, 0]]) {
    const ui = { tension, damp, hard, reso, port }, { inside, front } = play(ui, { seconds: 1.5 });
    assert.ok(inside.every(Number.isFinite) && front.every(Number.isFinite), JSON.stringify(ui));
    const a = rms(inside, 0, 4800), b = rms(inside, 64800, 4800);
    assert.ok(b < a / (damp ? 30 : 10),   // a bare drum, no pillow in it, rings for seconds
      `${JSON.stringify(ui)}: level ${a.toExponential(2)} -> ${b.toExponential(2)}`);
  }
});

test('kick: a harder stroke starts sharp and glides down to the same boom', { skip }, () => {
  const fs = 48000, soft = play(UI, { v: 0.5 }).front, hard = play(UI, { v: 8 }).front;
  const early = (x) => peakHz(x, fs, Math.round(0.03 * fs), Math.round(0.12 * fs), 25, 90);
  const late = (x) => peakHz(x, fs, Math.round(0.45 * fs), Math.round(0.4 * fs), 25, 90);
  const st = (a, b) => 12 * Math.log2(a / b);
  assert.ok(st(early(hard), early(soft)) > 0.4, `early: hard ${early(hard)} Hz, soft ${early(soft)} Hz`);
  assert.ok(Math.abs(st(late(hard), late(soft))) < 0.3, `late: hard ${late(hard)} Hz, soft ${late(soft)} Hz`);
});

test('kick: same boom and level at 40 kHz as at 48 kHz', { skip }, () => {
  const a = play(UI, { fs: 48000 }).front, b = play(UI, { fs: 40000 }).front;
  const fa = peakHz(a, 48000, 4800, 24000, 25, 90), fb = peakHz(b, 40000, 4000, 20000, 25, 90);
  assert.ok(Math.abs(fa - fb) < 0.5, `${fa} Hz vs ${fb} Hz`);
  const la = rms(a, 0, 4800), lb = rms(b, 0, 4000);
  assert.ok(Math.abs(Math.log(la / lb)) < Math.log(1.25), `level ${la} vs ${lb}`);
});

/** Amplitude of frequency f in x[i0, i0 + n) (Hann window). */
function amp(x, fs, i0, n, f) {
  let re = 0, im = 0; const d = (2 * Math.PI * f) / fs;
  for (let i = 0; i < n; i++) { const w = x[i0 + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n)); re += w * Math.cos(d * i); im += w * Math.sin(d * i); }
  return Math.hypot(re, im);
}

test('kick: a buried stroke mutes the boom', { skip }, () => {
  const fs = 48000, open = play(UI).front, buried = play(UI, { hold: kick.hold }).front;
  const boom = peakHz(open, fs, 9600, 14400, 25, 60);
  const a = amp(open, fs, 9600, 14400, boom), b = amp(buried, fs, 9600, 14400, boom);
  assert.ok(b < a / 5, `boom (${boom} Hz) after 0.2 s: buried ${b.toExponential(2)} vs open ${a.toExponential(2)}`);
});

test('kick: changing the model mid-ring keeps the sound going', { skip }, () => {
  const e = new KickEngine();
  e.setModel(kick.build(UI, 48000)); e.setBeater(kick.beater(UI.hard)); e.stroke(kick.speed(1));
  const a = e.run(9600).front.slice();   // run() returns views of the engine's buffers
  e.setModel(kick.build({ ...UI, damp: 0.31 }, 48000));
  const b = e.run(2400).front;
  const before = rms(a, 9600 - 960, 960), after = rms(b, 0, 960);
  assert.ok(Math.abs(Math.log(after / before)) < Math.log(1.5), `${before.toExponential(2)} -> ${after.toExponential(2)}`);
});

test('kick: runs faster than real time', { skip }, () => {
  const e = new KickEngine();
  e.setModel(kick.build({ ...UI, tension: 0 }, 48000)); e.stroke(kick.speed(1));
  const t0 = performance.now(); e.run(48000); const ms = performance.now() - t0;
  assert.ok(ms < 1000, `1 s of sound took ${ms.toFixed(0)} ms`);
});

test('toms: the two-head model at tom sizes rings lower the bigger the drum, at a sensible level', { skip }, async () => {
  const { tom } = await import('../../src/instruments/tom.js');
  const got = [10, 12, 16].map((size) => {
    const ui = { size, tension: 0.45, damp: 0.25, hard: 0.8, reso: 0.1 }, m = tom.build(ui, 48000);
    const e = new KickEngine();
    e.setModel(m); e.setBeater(tom.beater(ui.hard)); e.stroke(tom.speed(1), 0);
    const x = e.run(24000).front, peak = x.reduce((a, v) => Math.max(a, Math.abs(v)), 0) * tom.outGain.front;
    assert.ok(peak > 0.15 && peak < 1, `${size}": peak ${peak}`);
    assert.ok(e.beaterState.Fc === 0, 'the stick has left the head');
    return tom.tones(m).boom;
  });
  assert.ok(got[0] > got[1] && got[1] > got[2], `fundamentals ${got}`);
  assert.ok(got[0] > 120 && got[0] < 220 && got[2] > 55 && got[2] < 100, `fundamentals ${got}`);
});

test('toms: where the stick lands changes the sound; the centre leaves the ring modes alone', { skip }, async () => {
  const { tom } = await import('../../src/instruments/tom.js');
  const { strikeWeights, micWeights } = await import('../../src/kick/model.js');
  const ui = { size: 12, tension: 0.45, damp: 0.25, hard: 0.8, reso: 0.1 }, m = tom.build(ui, 48000);
  const centre = strikeWeights(m, 0), edge = strikeWeights(m, 0.8);
  // (the finer shapes, an even head's: the lugs mix the low ones, a little of each in every one)
  m.kept.forEach((md, i) => { if (i >= m.lugs.shapes.length && md.m >= 2 && md.head === 0) assert.ok(Math.abs(centre[i]) < 1e-3 * Math.max(...edge.map(Math.abs)), `mode m=${md.m} at the centre`); });
  assert.ok(strikeWeights(m, 0.8) === edge, 'cached');
  const hit = (w) => {
    const e = new KickEngine();
    e.setModel(m); e.setBeater(tom.beater(ui.hard)); e.setKin(w); e.setTop(micWeights(m, 0)); e.setOutside({ front: 0, top: 1 }); e.stroke(tom.speed(1), 0);
    return Float32Array.from(e.run(9600).front, (v) => v * tom.outGain.top);   // the close mic
  };
  // the close mic hears the ring modes an off-centre stroke sets going: the two sounds differ in shape, not just level
  const xc = hit(centre), xe = hit(edge);
  const pk = (x) => x.reduce((a, v) => Math.max(a, Math.abs(v)), 0);
  assert.ok(pk(xc) > 0.1 && pk(xc) < 1.5 && pk(xe) > 0.05, `a sensible level (${pk(xc)}, ${pk(xe)})`);
  let xy = 0, xx = 0, yy = 0; for (let i = 0; i < xc.length; i++) { xy += xc[i] * xe[i]; xx += xc[i] ** 2; yy += xe[i] ** 2; }
  assert.ok(Math.abs(xy) / Math.sqrt(xx * yy) < 0.8, `centre and edge sound alike (correlation ${(xy / Math.sqrt(xx * yy)).toFixed(2)})`);
});
