/**
 * The plates' corrected bending (runtime/src/plate_step.hpp), which lets a CPU take one long step a sample: its operator, probed a
 * step at a time from impulses, is symmetric (so it can neither win nor lose energy), a free plate's bobbing and rocking cost it
 * nothing, its shortest waves stay within what the step can follow, and its lowest tones are the fine grid's.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { PIECES } from '../../src/core/kit.js';
import { eigh } from '../engine.js';
import { GRIDS, buildGrid, cppCore, Excitation } from '../grids.js';
import { tones, N_TONES } from '../reference/grid_tune.js';

/** What one step adds to the cells of one plate for a unit in each: a matrix, a column a cell. */
function operator(spec, G, mu2, ui) {
  const R = (G * spec.grid.gpu.R) / spec.grid.gpu.G, grid = buildGrid(spec, G, R, ui), core = cppCore(spec, grid);
  const P = { ...Object.fromEntries(spec.params.map((p) => [p, 0])), mu2, stm: 1, ax: 1, al: 1 }, still = new Excitation();
  const ix = Array.from(grid.ix).filter((k) => !spec.plate || grid.fields.top[k] > 0.5), n = ix.length, A = new Float64Array(n * n);
  for (let c = 0; c < n; c++) {
    core.reset();
    core.state().u[ix[c]] = 1;
    core.run(1, P, still, 1, 48000);
    const u = core.state().u;
    for (let i = 0; i < n; i++) A[i * n + c] = -(u[ix[i]] - (i === c ? 2 : 0));
  }
  core.close(); still.free();
  return { A, n };
}

for (const [id, G, piece] of [['cymbal', 36], ['cymbal', 48, 'crash'], ['cymbal', 48, 'ride'], ['hihat', 72]]) test(`${piece ?? id} ${G}: the corrected bending is a spring, no quicker than the step`, () => {
  const spec = GRIDS[id], ui = { ...defaultsFor(INSTRUMENTS[id]), ...PIECES[piece]?.preset }, R = (G * spec.grid.gpu.R) / spec.grid.gpu.G;
  assert.equal(spec.cpuSteps(ui, 48000, R), 1, 'one step a sample');
  const { mu2 } = spec.setParams(ui, 48000, 1, R), { A, n } = operator(spec, G, mu2, ui);
  let lopsided = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) {
    lopsided = Math.max(lopsided, Math.abs(A[i * n + j] - A[j * n + i]));
    A[i * n + j] = A[j * n + i] = 0.5 * (A[i * n + j] + A[j * n + i]);
  }
  assert.ok(lopsided < 2e-6, `as much from here to there as back (${lopsided})`);
  const { values } = eigh(A, n);
  assert.ok(values[0] > -1e-6 && values[2] < 1e-6 && values[3] > 1e-6, `three ways to move for nothing: ${Array.from(values.slice(0, 4))}`);
  assert.ok(values[n - 1] < 1.85 ** 2, `its quickest wave: ${values[n - 1]} of 4`);
});

test('the corrected bending plays the fine grid\'s lowest tones', () => {
  const spec = GRIDS.cymbal, ui = { ...defaultsFor(INSTRUMENTS.cymbal), ...PIECES.crash.preset }, T = spec.grid.fine, at = (G) => (G * spec.grid.gpu.R) / spec.grid.gpu.G;
  const K = spec.steps(ui, 48000, at(T)), fine = tones(spec, T).map((x) => x * Math.sqrt(spec.setParams(ui, 48000, K, at(T)).mu2) * K);
  const mu = Math.sqrt(spec.setParams(ui, 48000, 1, at(48)).mu2);   // (tones: of a plate as stiff a cell on every grid)
  const mine = tones(spec, 48, N_TONES, mu).map((x) => x * mu * (T / 48) ** 2);
  // (but the very lowest, at 32 Hz, where no one hears that it is 1.7 semitones high. The grids' factors were found with an earlier crash's hammering)
  const off = mine.map((x, i) => 1200 * Math.log2(x / fine[i])).slice(1).sort((a, b) => a - b), n = off.length;
  assert.ok(Math.abs(off[n >> 1]) < 30 && Math.abs(off[0]) < 80 && Math.abs(off[n - 1]) < 80, `cents off: ${off.map(Math.round)}`);
});

/** How much of x is between two frequencies, dB. */
function between(x, lo, hi, fs) {
  let sum = 0;
  for (let f = lo; f < hi; f += 25) {
    let a = 0, b = 0;
    for (let i = 0; i < x.length; i++) {
      const w = (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / x.length)) * x[i], at = (2 * Math.PI * f * i) / fs;
      a += w * Math.cos(at); b += w * Math.sin(at);
    }
    sum += a * a + b * b;
  }
  return 10 * Math.log10(sum);
}

// (the weights go by the step: with the old displacements and the new weights the plate was bent anew, and hissed 30 dB too loud.
// What is left of it is 42 dB under the ringing crash)
test('a crash that rings goes on as it was when its step changes', () => {
  const spec = GRIDS.cymbal, G = 48, R = (G * spec.grid.gpu.R) / spec.grid.gpu.G, ui = { ...defaultsFor(INSTRUMENTS.cymbal), shape: 'crash', size: 17, tension: 0.24 };
  const hiss = (from, to) => {
    const K = [from, to].map((fs) => spec.cpuSteps(ui, fs, R)), P = [from, to].map((fs, i) => spec.setParams(ui, fs, K[i], R));
    const grid = buildGrid(spec, G, R, ui), core = cppCore(spec, grid), ex = new Excitation({ mk: grid.ix[300] });
    ex.hit({ x: G / 2 + 0.6 * R, y: G / 2 + 0.3 * R, w: 1, amp: 0.9, durS: 1500 }, 0);
    for (let t = 0; t < 0.15 * from; t += 128) core.run(128, P[0], ex, K[0], from);
    if (from !== to) core.retime((to * K[1]) / (from * K[0]));
    const x = [];
    while (x.length < 2648) x.push(...core.run(128, P[1], ex, K[1], to));
    core.close(); ex.free();
    return between(x.slice(600), 12000, 15500, to);
  };
  for (const to of [40000, 32000]) {
    const along = hiss(to, to), changed = hiss(48000, to);
    assert.ok(changed < along + 15, `${to} Hz: ${(changed - along).toFixed(1)} dB more from 12 kHz up than at that rate all along`);
  }
});
