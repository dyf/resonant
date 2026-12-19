import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { makeExcitation, addHit, advance } from '../../src/engine/params.js';
import { eigh } from '../../src/modal/eigh.js';
import { probeOperators, solveModes, spmv } from '../../src/modal/modes.js';
import { lambdaBound } from '../../src/modal/bank.js';
import { airyModes } from '../../src/engine/coupling.js';
import { skip, cppModes } from '../engine.js';
import { cpuCore, rms } from './helpers.js';
import { GRID_TUNE } from '../../src/instruments/grid-tune.js';

const spec = INSTRUMENTS.cymbal, K = 5, fs = 48000, B = 128;
const G = 28, R = 12, grid = buildGrid(spec, G, R, {});
const ops = skip ? null : probeOperators(cpuCore(spec), spec, grid);
const modes = skip ? null : solveModes(ops.B, ops.L, grid, { lambdaMax: lambdaBound(spec) });
const mk = grid.ix[Math.floor(grid.ix.length * 0.37)];
const airy = skip ? null : airyModes(ops.L, grid, spec.coupling.airyModes, spec.coupling.kind);
// the modal engine and the policy: the engine's (the modes it plays are its own solve, checked against this one in test/runtime)
const cpp = skip ? null : cppModes(spec, grid);
const hit = () => ({ x: G / 2 + 0.25 * R, y: G / 2 - 0.35 * R, w: 0.05 * R, amp: 0.5, durS: 12 });
const accel = (x) => x.map((v, i) => (i < 2 ? 0 : v - 2 * x[i - 1] + x[i - 2]));
const relErr = (a, b, i0, n) => rms(a.map((v, i) => v - b[i]), i0, n) / rms(a, i0, n);

// the plate these tests compare the two engines on: the cymbal's as 64² plays it, without the 28² grid's factor on
// its stiffness (GRID_TUNE), which at 5 steps a sample puts more of it past the modal engine's audible cut
const plate = (ui) => { const P = spec.setParams(ui, fs, K, R), tn = GRID_TUNE.cymbal.mu[G]; return { ...P, mu2: P.mu2 / (tn * tn) }; };

function engine(P) {
  const m = cpp.engine();
  m.setParams(P, K, fs); m.setMic(mk);
  return m;
}
function explicit(P, blocks, ex = makeExcitation(), core = cpuCore(spec)) {
  if (!core.grid) core.setup(grid);
  ex.mk = mk;
  const out = [];
  for (let b = 0; b < blocks; b++) out.push(...core.run(B, P, ex, K, fs));
  return { out, core, ex };
}

test('eigensolver: random symmetric matrix', () => {
  const n = 40, A = new Float64Array(n * n);
  let s = 7; const r = () => ((s = (s * 16807) % 2147483647) / 2147483647) - 0.5;
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) A[i * n + j] = A[j * n + i] = r();
  const { values, vectors } = eigh(A, n);
  for (let k = 0; k < n; k++) {
    if (k) assert.ok(values[k] >= values[k - 1]);
    for (let i = 0; i < n; i++) {
      let av = 0; for (let j = 0; j < n; j++) av += A[i * n + j] * vectors[k * n + j];
      assert.ok(Math.abs(av - values[k] * vectors[k * n + i]) < 1e-12);
    }
  }
});

test('modes: probed operator is the symmetric plate, and symmetry blocks give the same spectrum as a full solve', { skip }, () => {
  assert.equal(modes.symmetry, 'xyt');
  const n = ops.B.n, A = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let t = ops.B.ptr[i]; t < ops.B.ptr[i + 1]; t++) A[i * n + ops.B.col[t]] = ops.B.val[t];
  const full = eigh(A, n).values;
  for (let r = 0; r < modes.count; r++) assert.ok(Math.abs(modes.lambda[r] - full[r]) < 1e-9 * full[n - 1], `eigenvalue ${r}`);
  for (const r of [0, 5, modes.count - 1]) {
    const phi = Float64Array.from(modes.phi.subarray(r * n, (r + 1) * n)), y = spmv(ops.B, phi);
    let norm = 0; for (let i = 0; i < n; i++) { norm += phi[i] * phi[i]; assert.ok(Math.abs(y[i] - modes.lambda[r] * phi[i]) < 1e-5); }
    assert.ok(Math.abs(norm - 1) < 1e-6);
  }
});

test('modal engine reproduces the explicit cymbal without wash', { skip }, () => {
  const P = plate({ tension: 0.6, damp: 0.3, wash: 0 });
  const ex = makeExcitation(); addHit(ex, hit(), 3);
  const a = accel(explicit(P, 60, ex).out);
  const m = engine(P), e2 = makeExcitation(); addHit(e2, hit(), 3);
  const b = [];
  for (let n = 0; n < 60; n++) { b.push(...m.run(B, e2)); advance(e2, B, fs); }
  const err = relErr(a, accel(b), 0, a.length);
  assert.ok(err < 0.05, `modal vs explicit: ${(err * 100).toFixed(1)}% difference`);
});

test('handovers in both directions are seamless', { skip }, () => {
  const P = plate({ tension: 0.6, damp: 0.3, wash: 0 });
  const e0 = makeExcitation(); addHit(e0, hit(), 3);
  const ref = accel(explicit(P, 60, e0).out);
  // grid for 20 blocks, then modes
  const e1 = makeExcitation(); addHit(e1, hit(), 3);
  const { out, core } = explicit(P, 20, e1);
  const m = engine(P), st = core.getState();
  m.fromGrid(st.cur, st.prev);
  for (let n = 20; n < 60; n++) { out.push(...m.run(B, e1)); advance(e1, B, fs); }
  const e = relErr(ref, accel(out), 20 * B, 40 * B);
  assert.ok(e < 0.05, `grid -> modes: ${(e * 100).toFixed(1)}%`);
  // modes for 20 blocks, then grid
  m.reset();
  const e2 = makeExcitation(); e2.mk = mk; addHit(e2, hit(), 3);
  const o2 = [];
  for (let n = 0; n < 20; n++) { o2.push(...m.run(B, e2)); advance(e2, B, fs); }
  const c2 = cpuCore(spec); c2.setup(grid); c2.setState(m.toGrid());
  o2.push(...explicit(P, 40, e2, c2).out);
  const e3 = relErr(ref, accel(o2), 20 * B - 20, 60);
  assert.ok(e3 < 0.05, `modes -> grid, right at the joint: ${(e3 * 100).toFixed(1)}%`);
});

test('policy: hits stay on modes without wash; with wash the grid plays the crash, then hands back at a matching level', { skip }, () => {
  const clean = plate({ tension: 0.6, damp: 0.3, wash: 0 });
  const ex = makeExcitation(); addHit(ex, hit(), ex.samp + 1);
  assert.equal(cpp.needsGrid(clean, ex, B), false, 'a hit without wash is linear');
  ex.finger = true;
  assert.equal(cpp.needsGrid(clean, ex, B), true, 'the finger needs the grid');

  const P = spec.setParams({ tension: 0.6, damp: 0.3, wash: 0.6 }, fs, K, R);
  const hard = { ...hit(), w: 0.02 * R, durS: 4 };
  const e0 = makeExcitation(); addHit(e0, { ...hard }, 3);
  assert.equal(cpp.needsGrid(P, e0, B), true, 'a hit with wash needs the grid');
  const c0 = cpuCore(spec); c0.setup(grid); c0.setAiry(airy);
  const ref = accel(explicit(P, 700, e0, c0).out);

  const e1 = makeExcitation(); e1.mk = mk; addHit(e1, { ...hard }, 3);
  const core = cpuCore(spec); core.setup(grid); core.setAiry(airy);
  const m = engine(P), out = [];
  let since = 0, switched = -1;
  for (let b = 0; b < 700; b++) {
    if (switched < 0) {
      out.push(...core.run(B, P, e1, K, fs)); since += B / fs;
      const st = core.getState();
      if (cpp.canUseModes(P, e1, st.cur, st.prev, since, B)) { m.fromGrid(st.cur, st.prev); switched = b; }
    } else { out.push(...m.run(B, e1)); advance(e1, B, fs); }
  }
  assert.ok(switched > 0, 'hands back to the modes once the crash fades');
  const t = (switched + 30) * B, d = 20 * Math.log10(rms(accel(out), t, 9600) / rms(ref, t, 9600));
  assert.ok(Math.abs(d) < 1.5, `level after the handover within 1.5 dB of the grid alone (${d.toFixed(2)} dB)`);
  const st = core.getState();
  assert.ok(cpp.crashLevel(clean, st.cur, st.prev) === 0, 'no crash term without wash');
});
