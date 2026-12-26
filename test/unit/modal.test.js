import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { eigh } from '../../src/modal/eigh.js';
import { probeOperators, solveModes, spmv } from '../../src/modal/modes.js';
import { skip } from '../engine.js';
import { cpuCore } from './helpers.js';

// the round drum's tension, probed from its kernel (one explicit step on spaced impulses): grid_tune.js probes the
// cymbals' stiffness the same way
const drum = INSTRUMENTS.drum, grid = buildGrid(drum, 28, 12, { shape: 'round' });
const ops = skip ? null : probeOperators(cpuCore(drum), { ...drum, modal: { operators: { B: { params: { c2: 1 }, sign: -1 } } } }, grid);
const modes = skip ? null : solveModes(ops.B, ops.B, grid);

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

test('modes: the probed operator is symmetric, and symmetry blocks give the same spectrum as a full solve', { skip }, () => {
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
