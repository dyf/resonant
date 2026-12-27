import { test } from 'node:test';
import assert from 'node:assert/strict';
import { eigh } from '../../src/modal/eigh.js';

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
