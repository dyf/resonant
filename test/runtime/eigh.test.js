/**
 * The C++ runtime's eigensolver (runtime/src/eigh.cpp): A V = V lambda, V orthonormal, lambda ascending; and to the bit
 * as the JavaScript's, frozen before it went (test/fixtures/eigh.json). Needs npm run runtime.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rt, skip, f64, eigh } from '../engine.js';
import { frozen } from '../fixtures/frozen.js';

const lcg = (seed) => { let s = seed; return () => ((s = (s * 16807) % 2147483647) / 2147483647) - 0.5; };

test('hypot is V8\'s, to the bit', { skip }, () => {
  const r = lcg(3), p = rt._malloc(8 * 8);
  for (let t = 0; t < 20000; t++) {
    const n = 2 + (t % 6), v = Array.from({ length: n }, () => r() * 10 ** Math.round(r() * 40));
    if (t % 7 === 0) v[1] = 1;
    f64(p, n).set(v);
    const a = Math.hypot(...v), b = rt._rs_hypot(p, n);
    if (!Object.is(a, b)) assert.fail(`hypot(${v}): ${b} vs ${a}`);
  }
  rt._free(p);
});

test('the eigensolver: random and degenerate symmetric matrices', { skip }, () => {
  const r = lcg(7);
  const cases = [];
  for (const n of [1, 2, 5, 40, 97]) {
    const A = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) A[i * n + j] = A[j * n + i] = r();
    cases.push([`random ${n}`, A, n]);
  }
  // repeated eigenvalues: a rotated block-diagonal (I, 2I, 2I, -I) and a zero matrix
  const n = 12, D = new Float64Array(n * n), Q = new Float64Array(n * n);
  for (let i = 0; i < n; i++) D[i * n + i] = [1, 2, 2, -1][i % 4];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Q[i * n + j] = i === j ? 1 : 0;
  for (let i = 0; i + 1 < n; i++) { const c = Math.cos(0.3 * i), s = Math.sin(0.3 * i); for (let k = 0; k < n; k++) { const a = Q[k * n + i], b = Q[k * n + i + 1]; Q[k * n + i] = c * a - s * b; Q[k * n + i + 1] = s * a + c * b; } }
  const QD = new Float64Array(n * n), A = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) QD[i * n + j] = Q[i * n + j] * D[j * n + j];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let s = 0; for (let k = 0; k < n; k++) s += QD[i * n + k] * Q[j * n + k]; A[i * n + j] = s; }
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) A[i * n + j] = A[j * n + i];
  cases.push(['degenerate', A, n], ['zero', new Float64Array(9), 3]);
  const check = frozen('eigh');
  for (const [what, M, m] of cases) {
    const { values, vectors } = eigh(M, m);
    check(what, { values, vectors });
    for (let k = 0; k < m; k++) {
      if (k) assert.ok(values[k] >= values[k - 1], `${what}: ascending`);
      for (let i = 0; i < m; i++) {
        let av = 0, vv = 0;
        for (let j = 0; j < m; j++) { av += M[i * m + j] * vectors[k * m + j]; vv += vectors[k * m + j] * vectors[i * m + j]; }
        assert.ok(Math.abs(av - values[k] * vectors[k * m + i]) < 1e-12, `${what}: A v = lambda v`);
        assert.ok(Math.abs(vv - (i === k ? 1 : 0)) < 1e-12, `${what}: orthonormal`);
      }
    }
  }
});
