/**
 * The C++ runtime's eigensolver (runtime/src/eigh.cpp) against src/modal/eigh.js, to the bit (docs/native.md, step 3,
 * module 5). Needs npm run runtime.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { eigh } from '../../src/modal/eigh.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

function put(arr, T = Float32Array) {
  const p = rt._malloc(arr.length * T.BYTES_PER_ELEMENT || 8);
  new T(rt.HEAPU8.buffer, p, arr.length).set(arr);
  return p;
}
const f64 = (p, n) => new Float64Array(rt.HEAPU8.buffer, p, n);

/** Every element the same (Object.is: -0 and NaN too). */
function same(a, b, what) {
  assert.equal(a.length, b.length, `${what}: length`);
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) assert.fail(`${what}[${i}]: ${b[i]} (C++) vs ${a[i]} (JS)`);
}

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

test('the eigensolver agrees: random and degenerate symmetric matrices', { skip }, () => {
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
  for (const [what, M, m] of cases) {
    const ref = eigh(M, m), pa = put(M, Float64Array), out = rt._rs_eigh(pa, m);
    same(ref.values, f64(out, m), `${what}: values`);
    same(ref.vectors, f64(out + 8 * m, m * m), `${what}: vectors`);
    rt._free(pa); rt._free(out);
  }
});
