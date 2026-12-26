/**
 * The C++ runtime's mode shapes (runtime/src/modes.cpp) against src/modal (docs/native.md, step 3, module 5). Needs
 * npm run runtime. Everything must agree to the bit: the eigensolver on random matrices, and the modes for every kind
 * of mirror symmetry.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { eigh } from '../../src/modal/eigh.js';
import { solveModes } from '../../src/modal/modes.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();
const specIndex = (id) => { for (let s = 0; s < rt._rs_spec_count(); s++) if (rt.UTF8ToString(rt._rs_spec_id(s)) === id) return s; return -1; };

function put(arr, T = Float32Array) {
  const p = rt._malloc(arr.length * T.BYTES_PER_ELEMENT || 8);
  new T(rt.HEAPU8.buffer, p, arr.length).set(arr);
  return p;
}
const f32 = (p, n) => new Float32Array(rt.HEAPU8.buffer, p, n);
const f64 = (p, n) => new Float64Array(rt.HEAPU8.buffer, p, n);
const i32 = (p, n) => new Int32Array(rt.HEAPU8.buffer, p, n);

/** Every element the same (Object.is: -0 and NaN too). */
function same(a, b, what) {
  assert.equal(a.length, b.length, `${what}: length`);
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) assert.fail(`${what}[${i}]: ${b[i]} (C++) vs ${a[i]} (JS)`);
}

const lcg = (seed) => { let s = seed; return () => ((s = (s * 16807) % 2147483647) / 2147483647) - 0.5; };

function cppGrid(s, grid, shape) {
  const sh = rt.stringToNewUTF8(shape ?? 'default'), g = rt._rs_grid_new(s, grid.G, grid.R, sh);
  rt._free(sh);
  return g;
}
function csrToCpp(M) {
  const p = put(M.ptr, Int32Array), c = put(M.col, Int32Array), v = put(M.val, Float64Array);
  const h = rt._rs_csr_new(M.n, p, c, v);
  [p, c, v].forEach((q) => rt._free(q));
  return h;
}
function sameModes(m, h, what) {
  assert.equal(rt.UTF8ToString(rt._rs_modes_symmetry(h)), m.symmetry, `${what}: symmetry`);
  assert.equal(rt._rs_modes_size(h, 0), m.count, `${what}: count`);
  assert.equal(rt._rs_modes_size(h, 1), m.NI, `${what}: cells`);
  same(m.lambda, f64(rt._rs_modes_data(h, 0), m.count), `${what}: lambda`);
  same(m.ell, f64(rt._rs_modes_data(h, 1), m.count), `${what}: ell`);
  same(m.phi, f32(rt._rs_modes_data(h, 2), m.count * m.NI), `${what}: phi`);
}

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

/** The 5-point Laplacian (negated) over a grid's inside cells, as CSR; ax weighs the x neighbours, bump one cell. */
function laplacian(grid, { ax = 1, bump = -1 } = {}) {
  const { G, ix } = grid, at = new Map(Array.from(ix, (k, n) => [k, n])), ptr = [0], col = [], val = [];
  ix.forEach((k, n) => {
    const row = [[n, 2 * ax + 2 + (n === bump ? 0.37 : 0)]];
    for (const [d, w] of [[-G, 1], [-1, ax], [1, ax], [G, 1]]) if (at.has(k + d)) row.push([at.get(k + d), -w]);
    row.sort((a, b) => a[0] - b[0]);
    for (const [c, v] of row) { col.push(c); val.push(v); }
    ptr.push(col.length);
  });
  return { n: ix.length, ptr: Int32Array.from(ptr), col: Int32Array.from(col), val: Float64Array.from(val) };
}

test('modes agree for every kind of mirror symmetry', { skip }, () => {
  const drum = INSTRUMENTS.drum, s = specIndex('drum'), seen = new Set();
  const cases = [['round', {}], ['square', {}], ['star', {}], ['heart', {}], ['round', { ax: 1.3 }], ['round', { bump: 'off-axis' }]];
  for (const [shape, opt] of cases) {
    const grid = buildGrid(drum, 24, 10, { ...defaultsFor(drum), shape });
    if (opt.bump === 'off-axis') opt.bump = grid.ix.findIndex((k) => { const i = k % 24, j = (k / 24) | 0; return i !== j && i !== 23 - j && i !== 12 && j !== 12 && i > 13 && j > 15; });
    const B = laplacian(grid, opt), m = solveModes(B, B, grid), g = cppGrid(s, grid, shape), hB = csrToCpp(B);
    const h = rt._rs_solve(hB, hB, g, Infinity);
    sameModes(m, h, `${shape} ${JSON.stringify(opt)}`);
    seen.add(m.symmetry);
    const cut = m.lambda[m.count >> 1], h2 = rt._rs_solve(hB, hB, g, cut);
    sameModes(solveModes(B, B, grid, { lambdaMax: cut }), h2, `${shape}, up to ${cut}`);
    [h, h2].forEach((q) => rt._rs_modes_free(q));
    rt._rs_csr_free(hB); rt._rs_grid_free(g);
  }
  for (const sym of ['xyt', 'xy', 'x', 'none']) assert.ok(seen.has(sym), `covered ${sym} (${[...seen]})`);
});
