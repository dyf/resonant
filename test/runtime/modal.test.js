/**
 * The C++ runtime's mode shapes, bank, policy and modal engine (runtime/src/modes.cpp, coupling.cpp, modal.cpp)
 * against src/modal and src/engine/coupling.js (docs/native.md, step 3, module 5). Needs npm run runtime.
 *
 * Everything must agree to the bit: the eigensolver on random matrices, the operators probed from the cymbal's own
 * kernels, the modes for every kind of mirror symmetry, the stress modes, the coefficient tables, the energies the
 * policy weighs and its answers, and the modal engine playing a script of hits, changes of parameters and step
 * length, and hand-overs to and from the grid.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { makeExcitation, addHit, advance } from '../../src/engine/params.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { eigh } from '../../src/modal/eigh.js';
import { probeOperators, solveModes } from '../../src/modal/modes.js';
import { lambdaBound, makeBank } from '../../src/modal/bank.js';
import { ModalEngine } from '../../src/modal/engine.js';
import { needsGrid, crashLevel, canUseModes } from '../../src/modal/policy.js';
import { airyModes, couplingEnergy, linearEnergy } from '../../src/engine/coupling.js';
import { cpuCore, wasmInstance } from '../unit/helpers.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();
const specIndex = (id) => { for (let s = 0; s < rt._rs_spec_count(); s++) if (rt.UTF8ToString(rt._rs_spec_id(s)) === id) return s; return -1; };
const F = { finger: 0, fx: 1, fy: 2, frad: 3, press: 4, rub: 5, mk: 6, seed: 7, samp: 8 };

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

/** Move the C++ excitation on as a core's run moves the JavaScript one (packing a block it then drops). */
function packed(s, cx, Pj, names, K, k, fs) {
  const p = put(names.map((n) => Pj[n]), Float64Array), blk = rt._malloc(rt._rs_layout_size(s));
  rt._rs_pack(s, cx, p, K, k, fs, blk);
  rt._free(p); rt._free(blk);
}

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
function sameCsr(M, h, what) {
  assert.equal(rt._rs_csr_size(h, 0), M.n, `${what}: rows`);
  const nnz = rt._rs_csr_size(h, 1);
  same(M.ptr, i32(rt._rs_csr_data(h, 0), M.n + 1), `${what}: ptr`);
  same(M.col, i32(rt._rs_csr_data(h, 1), nnz), `${what}: col`);
  same(M.val, f64(rt._rs_csr_data(h, 2), nnz), `${what}: val`);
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

/** The cymbal set up on both sides: probed operators, modes, stress modes. */
const cymbal = INSTRUMENTS.cymbal;
let shared = null;
function cymbalSetup() {
  if (shared) return shared;
  const s = specIndex('cymbal'), ui = defaultsFor(cymbal), grid = buildGrid(cymbal, cymbal.grid.cpu.G, cymbal.grid.cpu.R, ui);
  const ops = probeOperators(cpuCore(cymbal), cymbal, grid), lmax = lambdaBound(cymbal);
  const modes = solveModes(ops.B, ops.L, grid, { lambdaMax: lmax });
  const airy = airyModes(ops.L, grid, cymbal.coupling.airyModes, 'vk');
  const g = cppGrid(s, grid), core = rt._rs_core_new(s), hops = rt._rs_probe(core, g);
  rt._rs_core_free(core);
  const nm = rt.stringToNewUTF8('B'), nl = rt.stringToNewUTF8('L');
  const hB = rt._rs_ops_get(hops, nm), hL = rt._rs_ops_get(hops, nl);
  rt._free(nm); rt._free(nl);
  const hm = rt._rs_solve(hB, hL, g, rt._rs_lambda_bound(s)), ha = rt._rs_airy(hL, g, cymbal.coupling.airyModes, 2);
  return (shared = { s, ui, grid, ops, lmax, modes, airy, g, hops, hB, hL, hm, ha });
}

test('the cymbal: probed operators, bound, modes and stress modes agree', { skip }, () => {
  const { s, grid, ops, lmax, modes, airy, hops, hB, hL, hm, ha, g } = cymbalSetup();
  assert.ok(hops && hB && hL, 'probed B and L');
  sameCsr(ops.B, hB, 'B');
  sameCsr(ops.L, hL, 'L');
  assert.ok(Object.is(rt._rs_lambda_bound(s), lmax), 'lambda bound');
  assert.equal(modes.symmetry, 'xyt');
  assert.ok(modes.count > 100, `${modes.count} modes`);
  sameModes(modes, hm, 'modes');
  assert.equal(rt._rs_airy_na(ha), airy.na, 'stress modes');
  same(airy.psi, f32(rt._rs_airy_psi(ha), airy.na * airy.NI), 'stress modes (psi)');
  // other numbers wanted: some land inside a degenerate pair, which is never split
  const grown = [];
  for (const want of [1, 2, 3, 4, 5, 6, 7, 9]) {
    const a = airyModes(ops.L, grid, want, 'vk'), h = rt._rs_airy(hL, g, want, 2);
    assert.equal(rt._rs_airy_na(h), a.na, `stress modes, ${want} wanted`);
    same(a.psi, f32(rt._rs_airy_psi(h), a.na * a.NI), `stress modes, ${want} wanted (psi)`);
    if (a.na > want) grown.push(want);
    rt._rs_airy_free(h);
  }
  assert.ok(grown.length, 'some wants complete a degenerate pair');
  const st = rt._rs_airy(hL, g, 8, 1);
  assert.equal(rt._rs_airy_na(st), 0, 'stretching wants none');
  rt._rs_airy_free(st);
  assert.equal(grid.ix.length, modes.NI);
});

test('the coefficient tables agree', { skip }, () => {
  const { s, grid, modes, hm } = cymbalSetup();
  const names = cymbal.params, P = put(new Array(names.length).fill(0), Float64Array);
  for (const [ui, K0, fs] of [[{}, 5, 48000], [{ tension: 0.1, damp: 0.9 }, 3, 44100], [{ tension: 1, damp: 0 }, 8, 32000], [{ tension: 0.5, damp: 0.4 }, 0, 40000]]) {
    const K = K0 || cymbal.steps({ ...defaultsFor(cymbal), ...ui }, fs, grid.R);
    const pj = cymbal.setParams({ ...defaultsFor(cymbal), ...ui }, fs, K, grid.R), b = makeBank(modes, cymbal.modal.coef(pj), K, fs);
    f64(P, names.length).set(names.map((n) => pj[n]));
    const h = rt._rs_bank(hm, s, P, K, fs), what = `${JSON.stringify(ui)} K=${K} fs=${fs}`, M = b.M;
    assert.equal(rt._rs_bank_m(h), M, `${what}: modes`);
    assert.ok(M > 10, `${what}: ${M} modes`);
    same(b.C, f32(rt._rs_bank_data(h, 0), 6 * M), `${what}: C`);
    same(b.kin, f32(rt._rs_bank_data(h, 1), 2 * K * M), `${what}: kin`);
    same(b.kout, f32(rt._rs_bank_data(h, 2), K * M), `${what}: kout`);
    same(b.cos, f32(rt._rs_bank_data(h, 3), M), `${what}: cos`);
    same(b.inv, f32(rt._rs_bank_data(h, 4), M), `${what}: inv`);
    rt._rs_bank_free(h);
  }
  rt._free(P);
});

const RATE = 48000, K = 5;

test('the energies and the policy agree on grid states', { skip }, () => {
  const { s, grid, ops, airy, hB, ha, g, hL } = cymbalSetup(), G = grid.G, NN = grid.NN, names = cymbal.params;
  const stretch = airyModes(null, grid, 0, 'stretch'), hs = rt._rs_airy(hL, g, 0, 1);
  const P = cymbal.setParams({ ...defaultsFor(cymbal), wash: 0.7 }, RATE, K, grid.R), clean = { ...P, vk: 0 };
  const pP = put(names.map((n) => P[n]), Float64Array), pC = put(names.map((n) => clean[n]), Float64Array);
  const core = cpuCore(cymbal);
  core.setup(grid); core.setAiry(stretch);
  const ex = makeExcitation(), cx = rt._rs_ex_new();
  ex.mk = grid.ix[100]; rt._rs_ex_set(cx, F.mk, ex.mk);
  const hit = { x: G / 2 + 2, y: G / 2 - 1, w: 0.6, amp: 0.5, durS: 6 };
  addHit(ex, hit, 10); rt._rs_add_hit(cx, hit.x, hit.y, hit.w, hit.amp, hit.durS, 10);
  let checked = 0;
  const answers = new Set();
  for (let b = 0; b < 60; b++) {
    const k = [128, 7, 300][b % 3];
    for (const [Pj, pp] of [[P, pP], [clean, pC]]) {
      assert.equal(rt._rs_needs_grid(s, pp, cx, k), needsGrid(cymbal, Pj, ex, k) ? 1 : 0, `batch ${b}: needs the grid`);
    }
    if (b === 20) { ex.finger = true; rt._rs_ex_set(cx, F.finger, 1); }
    if (b === 24) { ex.finger = false; rt._rs_ex_set(cx, F.finger, 0); }
    core.run(k, P, ex, K, RATE);
    packed(s, cx, P, names, K, k, RATE);
    assert.equal(rt._rs_ex_get(cx, F.samp), ex.samp);
    const st = core.getState(), pu = put(st.cur), pv = put(st.prev), what = `batch ${b}`;
    assert.ok(Object.is(rt._rs_linear_energy(hB, P.mu2, g, pu, pv), linearEnergy(ops.B, P.mu2, grid, st.cur, st.prev)), `${what}: linear energy`);
    for (const [a, h, name] of [[airy, ha, 'von Karman'], [stretch, hs, 'stretching']]) {
      assert.ok(Object.is(rt._rs_coupling_energy(h, g, pu, P.vk), couplingEnergy(a, grid, st.cur, P.vk)), `${what}: ${name} energy`);
      const ctx = { airy: a, B: ops.B };
      assert.ok(Object.is(rt._rs_crash_level(s, pP, g, pu, pv, h, hB), crashLevel(cymbal, P, grid, st.cur, st.prev, ctx)), `${what}: ${name} crash level`);
      const since = b * 0.004;
      for (const [Pj, pp] of [[P, pP], [clean, pC]]) {
        const yes = canUseModes(cymbal, Pj, grid, ex, st.cur, st.prev, since, k, ctx);
        assert.equal(rt._rs_can_use_modes(s, pp, g, cx, pu, pv, since, k, h, hB), yes ? 1 : 0, `${what}: ${name} can use modes`);
        answers.add(`${yes}`);
      }
      checked++;
    }
    assert.equal(rt._rs_crash_level(s, pP, g, pu, pv, 0, hB), 0, 'no stress modes: no crash');
    rt._free(pu); rt._free(pv);
  }
  assert.ok(checked > 100);
  assert.equal(answers.size, 2, 'the policy said both yes and no');
  rt._rs_airy_free(hs); rt._rs_ex_free(cx); rt._free(pP); rt._free(pC); core.close();
});

test('the modal engine plays the same, and hands over to and from the grid alike', { skip }, () => {
  const { s, ui, grid, ops, modes, airy, g, hops, hm, ha } = cymbalSetup(), G = grid.G, NN = grid.NN, names = cymbal.params;
  const js = new ModalEngine(wasmInstance(), cymbal), c = rt._rs_modal_new(s);
  js.setModes(modes, grid, ops, airy);
  rt._rs_modal_set_modes(c, hm, g, hops, ha);
  const ex = makeExcitation(), cx = rt._rs_ex_new(), out = rt._malloc(4 * 10000);
  const setP = (Pj, k = K, fs = RATE) => { js.setParams(Pj, k, fs); const p = put(names.map((n) => Pj[n]), Float64Array); rt._rs_modal_set_params(c, p, k, fs); rt._free(p); };
  const hit = (h, at) => { addHit(ex, h, at); rt._rs_add_hit(cx, h.x, h.y, h.w, h.amp, h.durS, at); };
  const P0 = cymbal.setParams({ ...ui, wash: 0.4 }, RATE, K, grid.R), P1 = cymbal.setParams({ ...ui, tension: 0.15, wash: 0.4 }, RATE, K, grid.R);
  setP(P0);
  const mk = grid.ix[Math.floor(grid.ix.length * 0.37)];
  js.setMic(mk); rt._rs_modal_set_mic(c, mk);
  assert.equal(rt._rs_modal_count(c), js.count, 'modes in the bank');

  const sameXY = (what) => {
    same(js.f32('x', modes.count), f32(rt._rs_modal_xy(c, 0), modes.count), `${what}: x`);
    same(js.f32('y', modes.count), f32(rt._rs_modal_xy(c, 1), modes.count), `${what}: y`);
  };
  const sameField = (decay, what) => {
    const f = js.field(decay), pu = rt._malloc(4 * NN), pe = rt._malloc(4 * NN);
    rt._rs_modal_field(c, decay, pu, pe);
    same(f.u, f32(pu, NN), `${what}: field`); same(f.e, f32(pe, NN), `${what}: glow`);
    rt._free(pu); rt._free(pe);
  };
  let samp = 0, peak = 0;
  const play = (n, what) => {
    const a = js.run(n, ex).slice(), got = rt._rs_modal_run(c, n, cx, out);
    assert.equal(got, n, `${what}: samples`);
    const o = f32(out, n);
    for (let i = 0; i < n; i++) { peak = Math.max(peak, Math.abs(a[i])); if (!Object.is(o[i], a[i])) assert.fail(`${what}: sample ${i}: ${o[i]} vs ${a[i]}`); }
    advance(ex, n, RATE); rt._rs_advance(cx, n, RATE);
    samp += n;
  };
  // widths in cells: 0.6 (below the least, 0.7), 1.1, 2.3, ...
  const hits = [[3, 0.5, 0.6], [40, 0.3, 1.1], [41, 0.2, 2.3], [700, 0.4, 0.96], [705, 0.1, 0.24], [706, 0.2, 1.37], [707, 0.3, 0.6], [708, 0.25, 0.72]];
  hits.forEach(([at, amp, w], i) => hit({ x: G / 2 + 3 * Math.cos(i) + 0.3, y: G / 2 + 3 * Math.sin(i), w, amp, durS: 8 + i }, at));
  const sizes = [128, 37, 256, 1, 90, 5000, 333];
  for (let b = 0; b < 30; b++) {
    if (b === 8) {
      const before = js.count;
      setP(P1);
      assert.ok(js.count !== before, `the bank changes size (${before} to ${js.count})`);
      assert.equal(rt._rs_modal_count(c), js.count, 'modes in the bank after the change');
    }
    if (b === 12) { hit({ x: G / 2 - 2, y: G / 2 + 1, w: 1.2, amp: 0.4, durS: 300 }, samp + 5); }
    if (b === 13) setP(P0);                                 // more modes, during a hit
    if (b === 16) { setP(P0, 4, 44100); js.retime(1.2); rt._rs_modal_retime(c, 1.2); }
    play(sizes[b % sizes.length], `batch ${b}`);
    if (b % 5 === 0) { sameXY(`batch ${b}`); sameField(0.97, `batch ${b}`); }
  }
  assert.ok(peak > 1e-5 && Number.isFinite(peak), `made a sound (${peak})`);

  // to the grid: displacement, carried Laplacian, glow, and the coupling's variable
  const a = js.toGrid(), h = rt._rs_modal_to_grid(c), lp = rt.stringToNewUTF8('lp');
  same(a.cur, f32(rt._rs_gridstate_data(h, 0, 0), NN), 'to the grid: now');
  same(a.prev, f32(rt._rs_gridstate_data(h, 1, 0), NN), 'to the grid: before');
  same(a.e, f32(rt._rs_gridstate_data(h, 2, 0), NN), 'to the grid: glow');
  same(a.carries.lp, f32(rt._rs_gridstate_data(h, 3, lp), NN), 'to the grid: carried Laplacian');
  assert.ok(Object.is(rt._rs_gridstate_r(h), a.r), `to the grid: r ${rt._rs_gridstate_r(h)} vs ${a.r}`);
  rt._free(lp); rt._rs_gridstate_free(h);

  // from the grid: a grid core plays on from there, then the modes take over again, with its glow
  const core = cpuCore(cymbal);
  core.setup(grid); core.setAiry(airy);
  core.setState({ cur: a.cur, prev: a.prev, carries: a.carries, e: a.e });
  ex.mk = mk;
  hit({ x: G / 2 + 1, y: G / 2 + 1, w: 1, amp: 0.3, durS: 10 }, samp + 2);
  for (let i = 0; i < 10; i++) { core.run(128, P0, ex, 4, 44100); packed(s, cx, P0, names, 4, 128, 44100); }
  assert.equal(rt._rs_ex_get(cx, F.samp), ex.samp);
  samp = ex.samp;
  const st = core.getState(), pc = put(st.cur), pp = put(st.prev), pe = put(core.state().e);
  js.fromGrid(st.cur, st.prev); rt._rs_modal_from_grid(c, pc, pp);
  js.setGlow(core.state().e); rt._rs_modal_set_glow(c, pe);
  [pc, pp, pe].forEach((q) => rt._free(q));
  sameXY('from the grid');
  sameField(1, 'from the grid');
  for (let b = 0; b < 12; b++) play(sizes[(b + 3) % sizes.length], `after the hand-over, batch ${b}`);
  sameXY('the end');

  js.reset(); rt._rs_modal_reset(c);
  sameXY('reset');
  rt._rs_modal_free(c); rt._rs_ex_free(cx); rt._free(out); core.close();
});

test('the cymbal at its GPU grid: operators, modes and stress modes agree', { skip }, () => {
  const s = specIndex('cymbal'), { G, R } = cymbal.grid.gpu, grid = buildGrid(cymbal, G, R, defaultsFor(cymbal));
  const ops = probeOperators(cpuCore(cymbal), cymbal, grid), modes = solveModes(ops.B, ops.L, grid, { lambdaMax: lambdaBound(cymbal) });
  const airy = airyModes(ops.L, grid, cymbal.coupling.airyModes, 'vk');
  const g = cppGrid(s, grid), core = rt._rs_core_new(s), hops = rt._rs_probe(core, g), nb = rt.stringToNewUTF8('B'), nl = rt.stringToNewUTF8('L');
  const hB = rt._rs_ops_get(hops, nb), hL = rt._rs_ops_get(hops, nl);
  sameCsr(ops.B, hB, 'B'); sameCsr(ops.L, hL, 'L');
  const hm = rt._rs_solve(hB, hL, g, rt._rs_lambda_bound(s)), ha = rt._rs_airy(hL, g, cymbal.coupling.airyModes, 2);
  assert.ok(modes.count > 1000, `${modes.count} modes`);
  sameModes(modes, hm, `G = ${G}`);
  assert.equal(rt._rs_airy_na(ha), airy.na);
  same(airy.psi, f32(rt._rs_airy_psi(ha), airy.na * airy.NI), 'stress modes');
  rt._free(nb); rt._free(nl); rt._rs_modes_free(hm); rt._rs_airy_free(ha); rt._rs_ops_free(hops); rt._rs_core_free(core); rt._rs_grid_free(g);
});
