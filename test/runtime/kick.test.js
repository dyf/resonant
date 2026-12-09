/**
 * The C++ runtime's assemblies and kick (runtime/src/assembly.cpp, kick.cpp) against src/parts and src/kick
 * (docs/native.md, step 3, module 6). Needs npm run runtime.
 *
 * Bit for bit: every assembly's block layout, the Bessel functions, the kick's and toms' models (modes, air,
 * coupling, coefficients, mics, room) over their controls, where strokes land, the close mic's turns, the drawing's
 * shapes, and the engine (the drum2 assembly's whole block) through strokes, held strokes, releases, retunings
 * that carry the motion over, and resets.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { cLayout } from '../../src/parts/assembly.js';
import { ASSEMBLIES } from '../../build/kit-data.js';
import { besselJAll } from '../../src/kick/bessel.js';
import { sin, cos, exp } from '../../src/engine/math.js';
import { kickModel, KICK_DEFAULTS, strikeWeights, micWeights, kickDisplay } from '../../src/kick/model.js';
import { KickEngine } from '../../src/kick/engine.js';
import { kick } from '../../src/instruments/kick.js';
import { tom } from '../../src/instruments/tom.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { buildGrid } from '../../src/engine/grid.js';
import { wasmInstance } from '../unit/helpers.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

const f32 = (p, n) => new Float32Array(rt.HEAPU8.buffer, p, n);
const f64 = (p, n) => new Float64Array(rt.HEAPU8.buffer, p, n);
const i32 = (p, n) => new Int32Array(rt.HEAPU8.buffer, p, n);
const u32 = (p, n) => new Uint32Array(rt.HEAPU8.buffer, p, n);
function put(arr, T = Float32Array) {
  const p = rt._malloc(arr.length * T.BYTES_PER_ELEMENT || 8);
  new T(rt.HEAPU8.buffer, p, arr.length).set(arr);
  return p;
}
const str = (s) => rt.stringToNewUTF8(s);
function cppGrid(grid) {
  const p = put(grid.ix, Uint32Array), g = rt._rs_grid_from(grid.G, grid.R, p, grid.ix.length);
  rt._free(p);
  return g;
}
function same(a, b, what) {
  assert.equal(b.length, a.length, `${what}: length`);
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) assert.fail(`${what}[${i}]: ${b[i]} (C++) vs ${a[i]} (JS)`);
}

test('the assemblies\' blocks are laid out alike', { skip }, () => {
  for (const a of ASSEMBLIES) {
    const L = cLayout(a), id = str(a.id), at = (n) => { const s = str(n), w = rt._rs_asm_word(id, s); rt._free(s); return w; };
    assert.equal(at('header'), L.header, `${a.id}: header`);
    for (const [n, w] of Object.entries(L.words)) assert.equal(at(n), w, `${a.id}: ${n}`);
    assert.equal(at('nothing'), -1);
    rt._free(id);
  }
});

test('the portable sin, cos and exp agree, and are those of fdlibm', { skip }, () => {
  let seed = 99;
  const r = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  // near multiples of pi/2 too, close enough that the reduction needs its second and third rounds
  const near = (d) => () => Math.round(r() * 200) * (Math.PI / 2) * (1 + r() * d);
  const args = [() => r() * 2, () => r() * 400, () => r() * 1e5, near(1e-6), near(1e-8), near(1e-15), () => r() * 1e-6, () => r() * 1400];
  const fns = [['sin', sin, 0, (x) => rt._rs_libm(0, x, 0)], ['cos', cos, 1, (x) => rt._rs_libm(1, x, 0)], ['exp', exp, 2, Math.exp]];
  for (const [name, f, i, fdlibm] of fns) for (const g of args) for (let t = 0; t < 5000; t++) {
    const x = name === 'exp' ? g() / 100 : g(), a = f(x);
    if (!Object.is(rt._rs_pmath(i, x), a)) assert.fail(`${name}(${x}): ${rt._rs_pmath(i, x)} (C++) vs ${a}`);
    if (!Object.is(fdlibm(x), a)) assert.fail(`${name}(${x}) is not fdlibm's: ${a} vs ${fdlibm(x)}`);
  }
  for (const x of [0, -0, 1, -1, 709.8, -745.2, Infinity, -Infinity, NaN]) for (const [name, f, i] of fns) assert.ok(Object.is(rt._rs_pmath(i, x), f(x)), `${name}(${x})`);
});

test('Bessel functions agree', { skip }, () => {
  const out = rt._malloc(8 * 64);
  for (const x of [0, 1e-9, 1e-4, 0.003, 0.02, 0.1, 0.5, 1, 2.404825557695773, 7.3, 33.3, 99.99, 250, 519.98, -3.7]) for (const M of [0, 1, 5, 41]) {
    rt._rs_bessel_all(x, M, out);
    same(besselJAll(x, M), f64(out, M + 1), `J(${x}), M ${M}`);
  }
  rt._free(out);
});

/** The C++ parameters from a kickModel argument (KICK_DEFAULTS filled in). */
function cppParams(p) {
  const h = rt._rs_kickp_new(), all = { ...KICK_DEFAULTS, ...p };
  for (const [k, v] of Object.entries(all)) {
    const name = str(k);
    if (Array.isArray(v) || v === null) {
      const list = v ?? [], q = put(list, Float64Array);
      assert.equal(rt._rs_kickp_list(h, name, q, list.length), 1, k);
      rt._free(q);
    } else assert.equal(rt._rs_kickp_set(h, name, v), 1, k);
    rt._free(name);
  }
  return h;
}

const ARRAYS = ['A1', 'A2', 'K1', 'K2', 'UD', 'UDH', 'LAM', 'KIN', 'VOL', 'W', 'TOP0', 'TOP', 'CW', 'B1', 'B2', 'CUDH', 'OUT', 'val'];
function sameModel(m, h, what) {
  const sizes = [m.M, m.Mb, m.Mr, m.NC, m.val.length, m.port ? 1 : 0, m.kept.length, m.ids.length];
  sizes.forEach((v, i) => assert.equal(rt._rs_kick_size(h, i), v, `${what}: size ${i}`));
  for (const n of ARRAYS) { const s = str(n); same(m[n], f32(rt._rs_kick_array(h, s), m[n].length), `${what}: ${n}`); rt._free(s); }
  same(m.rowPtr, i32(rt._rs_kick_index(h, 0), m.NC + 1), `${what}: rowPtr`);
  same(m.col, i32(rt._rs_kick_index(h, 1), m.col.length), `${what}: col`);
  const sc = { h: m.h, betaB: m.betaB, betaR: m.betaR, ...m.room, beaterMass: m.beaterMass, delay: m.front.delay, gain: m.front.gain };
  for (const [k, v] of Object.entries(sc)) { const s = str(k); assert.ok(Object.is(rt._rs_kick_scalar(h, s), v), `${what}: ${k} ${rt._rs_kick_scalar(h, s)} vs ${v}`); rt._free(s); }
  const KF = ['head', 'm', 'j', 'w', 'norm', 'Jm1', 'kin', 'reach', 'lam', 'vol'], CF = ['m', 's', 'p', 'w', 'Js', 'sk'];
  m.kept.forEach((md, i) => KF.forEach((f, k) => { if (!Object.is(rt._rs_kick_kept(h, i, k), md[f])) assert.fail(`${what}: mode ${i} ${f}: ${rt._rs_kick_kept(h, i, k)} vs ${md[f]}`); }));
  m.cav.forEach((c, i) => CF.forEach((f, k) => { if (!Object.is(rt._rs_kick_cav(h, i, k), c[f])) assert.fail(`${what}: air mode ${i} ${f}: ${rt._rs_kick_cav(h, i, k)} vs ${c[f]}`); }));
  m.ids.forEach((id, i) => assert.equal(rt.UTF8ToString(rt._rs_kick_id(h, i)), id, `${what}: id ${i}`));
}

/** Kick and tom models over their controls (and two rates), each built on both sides. */
const CASES = [
  ['defaults', {}, 48000],
  ['kick', kick.modelParams(defaultsFor(kick)), 48000],
  ['kick, 6" port, tight, muffled', kick.modelParams({ ...defaultsFor(kick), port: 6, tension: 0.9, damp: 0.8, reso: -0.6 }), 44100],
  ['kick, 4" port, slack', kick.modelParams({ ...defaultsFor(kick), port: 4, tension: 0.05, damp: 0 }), 48000],
  ['tom 10"', tom.modelParams({ ...defaultsFor(tom), size: 10 }), 48000],
  ['tom 16", tight', tom.modelParams({ ...defaultsFor(tom), size: 16, tension: 1, damp: 0.6 }), 44100],
];
const models = new Map();
function both(i) {
  if (!models.has(i)) {
    const [, p, fs] = CASES[i], hp = cppParams(p), h = rt._rs_kick_model(hp, fs);
    rt._rs_kickp_free(hp);
    models.set(i, { js: kickModel(p, fs), h });
  }
  return models.get(i);
}

test('the kick\'s and toms\' models agree', { skip }, () => {
  CASES.forEach(([what], i) => { const { js, h } = both(i); assert.ok(js.M > 100, `${what}: ${js.M} modes`); sameModel(js, h, what); });
  assert.ok(CASES.some((_, i) => both(i).js.port) && CASES.some((_, i) => both(i).js.P.topMic), 'covered a port and a close mic');
});

test('where strokes land, the close mic\'s turns and the drawing agree', { skip }, () => {
  for (let i = 0; i < CASES.length; i++) {
    const { js, h } = both(i), what = CASES[i][0];
    for (const f of [0, 0.05, 0.3, 0.3125, 0.37, 0.55, 0.8, 0.92, 1.3, -0.2]) same(strikeWeights(js, f), f32(rt._rs_strike_weights(h, f), js.M), `${what}: stroke at ${f}`);
    for (const phi of [0, 0.5, -2, 3.14159, 7, 2.2]) {
      const w = micWeights(js, phi), p = rt._rs_mic_weights(h, phi);
      if (!w) assert.equal(p, 0, `${what}: no close mic`); else same(w, f32(p, js.M), `${what}: close mic at ${phi}`);
    }
    const spec = what.startsWith('tom') ? tom : kick, { G, R } = spec.grid.cpu, grid = buildGrid(spec, G, R, {});
    const g = cppGrid(grid);
    for (const fmax of [500, 900]) {
      const d = kickDisplay(js, grid, fmax), hd = rt._rs_kick_display(h, g, fmax), n = rt._rs_kick_display_count(hd);
      same(d.idx, i32(rt._rs_kick_display_data(hd, 0), n), `${what}: display modes`);
      same(d.basis, f32(rt._rs_kick_display_data(hd, 1), d.basis.length), `${what}: display shapes`);
      rt._rs_kick_display_free(hd);
    }
    rt._rs_grid_free(g);
  }
});

/** The JavaScript engine's whole block. */
function jsBlock(e) {
  const c = e.c;
  let end = c.L.header;
  for (const n of c.L.arrays) end = Math.max(end, c.at[n] + ((c.sz[n] + 3) & ~3));
  return new Uint32Array(c.x.memory.buffer, c.base, end);
}
function sameBlock(js, c, what) {
  const words = rt._malloc(4), p = rt._rs_kicke_block(c, words), n = u32(words, 1)[0];
  rt._free(words);
  const a = jsBlock(js), b = u32(p, n);
  assert.equal(n, a.length, `${what}: block size`);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) assert.fail(`${what}: word ${i}: ${b[i]} vs ${a[i]}`);
}

test('the engine plays the same: strokes, holds, retunings, resets', { skip }, () => {
  for (const [spec, first, second] of [[kick, 1, 2], [tom, 4, 5]]) {
    const js = new KickEngine(wasmInstance()), c = rt._rs_kicke_new(), A = both(first), B = both(second);
    const ins = rt._malloc(4 * 10000), fro = rt._malloc(4 * 10000);
    let peak = 0, batch = 0;
    const play = (n) => {
      const o = js.run(n), what = `${spec.id} batch ${batch++} (${n})`;
      rt._rs_kicke_run(c, n, ins, fro);
      for (let i = 0; i < n; i++) {
        peak = Math.max(peak, Math.abs(o.inside[i]));
        if (!Object.is(f32(ins, n)[i], o.inside[i])) assert.fail(`${what}: inside ${i}: ${f32(ins, n)[i]} vs ${o.inside[i]}`);
        if (!Object.is(f32(fro, n)[i], o.front[i])) assert.fail(`${what}: front ${i}: ${f32(fro, n)[i]} vs ${o.front[i]}`);
      }
      if (batch % 4 === 0) sameBlock(js, c, what);
      assert.equal(rt._rs_kicke_holding(c), js.holding ? 1 : 0, `${what}: holding`);
      assert.ok(Object.is(rt._rs_kicke_beater(c, 0), js.beaterState.Fc) && Object.is(rt._rs_kicke_beater(c, 1), js.beaterState.zb), `${what}: beater`);
    };
    const weights = (w, set) => { if (!w) return; const p = put(w); set(p, w.length); rt._free(p); };
    js.setModel(A.js); rt._rs_kicke_set_model(c, A.h);
    sameBlock(js, c, `${spec.id}: loaded`);
    const b = spec.beater(0.55);
    js.setBeater(b); rt._rs_kicke_set_beater(c, b.K, b.p, b.lam);
    js.stroke(spec.speed(1)); rt._rs_kicke_stroke(c, spec.speed(1), 0);
    for (const n of [128, 37, 4096, 5000, 1, 256, 256, 256]) play(n);
    // a stroke elsewhere, the close mic turned, held, then released
    weights(strikeWeights(A.js, 0.6), (p, n) => { js.setKin(strikeWeights(A.js, 0.6)); rt._rs_kicke_set_kin(c, p, n); });
    weights(micWeights(A.js, 1.1), (p, n) => { js.setTop(micWeights(A.js, 1.1)); rt._rs_kicke_set_top(c, p, n); });
    js.stroke(spec.speed(0.6), spec.hold); rt._rs_kicke_stroke(c, spec.speed(0.6), spec.hold);
    for (let i = 0; i < 6; i++) play(512);
    js.release(); rt._rs_kicke_release(c);
    js.setOutside({ front: 0.7, top: 0.3 }); rt._rs_kicke_set_outside(c, 0.7, 0.3);
    for (let i = 0; i < 4; i++) play(700);
    // retuned while it rings: the motion carries over
    js.setModel(B.js); rt._rs_kicke_set_model(c, B.h);
    sameBlock(js, c, `${spec.id}: retuned`);
    for (let i = 0; i < 6; i++) play(333);
    js.stroke(spec.speed(0.3)); rt._rs_kicke_stroke(c, spec.speed(0.3), 0);
    js.release(); rt._rs_kicke_release(c);
    for (let i = 0; i < 4; i++) play(128);
    // the drawing
    const grid = buildGrid(spec, spec.grid.cpu.G, spec.grid.cpu.R, {}), d = kickDisplay(B.js, grid), NI = grid.ix.length;
    const g = cppGrid(grid);
    {
      const hd = rt._rs_kick_display(B.h, g, 500), out = rt._malloc(4 * NI);
      rt._rs_kicke_field(c, hd, out, NI);
      same(js.field(d, new Float32Array(NI)), f32(out, NI), `${spec.id}: field`);
      rt._free(out); rt._rs_kick_display_free(hd); rt._rs_grid_free(g);
    }
    js.reset(); rt._rs_kicke_reset(c);
    sameBlock(js, c, `${spec.id}: reset`);
    js.stroke(spec.speed(0.8)); rt._rs_kicke_stroke(c, spec.speed(0.8), 0);
    for (let i = 0; i < 3; i++) play(1024);
    assert.ok(peak > 1 && Number.isFinite(peak), `${spec.id} made a sound (${peak} Pa)`);
    rt._rs_kicke_free(c); rt._free(ins); rt._free(fro);
  }
});
