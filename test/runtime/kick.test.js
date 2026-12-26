/**
 * The C++ runtime's assemblies and kick (runtime/src/assembly.cpp, kick.cpp) against src/parts and src/kick
 * (docs/native.md, step 3, module 6). Needs npm run runtime.
 *
 * Bit for bit: every assembly's block layout, the Bessel functions, the kick's, toms' and snare's models (modes, air,
 * coupling, coefficients, mics, room, the wires) over their controls, where strokes land, the close mic's turns, the drawing's
 * shapes, and the engine (the whole block of the drum2 assembly, or the snare's snare2) through strokes, held strokes, releases, retunings
 * that carry the motion over, and resets: the engine as the JavaScript's played it, frozen (test/fixtures).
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
import { kick } from '../../src/instruments/kick.js';
import { tom } from '../../src/instruments/tom.js';
import { snare } from '../../src/instruments/snare.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { buildGrid } from '../../src/engine/grid.js';
import { frozen } from '../fixtures/frozen.js';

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

const ARRAYS = ['A1', 'A2', 'K1', 'K2', 'UD', 'UDH', 'LAM', 'KIN', 'VOL', 'W', 'TOP0', 'TOS0', 'TOP', 'TOS', 'CW', 'B1', 'B2', 'CUDH', 'OUT', 'val'];
function sameModel(m, h, what) {
  const sizes = [m.M, m.Mb, m.Mr, m.NC, m.val.length, m.port ? 1 : 0, m.kept.length, m.ids.length];
  sizes.forEach((v, i) => assert.equal(rt._rs_kick_size(h, i), v, `${what}: size ${i}`));
  for (const n of ARRAYS) { const s = str(n); same(m[n], f32(rt._rs_kick_array(h, s), m[n].length), `${what}: ${n}`); rt._free(s); }
  same(m.rowPtr, i32(rt._rs_kick_index(h, 0), m.NC + 1), `${what}: rowPtr`);
  same(m.col, i32(rt._rs_kick_index(h, 1), m.col.length), `${what}: col`);
  const sc = { h: m.h, betaB: m.betaB, betaR: m.betaR, stretch: m.stretch, ...m.room, beaterMass: m.beaterMass, delay: m.front.delay, gain: m.front.gain };
  for (const [k, v] of Object.entries(sc)) { const s = str(k); assert.ok(Object.is(rt._rs_kick_scalar(h, s), v), `${what}: ${k} ${rt._rs_kick_scalar(h, s)} vs ${v}`); rt._free(s); }
  const KF = ['head', 'm', 'j', 'w', 'norm', 'Jm1', 'kin', 'reach', 'lam', 'vol', 'sg'], CF = ['m', 's', 'p', 'w', 'Js', 'sk', 'sg'];
  m.kept.forEach((md, i) => KF.forEach((f, k) => { if (!Object.is(rt._rs_kick_kept(h, i, k), md[f])) assert.fail(`${what}: mode ${i} ${f}: ${rt._rs_kick_kept(h, i, k)} vs ${md[f]}`); }));
  m.cav.forEach((c, i) => CF.forEach((f, k) => { if (!Object.is(rt._rs_kick_cav(h, i, k), c[f])) assert.fail(`${what}: air mode ${i} ${f}: ${rt._rs_kick_cav(h, i, k)} vs ${c[f]}`); }));
  m.ids.forEach((id, i) => assert.equal(rt.UTF8ToString(rt._rs_kick_id(h, i)), id, `${what}: id ${i}`));
  // the snare's own: the floor and the wires
  const scalar = (k) => { const s = str(k); try { return rt._rs_kick_scalar(h, s); } finally { rt._free(s); } }, w = m.wires;
  assert.equal(scalar('floorDelay'), m.floorDelay, `${what}: floorDelay`);
  assert.deepEqual([8, 9, 10, 11, 12, 13].map((i) => rt._rs_kick_size(h, i)), w ? [w.QP, w.NV, ...w.ends] : [0, 0, 0, 0, 0, 0], `${what}: the wires' sizes`);
  if (!w) return;
  for (const n of ['WV', 'FQ', 'GG', 'GS', 'wc', 'wp']) { const s = str(n); same(w[n], f32(rt._rs_kick_array(h, s), w[n].length), `${what}: the wires' ${n}`); rt._free(s); }
  for (const k of ['im', 'kc', 'dck', 'wloss', 'wbend']) assert.ok(Object.is(scalar(k), w[k]), `${what}: the wires' ${k} ${scalar(k)} vs ${w[k]}`);
}

/** Kick and tom models over their controls (and two rates), each built on both sides. */
const CASES = [
  ['defaults', {}, 48000],
  ['kick', kick.modelParams(defaultsFor(kick)), 48000],
  ['kick, 6.7" port, tight, muffled', kick.modelParams({ ...defaultsFor(kick), port: 6.7, tension: 0.9, damp: 0.8, reso: -0.6 }), 44100],
  ['kick, 4" port, slack', kick.modelParams({ ...defaultsFor(kick), port: 4, tension: 0.05, damp: 0 }), 48000],
  ['tom 12" with all of its physics', { ...tom.modelParams({ ...defaultsFor(tom), size: 12 }), whole: 1, lugSpread: 0.25, lugTurn: 1.1, mount: [0.07, 2.7, 3.6], hfDb: 120, hfLevel: 1300, friction: 0.002 }, 48000],
  ['tom 10"', tom.modelParams({ ...defaultsFor(tom), size: 10 }), 48000],
  ['tom 16", tight', tom.modelParams({ ...defaultsFor(tom), size: 16, tension: 1, damp: 0.6 }), 44100],
  ['snare', snare.modelParams(defaultsFor(snare)), 48000],
  ['snare, as the page plays it, loose wires', { ...snare.modelParams({ ...defaultsFor(snare), wires: 0, reso: 0.1, kmic: 'top' }), fmaxR: 6000 }, 44100],
  ['snare, thrown off, tight', snare.modelParams({ ...defaultsFor(snare), snares: 0, tension: 1, damp: 0.5 }), 48000],
  ['the simpler drum', { fB: 63, fR: 67, portR: 0.0508, topMic: [0.18, 0.03, 0], mic: [0.05, 0, 0.03] }, 48000],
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
    for (const f of [0, 0.05, 0.3, 0.3125, 0.37, 0.55, 0.8, 0.92, 1.3, -0.2]) for (const phi of [0, 2.5, -1.1]) same(strikeWeights(js, f, phi), f32(rt._rs_strike_weights(h, f, phi), js.M), `${what}: stroke at ${f}, ${phi}`);
    for (const phi of [0, 0.5, -2, 3.14159, 7, 2.2]) {
      const w = micWeights(js, phi), p = rt._rs_mic_weights(h, phi);
      if (!w) assert.equal(p, 0, `${what}: no close mic`); else same(w, f32(p, 2 * js.M), `${what}: close mic at ${phi}`);
    }
    const spec = what.startsWith('tom') ? tom : what.startsWith('snare') ? snare : kick, { G, R } = spec.grid.cpu, grid = buildGrid(spec, G, R, {});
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

/** The engine's whole block (its assembly's), to check. */
function block(c) {
  const words = rt._malloc(4), p = rt._rs_kicke_block(c, words), n = u32(words, 1)[0];
  rt._free(words);
  return u32(p, n).slice();
}

// the engine, frozen: what the JavaScript engine (src/kick/engine.js, now gone) produced for these inputs
test('the engine plays as the JavaScript did: strokes, holds, retunings, resets', { skip }, () => {
  const check = frozen('kick-engine');
  let run = 0;
  for (const [spec, first, second] of [[kick, 1, 2], [tom, 5, 6], [snare, 7, 8], [snare, 8, 9]]) {
    const c = rt._rs_kicke_new(), A = both(first), B = both(second), id = run++ < 3 ? spec.id : `${spec.id}, its wires then thrown off`;
    const ins = rt._malloc(4 * 10000), fro = rt._malloc(4 * 10000);
    let peak = 0, batch = 0;
    const play = (n) => {
      const what = `${id} batch ${batch++} (${n})`;
      rt._rs_kicke_run(c, n, ins, fro);
      const inside = f32(ins, n).slice();
      for (const x of inside) peak = Math.max(peak, Math.abs(x));
      check(`${what}: inside`, inside);
      check(`${what}: front`, f32(fro, n).slice());
      if (batch % 4 === 0) check(`${what}: block`, block(c));
      check(`${what}: holding, beater`, [rt._rs_kicke_holding(c), rt._rs_kicke_beater(c, 0), rt._rs_kicke_beater(c, 1)]);
    };
    const weights = (w, set) => { if (!w) return; const p = put(w); set(p, w.length); rt._free(p); };
    rt._rs_kicke_set_model(c, A.h);
    check(`${id}: loaded`, block(c));
    const b = spec.beater(0.55);
    rt._rs_kicke_set_beater(c, b.K, b.p, b.lam);
    rt._rs_kicke_stroke(c, spec.speed(1), 0);
    for (const n of [128, 37, 4096, 5000, 1, 256, 256, 256]) play(n);
    // a stroke elsewhere, the close mic turned, held, then released
    weights(strikeWeights(A.js, 0.6), (p, n) => rt._rs_kicke_set_kin(c, p, n));
    weights(micWeights(A.js, 1.1), (p, n) => rt._rs_kicke_set_top(c, p, n));
    rt._rs_kicke_stroke(c, spec.speed(0.6), spec.hold);
    for (let i = 0; i < 6; i++) play(512);
    rt._rs_kicke_release(c);
    rt._rs_kicke_set_outside(c, 0.7, 0.3);
    for (let i = 0; i < 4; i++) play(700);
    // retuned while it rings: the motion carries over
    rt._rs_kicke_set_model(c, B.h);
    check(`${id}: retuned`, block(c));
    for (let i = 0; i < 6; i++) play(333);
    rt._rs_kicke_stroke(c, spec.speed(0.3), 0);
    rt._rs_kicke_release(c);
    for (let i = 0; i < 4; i++) play(128);
    // the drawing
    const grid = buildGrid(spec, spec.grid.cpu.G, spec.grid.cpu.R, {}), NI = grid.ix.length;
    const g = cppGrid(grid);
    {
      const hd = rt._rs_kick_display(B.h, g, 500), out = rt._malloc(4 * NI);
      rt._rs_kicke_field(c, hd, out, NI);
      check(`${id}: field`, f32(out, NI).slice());
      rt._free(out); rt._rs_kick_display_free(hd); rt._rs_grid_free(g);
    }
    rt._rs_kicke_reset(c);
    check(`${id}: reset`, block(c));
    rt._rs_kicke_stroke(c, spec.speed(0.8), 0);
    for (let i = 0; i < 3; i++) play(1024);
    assert.ok(peak > 1 && Number.isFinite(peak), `${id} made a sound (${peak} Pa)`);
    rt._rs_kicke_free(c); rt._free(ins); rt._free(fro);
  }
});