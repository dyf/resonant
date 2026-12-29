/**
 * The C++ runtime's assemblies and two-head drums (runtime/src/assembly.cpp, drum_model.cpp). Needs npm run runtime.
 *
 * To the bit: every assembly's block layout, against the build's; and as the JavaScript had them, frozen before it went
 * (test/fixtures/kick.json, kick-engine.json): the kick's, toms' and snare's models (modes, air, coupling, coefficients,
 * mics, room, the wires) over their controls, where strokes land, the close mic's turns, the drawing's shapes, and the
 * engine (the whole block of the drum2 assembly, or the snare's snare2) through strokes, held strokes, releases,
 * retunings that carry the motion over, and resets.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { cLayout } from '../../src/parts/assembly.js';
import { ASSEMBLIES } from '../../build/kit-data.js';
import { sin, cos, exp } from '../../src/engine/math.js';
import { kick } from '../../src/instruments/kick.js';
import { tom } from '../../src/instruments/tom.js';
import { snare } from '../../src/instruments/snare.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { buildGrid } from '../../src/engine/grid.js';
import { rt, skip, put, f32, u32, drum, plainDrum } from '../engine.js';
import { frozen } from '../fixtures/frozen.js';

const str = (s) => rt.stringToNewUTF8(s);
function cppGrid(grid) {
  const p = put(grid.ix, Uint32Array), g = rt._rs_grid_from(grid.G, grid.R, p, grid.ix.length);
  rt._free(p);
  return g;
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

/** Drums over their controls (and two rates): which, their settings, the rate, and parameters changed after. */
const PHYSICS = { whole: 1, lugSpread: 0.25, lugTurn: 1.1, mount: [0.07, 2.7, 3.6], hfDb: 120, hfLevel: 1300, friction: 0.002 };
const CASES = [
  ['the plain drum', null, {}, 48000],
  ['kick', kick, {}, 48000],
  ['kick, 6.7" port, tight, muffled', kick, { port: 6.7, tension: 0.9, damp: 0.8, reso: -0.6 }, 44100],
  ['kick, 4" port, slack', kick, { port: 4, tension: 0.05, damp: 0 }, 48000],
  ['tom 12", its physics changed', tom, { size: 12 }, 48000, PHYSICS],
  ['tom 10"', tom, { size: 10 }, 48000],
  ['tom 16", tight', tom, { size: 16, tension: 1, damp: 0.6 }, 44100],
  ['snare', snare, {}, 48000],
  ['snare, as the page plays it, loose wires', snare, { wires: 0, reso: 0.1, kmic: 'top' }, 44100, { fmaxR: 6000 }],
  ['snare, thrown off, tight', snare, { snares: 0, tension: 1, damp: 0.5 }, 48000],
  ['the plain drum, a port and a close mic', null, {}, 48000, { fB: 63, fR: 67, portR: 0.0508, topMic: [0.18, 0.03, 0], mic: [0.05, 0, 0.03] }],
];
const models = new Map();
function model(i) {
  if (!models.has(i)) {
    const [, spec, ui, fs, changes = {}] = CASES[i];
    models.set(i, spec ? drum(spec.id).model({ ...defaultsFor(spec), ...ui }, fs, changes) : plainDrum(changes, fs));
  }
  return models.get(i);
}

test('the drums\' models are as they were', { skip }, () => {
  const check = frozen('kick');
  CASES.forEach(([what], i) => {
    const m = model(i);
    assert.ok(m.M > 100, `${what}: ${m.M} modes`);
    for (const [k, v] of Object.entries(m.all())) check(`${what}: ${k}`, v);
  });
  assert.ok(CASES.some((_, i) => model(i).port) && CASES.some((_, i) => model(i).micWeights(0)) && CASES.some((_, i) => model(i).wired), 'covered a port, a close mic and the wires');
});

test('where strokes land, the close mic\'s turns and the drawing are as they were', { skip }, () => {
  const check = frozen('kick');
  CASES.forEach(([what, spec], i) => {
    const m = model(i);
    check(`${what}: strokes`, [0, 0.05, 0.3, 0.3125, 0.37, 0.55, 0.8, 0.92, 1.3, -0.2].map((f) => [0, 2.5, -1.1].map((phi) => m.strikeWeights(f, phi))));
    check(`${what}: the close mic`, [0, 0.5, -2, 3.14159, 7, 2.2].map((phi) => m.micWeights(phi)));
    const { G, R } = (spec ?? kick).grid.cpu, grid = buildGrid(spec ?? kick, G, R, {}), g = cppGrid(grid);
    check(`${what}: drawn`, [500, 900].map((fmax) => m.display(g, grid.ix.length, fmax)));
    rt._rs_grid_free(g);
  });
});

/** The engine's whole block (its assembly's), to check. */
function block(c) {
  const words = rt._malloc(4), p = rt._rs_drume_block(c, words), n = u32(words, 1)[0];
  rt._free(words);
  return u32(p, n).slice();
}

test('the engine plays as the JavaScript did: strokes, holds, retunings, resets', { skip }, () => {
  const check = frozen('kick-engine');
  let run = 0;
  for (const [spec, first, second] of [[kick, 1, 2], [tom, 5, 6], [snare, 7, 8], [snare, 8, 9]]) {
    const c = rt._rs_drume_new(), A = model(first), B = model(second), its = drum(spec.id), id = run++ < 3 ? spec.id : `${spec.id}, its wires then thrown off`;
    const ins = rt._malloc(4 * 10000), fro = rt._malloc(4 * 10000);
    let peak = 0, batch = 0;
    const play = (n) => {
      const what = `${id} batch ${batch++} (${n})`;
      rt._rs_drume_run(c, n, ins, fro);
      const inside = f32(ins, n).slice();
      for (const x of inside) peak = Math.max(peak, Math.abs(x));
      check(`${what}: inside`, inside);
      check(`${what}: front`, f32(fro, n).slice());
      if (batch % 4 === 0) check(`${what}: block`, block(c));
      check(`${what}: holding, beater`, [rt._rs_drume_holding(c), rt._rs_drume_beater(c, 0), rt._rs_drume_beater(c, 1)]);
    };
    const weights = (w, set) => { if (!w) return; const p = put(w, Float32Array); set(p, w.length); rt._free(p); };
    rt._rs_drume_set_model(c, A.h);
    check(`${id}: loaded`, block(c));
    const b = its.beater(0.55);
    rt._rs_drume_set_beater(c, b.K, b.p, b.lam);
    rt._rs_drume_stroke(c, its.speed(1), 0);
    for (const n of [128, 37, 4096, 5000, 1, 256, 256, 256]) play(n);
    // a stroke elsewhere, the close mic turned, held, then released
    weights(A.strikeWeights(0.6), (p, n) => rt._rs_drume_set_kin(c, p, n));
    weights(A.micWeights(1.1), (p, n) => rt._rs_drume_set_top(c, p, n));
    rt._rs_drume_stroke(c, its.speed(0.6), its.hold);
    for (let i = 0; i < 6; i++) play(512);
    rt._rs_drume_release(c);
    rt._rs_drume_set_outside(c, 0.7, 0.3);
    for (let i = 0; i < 4; i++) play(700);
    // retuned while it rings: the motion carries over
    rt._rs_drume_set_model(c, B.h);
    check(`${id}: retuned`, block(c));
    for (let i = 0; i < 6; i++) play(333);
    rt._rs_drume_stroke(c, its.speed(0.3), 0);
    rt._rs_drume_release(c);
    for (let i = 0; i < 4; i++) play(128);
    // the drawing
    const grid = buildGrid(spec, spec.grid.cpu.G, spec.grid.cpu.R, {}), NI = grid.ix.length;
    const g = cppGrid(grid);
    {
      const hd = rt._rs_drum_display(B.h, g, 500), out = rt._malloc(4 * NI);
      rt._rs_drume_field(c, hd, out, NI);
      check(`${id}: field`, f32(out, NI).slice());
      rt._free(out); rt._rs_drum_display_free(hd); rt._rs_grid_free(g);
    }
    rt._rs_drume_reset(c);
    check(`${id}: reset`, block(c));
    rt._rs_drume_stroke(c, its.speed(0.8), 0);
    for (let i = 0; i < 3; i++) play(1024);
    assert.ok(peak > 1 && Number.isFinite(peak), `${id} made a sound (${peak} Pa)`);
    rt._rs_drume_free(c); rt._free(ins); rt._free(fro);
  }
});