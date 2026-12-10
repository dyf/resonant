/**
 * The C++ runtime's strings (runtime/src/strings.cpp) against src/strings (docs/native.md, step 3, module 7).
 * Needs npm run runtime.
 *
 * Bit for bit: fret lengths, mode counts, the frets' gaps, plucking weights, the bass's and guitar's models over
 * frets, rates and the tables' options (and changed instruments), and the engine (the assembly's whole block and
 * the pickups) through plucks, hammer-ons, a string changed twice in a run, damping, bends with vibrato, slides,
 * more events than a batch takes, changes waiting past a run, retabling every string, runs longer than a batch, and the strings' shapes.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { pow2 } from '../../src/engine/math.js';
import { BASS_DEFAULTS, GUITAR_DEFAULTS, fretLength, modeCounts, fretGaps, pluckWeights, pointStiffness, stringModel } from '../../src/strings/model.js';
import { StringEngine, slideSteps, bendTension } from '../../src/strings/engine.js';
import { wasmInstance } from '../unit/helpers.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

const f32 = (p, n) => new Float32Array(rt.HEAPU8.buffer, p, n);
const f64 = (p, n) => new Float64Array(rt.HEAPU8.buffer, p, n);
const u32 = (p, n) => new Uint32Array(rt.HEAPU8.buffer, p, n);
function put(arr, T = Float64Array) {
  const p = rt._malloc(Math.max(8, arr.length * T.BYTES_PER_ELEMENT));
  new T(rt.HEAPU8.buffer, p, arr.length).set(arr);
  return p;
}
const eq = (a, b, what) => { if (!Object.is(a, b)) assert.fail(`${what}: ${b} (C++) vs ${a} (JS)`); };
function same(a, b, what) {
  assert.equal(b.length, a.length, `${what}: length`);
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) assert.fail(`${what}[${i}]: ${b[i]} (C++) vs ${a[i]} (JS)`);
}
const TABLES = ['K1', 'K2', 'UD', 'UDH', 'LAM', 'PU', 'BZ1', 'BZ2'];
const PICKUPS = ['neck', 'bridge', 'aperture', 'horizontal'];

/** An instrument on both sides: its defaults with these changes (scalars, pickups' fields, strings). */
function instrument(guitar, over = {}, strings = {}) {
  const base = guitar ? GUITAR_DEFAULTS : BASS_DEFAULTS, P = { ...base, pickups: { ...base.pickups }, strings: base.strings.map((s) => ({ ...s })) };
  const h = rt._rs_strp_new(guitar ? 1 : 0);
  for (const [k, v] of Object.entries(over)) {
    if (PICKUPS.includes(k)) P.pickups[k] = v; else P[k] = v;
    const s = rt.stringToNewUTF8(k);
    assert.equal(rt._rs_strp_set(h, s, v), 1, k);
    rt._free(s);
  }
  for (const [i, c] of Object.entries(strings)) {
    Object.assign(P.strings[i], c);
    const t = P.strings[i];
    rt._rs_strp_string(h, Number(i), t.f, t.T, t.B, t.core);
  }
  return { P, h };
}
const optsArr = (o) => (o ? put([o.age ?? 1, o.pickup ?? 0.5, o.action ?? 1.6e-3, o.relief ?? 1.5e-4]) : 0);
function cppModel(I, fs, frets, opts) {
  const pf = put(frets ?? [], Int32Array), po = optsArr(opts), m = rt._rs_str_model(I.h, fs, pf, frets?.length ?? 0, po);
  rt._free(pf); if (po) rt._free(po);
  return m;
}

const INSTRUMENTS = [
  ['bass', () => instrument(false)],
  ['guitar', () => instrument(true)],
  ['a changed bass', () => instrument(false, { scale: 0.762, frets: 24, s0: 0.8, s2: 9e-6, split: 1e-3, fmax: 3000, neck: 0.18, aperture: 0.03 }, { 0: { f: 30.87, T: 170, core: 0.6e-3 } })],
  ['a changed guitar', () => instrument(true, { vertical: 1.6, muRef: 0.003, bridge: 0.06, horizontal: 0.3, E_steel: 1.9e11 }, { 5: { T: 80, B: 2e-5 } })],
];

test('fret lengths and 2^x agree', { skip }, () => {
  for (let fret = -2; fret <= 26; fret++) for (const scale of [0.648, 0.864, 1]) eq(fretLength(fret, scale), rt._rs_fret_length(fret, scale), `fret ${fret} of ${scale}`);
  for (const x of [0.37, -0.81, 2.5, -4 / 6, 1 / 6, 0.6666666666666666, 1e-12]) eq(fretLength(-12 * x, 1), rt._rs_fret_length(-12 * x, 1), `2^${x}`);
  for (let k = -3; k <= 3; k++) eq(pow2(k), 2 ** k, `2^${k} exact`);
});

test('mode counts, the frets\' gaps, plucking weights and stiffness agree', { skip }, () => {
  for (const [what, make] of INSTRUMENTS) {
    const I = make(), P = I.P, out = rt._malloc(4 * 16), n = rt._rs_mode_counts(I.h, out);
    same(modeCounts(P), u32(out, n), `${what}: mode counts`);
    rt._free(out);
    const g = rt._malloc(32);
    for (const fret of [0, 1, 7, 12, P.frets - 2, P.frets - 1, P.frets]) for (const [action, relief] of [[1.6e-3, 1.5e-4], [0.5e-3, 3e-4]]) {
      rt._rs_fret_gaps(I.h, fret, action, relief, g);
      same(fretGaps(P, fret, action, relief).flatMap((x) => [x.x, x.gap]), f64(g, 4), `${what}: gaps at fret ${fret}`);
    }
    rt._free(g);
    const N = 40, w = new Float32Array(2 * N), pw = rt._malloc(8 * N);
    for (const fret of [0, 5, 12]) for (const [x, width, angle] of [[0.12, 0.012, 1.2], [0.04, 0.002, 0], [0.6, 0.03, -0.4], [0.2, 0, Math.PI / 2]]) {
      const L = fretLength(fret, P.scale);
      for (let si = 0; si < P.strings.length; si++) {
        pluckWeights(P, si, N, L, x, width, angle, w, 0);
        rt._rs_pluck_weights(I.h, si, N, L, x, width, angle, pw);
        same(w, f32(pw, 2 * N), `${what}: pluck on string ${si} at fret ${fret}, ${x} m`);
        eq(pointStiffness(P, si, L, x), rt._rs_point_stiffness(I.h, si, L, x), `${what}: stiffness`);
      }
    }
    rt._free(pw);
    rt._rs_strp_free(I.h);
  }
  const s = rt._malloc(16 * 30);
  for (const [a, b, d] of [[0, 5, 0.12], [7, 2, 0.3], [3, 3, 0.1], [12, 0, 1]]) {
    const js = slideSteps(a, b, d);
    rt._rs_slide_steps(a, b, d, s);
    same(js.flatMap((x) => [x.fret, x.t]), f64(s, 2 * js.length), `slide ${a} to ${b}`);
  }
  rt._free(s);
});

function sameModel(js, c, what) {
  eq(js.M, rt._rs_str_M(c), `${what}: M`);
  js.Ns.forEach((N, s) => {
    eq(N, rt._rs_str_N(c, s), `${what}: N ${s}`);
    eq(js.starts[s], rt._rs_str_start(c, s), `${what}: start ${s}`);
    eq(js.betas[s], rt._rs_str_beta(c, s), `${what}: beta ${s}`);
    js.gaps[s].forEach((g, j) => eq(g, rt._rs_str_gap(c, s, j), `${what}: gap ${s} ${j}`));
  });
  TABLES.forEach((k, i) => same(js[k], f32(rt._rs_str_table(c, i), js.M), `${what}: ${k}`));
}

test('the bass\'s and guitar\'s models agree', { skip }, () => {
  let inert = 0;
  for (const [what, make] of INSTRUMENTS) {
    const I = make(), n = I.P.strings.length;
    for (const fs of [48000, 44100, 96000, 22050]) for (const [frets, opts] of [
      [undefined, undefined],
      [Array.from({ length: n }, (_, i) => (3 * i + 1) % 13), { age: 3.2, pickup: 0.9, action: 0.6e-3, relief: 2e-4 }],
      [Array.from({ length: n }, (_, i) => I.P.frets - i), { age: 1, pickup: 0, action: 2.7e-3, relief: 0 }],
    ]) {
      const js = stringModel(I.P, fs, frets, opts ?? {}), c = cppModel(I, fs, frets, opts);
      sameModel(js, c, `${what} at ${fs}, frets ${frets ?? 'open'}`);
      inert += js.K1.filter((x) => x === 2).length;
      if (what === 'bass' && fs === 48000) eq(bendTension(js, 1, 2.5), rt._rs_bend_tension(c, 1, 2.5), 'bend tension');
      rt._rs_str_free(c);
    }
    rt._rs_strp_free(I.h);
  }
  assert.ok(inert > 0, 'some modes inert (above a quarter of the rate)');
});

/** The JavaScript engine's whole block. */
function jsBlock(e) {
  const c = e.c;
  let end = c.L.header;
  for (const n of c.L.arrays) end = Math.max(end, c.at[n] + ((c.sz[n] + 3) & ~3));
  return new Uint32Array(c.x.memory.buffer, c.base, end);
}
function sameBlock(js, c, what) {
  const words = rt._malloc(4), p = rt._rs_stre_block(c, words), n = u32(words, 1)[0];
  rt._free(words);
  const a = jsBlock(js), b = u32(p, n);
  assert.equal(n, a.length, `${what}: block size`);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) assert.fail(`${what}: word ${i}: ${b[i]} vs ${a[i]}`);
}

test('the engine plays the same: plucks, hammer-ons, damping, bends, slides, retabling', { skip }, () => {
  for (const [what, make] of INSTRUMENTS.slice(0, 2).concat([INSTRUMENTS[3]])) {
    const I = make(), P = I.P, S = P.strings.length, fs = 48000;
    const js = new StringEngine(wasmInstance()), c = rt._rs_stre_new(), out = rt._malloc(4 * 20000);
    const load = (frets, opts) => { js.setModel(stringModel(P, fs, frets, opts ?? {})); const m = cppModel(I, fs, frets, opts); rt._rs_stre_set_model(c, m); rt._rs_str_free(m); };
    let batch = 0, peak = 0;
    const play = (n) => {
      const o = js.run(n).pickup, w = `${what} batch ${batch++} (${n})`;
      rt._rs_stre_run(c, n, out);
      const b = f32(out, n);
      for (let i = 0; i < n; i++) { peak = Math.max(peak, Math.abs(o[i])); if (!Object.is(b[i], o[i])) assert.fail(`${w}: sample ${i}: ${b[i]} vs ${o[i]}`); }
      sameBlock(js, c, w);
      eq(js.events.length, rt._rs_stre_pending(c), `${w}: waiting`);
      for (let s = 0; s < S; s++) { eq(js.model.frets[s], rt._rs_stre_fret_of(c, s), `${w}: fret ${s}`); eq(js.model.betas[s], rt._rs_stre_beta(c, s), `${w}: beta ${s}`); }
    };
    const both = (f, g) => { f(js); g(c); };
    load();
    sameBlock(js, c, `${what}: loaded`);
    // a strum, string by string
    for (let s = 0; s < S; s++) both((e) => e.pluck(s, { x: 0.1 + 0.01 * s, angle: 1 - 0.1 * s, force: 3 + s }, 40 * s), (e) => rt._rs_stre_pluck(e, s, 0.1 + 0.01 * s, 0.012, 1 - 0.1 * s, 3 + s, 0.012, 40 * s));
    for (const n of [128, 37, 500, 1]) play(n);
    // a hammer-on and a pull-off on one string in one run (the second waits for the first), damping another
    both((e) => e.fret(1, 5, 10), (e) => rt._rs_stre_fret(e, 1, 5, 10));
    both((e) => e.pluck(1, { x: 0.15 }, 10), (e) => rt._rs_stre_pluck(e, 1, 0.15, 0.012, 1.2, 5, 0.012, 10));
    both((e) => e.fret(1, 7, 90), (e) => rt._rs_stre_fret(e, 1, 7, 90));
    both((e) => e.fret(1, 5, 300), (e) => rt._rs_stre_fret(e, 1, 5, 300));
    both((e) => e.pluck(1, { x: 0.05, width: 0.002 }, 320), (e) => rt._rs_stre_pluck(e, 1, 0.05, 0.002, 1.2, 5, 0.012, 320));
    both((e) => e.damp(0, 40, 64), (e) => rt._rs_stre_damp(e, 0, 40, 64));
    play(256); play(256);
    // a bend with vibrato, then back; a slide up and down
    both((e) => e.bend(2, 2, 0.3, 0), (e) => rt._rs_stre_bend(e, 2, 2, 0.3, 0));
    both((e) => e.pluck(2), (e) => rt._rs_stre_pluck(e, 2, 0.12, 0.012, 1.2, 5, 0.012, 0));
    play(1000);
    both((e) => e.bend(2, 9, 2, 100), (e) => rt._rs_stre_bend(e, 2, 9, 2, 100));
    play(700);
    both((e) => e.bend(2, 0, 0, 0), (e) => rt._rs_stre_bend(e, 2, 0, 0, 0));
    both((e) => e.slide(3, 9, 0.053, 20), (e) => rt._rs_stre_slide(e, 3, 9, 0.053, 20));
    play(5000);
    both((e) => e.slide(3, 2, 0.23, 0), (e) => rt._rs_stre_slide(e, 3, 2, 0.23, 0));
    play(4096 + 2000);
    // the slide goes on over the next runs, while another string is plucked and a change waits past a run
    both((e) => e.pluck(0, { force: 4 }, 30), (e) => rt._rs_stre_pluck(e, 0, 0.12, 0.012, 1.2, 4, 0.012, 30));
    both((e) => e.pluck(1, { force: 2 }, 900), (e) => rt._rs_stre_pluck(e, 1, 0.12, 0.012, 1.2, 2, 0.012, 900));
    play(256); play(256); play(700);
    // more events than a batch takes: every string plucked and damped, and played
    for (let s = 0; s < S; s++) for (let k = 0; k < 3; k++) {
      both((e) => e.damp(s, k, 7 * k + s), (e) => rt._rs_stre_damp(e, s, k, 7 * k + s));
      both((e) => e.pluck(s, { force: 2 + k }, 100 * k + s), (e) => rt._rs_stre_pluck(e, s, 0.12, 0.012, 1.2, 2 + k, 0.012, 100 * k + s));
    }
    play(128); play(512);
    // twenty events of other kinds in one run (no string changed twice): the sixteenth fills the batch
    for (let k = 0; k < 20; k++) both((e) => e.damp(k % S, 0.5 * k, 3 * k), (e) => rt._rs_stre_damp(e, k % S, 0.5 * k, 3 * k));
    play(256);
    // two changes to one string at one sample (the second waits a sample), twenty events at one sample, and a
    // change at the very end of a run (the next run's first)
    both((e) => e.fret(1, 5, 40), (e) => rt._rs_stre_fret(e, 1, 5, 40));
    both((e) => e.fret(1, 7, 40), (e) => rt._rs_stre_fret(e, 1, 7, 40));
    for (let k = 0; k < 20; k++) both((e) => e.damp(k % S, 0.3 * k, 60), (e) => rt._rs_stre_damp(e, k % S, 0.3 * k, 60));
    both((e) => e.pluck(2, { force: 3 }, 256), (e) => rt._rs_stre_pluck(e, 2, 0.12, 0.012, 1.2, 3, 0.012, 256));
    play(256); play(256);
    // an event on the boundary between two batches of a long run, and one at the very sample a run is flushed to
    both((e) => e.pluck(0, { force: 6 }, 4096), (e) => rt._rs_stre_pluck(e, 0, 0.12, 0.012, 1.2, 6, 0.012, 4096));
    both((e) => e.damp(0, 2, 4096), (e) => rt._rs_stre_damp(e, 0, 2, 4096));
    both((e) => e.fret(1, 3, 100), (e) => rt._rs_stre_fret(e, 1, 3, 100));
    both((e) => e.damp(2, 1, 250), (e) => rt._rs_stre_damp(e, 2, 1, 250));
    both((e) => e.fret(1, 4, 250), (e) => rt._rs_stre_fret(e, 1, 4, 250));
    play(6000);
    // new tables for every string (the action, pickups and age), as a page's controls do
    const opts = { age: 4, pickup: 0.85, action: 0.55e-3, relief: 1.5e-4 }, po = optsArr(opts);
    js.model.opts = opts; rt._rs_stre_set_opts(c, po); rt._free(po);
    for (let s = 0; s < S; s++) both((e) => e.fret(s, e.model?.frets?.[s] ?? 0, 5), (e) => rt._rs_stre_fret(e, s, js.model.frets[s], 5));
    play(800);
    // the strings' shapes
    const sh = rt._malloc(4 * 48);
    for (let s = 0; s < S; s++) { const y = js.shape(s, 48); rt._rs_stre_shape(c, s, sh, 48); same(y, f32(sh, 48), `${what}: shape ${s}`); }
    rt._free(sh);
    // reloaded fresh (as the page's clear), high up the neck: modes there go inert
    load(js.model.frets.map((f, s) => (s % 2 ? P.frets - s : f)), opts);
    assert.ok(js.model.K1.some((x) => x === 2), `${what}: inert modes`);
    sameBlock(js, c, `${what}: reloaded`);
    both((e) => e.pluck(0, { force: 8 }), (e) => rt._rs_stre_pluck(e, 0, 0.12, 0.012, 1.2, 8, 0.012, 0));
    play(2048);
    assert.ok(peak > 1e-3 && Number.isFinite(peak), `${what} made a sound (${peak})`);
    rt._rs_stre_free(c); rt._free(out); rt._rs_strp_free(I.h);
  }
});
