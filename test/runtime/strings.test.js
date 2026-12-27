/**
 * The C++ runtime's strings (runtime/src/strings.cpp). Needs npm run runtime.
 *
 * To the bit, as the JavaScript had them, frozen before it went (test/fixtures/strings.json): fret lengths, mode counts,
 * the frets' shared tables, the neck, plucking weights, the bass's and guitar's models over frets, rates and the tables'
 * options (and changed instruments), and the engine (the assembly's whole block and the pickups) through plucks,
 * hammer-ons, a string changed twice in a run, damping, bends with vibrato, slides, more events than a batch takes,
 * changes waiting past a run, retabling every string, runs longer than a batch, and the strings' shapes.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { pow2 } from '../../src/engine/math.js';
import { rt, skip, put, f32, f64, u32, strings } from '../engine.js';
import { frozen } from '../fixtures/frozen.js';

const check = skip ? null : frozen('strings');
/** An instrument with these changed: scalars and the pickups' by name, strings, the neck's resonances. */
const instrument = (id, ...changes) => ({ id, h: strings(id).params(...changes), S: strings(id).info().strings.length });
const cppModel = (I, fs, frets, opts) => strings(I.id).model({ fs, frets, opts, params: I.h });

const INSTRUMENTS = [
  ['bass', () => instrument('bass'), 20],
  ['guitar', () => instrument('guitar'), 22],
  ['a changed bass', () => instrument('bass', { scale: 0.762, frets: 24, s0: 0.8, s2: 9e-6, split: 1e-3, fmax: 3000, neck: 0.18, aperture: 0.03, relief: 4e-4, reach: 11 },
    { 0: { f: 30.87, T: 170, B: 0.000122, core: 0.6e-3, pole: 4e-3 } }, { 1: { f: 61, Q: 9, kg: 12 } }), 24],
  ['a changed guitar', () => instrument('guitar', { vertical: 1.6, give: 5e-7, muRef: 0.003, bridge: 0.06, offCentre: 1e-3, touch: 30, E_steel: 1.9e11 },
    { 5: { f: 329.63, T: 80, B: 2e-5, core: 0.432e-3, pole: 1.56e-3 } }), 22],
];

test('fret lengths: equal temperament', { skip }, () => {
  for (const scale of [0.648, 0.864, 1]) {
    const L = Array.from({ length: 29 }, (_, i) => rt._rs_fret_length(i - 2, scale));
    check(`fret lengths of ${scale}`, L);
    L.forEach((x, i) => assert.ok(Math.abs(x / (scale * 2 ** (-(i - 2) / 12)) - 1) < 1e-14, `fret ${i - 2} of ${scale}`));
  }
  for (const x of [0.37, -0.81, 2.5, -4 / 6, 1 / 6, 0.6666666666666666, 1e-12]) assert.ok(Object.is(rt._rs_fret_length(-12 * x, 1), pow2((12 * x) / 12)), `2^${x} as src/engine/math.js has it`);
  for (let k = -3; k <= 3; k++) assert.equal(pow2(k), 2 ** k, `2^${k} exact`);
});

test('mode counts, the frets\' tables, the neck, plucking weights and stiffness are as they were', { skip }, () => {
  for (const [what, make, nf] of INSTRUMENTS) {
    const I = make(), S = I.S, out = rt._malloc(4 * 16), n = rt._rs_mode_counts(I.h, out);
    check(`${what}: mode counts`, u32(out, n).slice());
    rt._free(out);
    const g = rt._malloc(4 * (24 * 131 + 5 * 25));
    for (const row of [1, 40, 131]) check(`${what}: the frets' tables, rows of ${row}`, f32(g, rt._rs_fret_tables(I.h, row, g)).slice());
    rt._free(g);
    check(`${what}: the neck`, [30, 61, 96.1, 167, 202, 5000].map((f) => rt._rs_neck_mobility(I.h, 2 * Math.PI * f)));
    check(`${what}: the pickups`, Array.from({ length: S }, (_, s) => rt._rs_string_pickup_gain(I.h, s)));
    const N = 40, pw = rt._malloc(8 * N), scale = what === 'a changed bass' ? 0.762 : I.id === 'bass' ? 0.864 : 0.648, weights = [], stiffness = [];
    assert.ok(nf >= 12);
    for (const fret of [0, 5, 12]) for (const [x, width, angle] of [[0.12, 0.012, 1.2], [0.04, 0.002, 0], [0.6, 0.03, -0.4], [0.2, 0, Math.PI / 2]]) {
      const L = rt._rs_fret_length(fret, scale);
      for (let s = 0; s < S; s++) {
        rt._rs_pluck_weights(I.h, s, N, L, x, width, angle, pw);
        weights.push(f32(pw, 2 * N).slice());
        stiffness.push(rt._rs_point_stiffness(I.h, s, L, x));
      }
    }
    check(`${what}: plucks`, weights); check(`${what}: stiffness`, stiffness);
    rt._free(pw);
    rt._rs_strp_free(I.h);
  }
  const s = rt._malloc(16 * 30);
  for (const [a, b, d] of [[0, 5, 0.12], [7, 2, 0.3], [3, 3, 0.1], [12, 0, 1]]) {
    const n = rt._rs_slide_steps(a, b, d, s);
    check(`slide ${a} to ${b}`, f64(s, 2 * n).slice());
  }
  rt._free(s);
});

test('the bass\'s and guitar\'s models are as they were', { skip }, () => {
  let inert = 0;
  for (const [what, make, nf] of INSTRUMENTS) {
    const I = make(), n = I.S;
    for (const fs of [48000, 44100, 96000, 22050]) for (const [frets, opts] of [
      [undefined, undefined],
      [Array.from({ length: n }, (_, i) => (3 * i + 1) % 13), { age: 3.2, pickup: 0.9, action: 0.6e-3 }],
      [Array.from({ length: n }, (_, i) => nf - i), { age: 1, pickup: 0, action: 2.7e-3 }],
    ]) {
      const m = cppModel(I, fs, frets, opts), all = m.all();
      check(`${what} at ${fs}, frets ${frets ?? 'open'}`, all);
      inert += all.K1.filter((x) => x === 2).length;
      if (what === 'bass' && fs === 48000) check(`bend tension, frets ${frets ?? 'open'}`, rt._rs_bend_tension(m.h, 1, 2.5));
      m.close();
    }
    rt._rs_strp_free(I.h);
  }
  assert.ok(inert > 0, 'some modes inert (above a quarter of the rate)');
});

/** The engine's whole block (the assembly's), to check. */
function block(c) {
  const words = rt._malloc(4), p = rt._rs_stre_block(c, words), n = u32(words, 1)[0];
  rt._free(words);
  return u32(p, n).slice();
}

test('the engine plays as the JavaScript did: plucks, hammer-ons, damping, bends, slides, retabling', { skip }, () => {
  for (const [what, make, nf] of INSTRUMENTS.slice(0, 2).concat([INSTRUMENTS[3]])) {
    const I = make(), S = I.S, fs = 48000;
    const c = rt._rs_stre_new(), out = rt._malloc(4 * 20000);
    const load = (frets, opts) => { const m = cppModel(I, fs, frets, opts); rt._rs_stre_set_model(c, m.h); m.close(); };
    const frets = () => Array.from({ length: S }, (_, s) => rt._rs_stre_fret_of(c, s));
    let batch = 0, peak = 0;
    const play = (n) => {
      const w = `${what} batch ${batch++} (${n})`;
      rt._rs_stre_run(c, n, out);
      const b = f32(out, n).slice();
      for (const x of b) peak = Math.max(peak, Math.abs(x));
      check(`${w}: pickup`, b);
      check(`${w}: block`, block(c));
      check(`${w}: waiting, frets, betas`, [rt._rs_stre_pending(c), ...frets(), ...Array.from({ length: S }, (_, s) => rt._rs_stre_beta(c, s))]);
    };
    const pluck = (s, x, width, angle, force, time, at) => rt._rs_stre_pluck(c, s, x, width, angle, force, time, s % 2 ? 0 : 2.5e-3, at);
    load();
    check(`${what}: loaded`, block(c));
    // a strum, string by string
    for (let s = 0; s < S; s++) pluck(s, 0.1 + 0.01 * s, 0.012, 1 - 0.1 * s, 3 + s, 0.012, 40 * s);
    for (const n of [128, 37, 500, 1]) play(n);
    // a hammer-on and a pull-off on one string in one run (the second waits for the first), damping another
    rt._rs_stre_fret(c, 1, 5, 10);
    pluck(1, 0.15, 0.012, 1.2, 5, 0.012, 10);
    rt._rs_stre_fret(c, 1, 7, 90);
    rt._rs_stre_fret(c, 1, 5, 300);
    pluck(1, 0.05, 0.002, 1.2, 5, 0.012, 320);
    rt._rs_stre_damp(c, 0, 40, 64);
    play(256); play(256);
    // a bend with vibrato, then back; a slide up and down
    rt._rs_stre_bend(c, 2, 2, 0.3, 0);
    pluck(2, 0.12, 0.012, 1.2, 5, 0.012, 0);
    play(1000);
    rt._rs_stre_bend(c, 2, 9, 2, 100);
    play(700);
    rt._rs_stre_bend(c, 2, 0, 0, 0);
    rt._rs_stre_slide(c, 3, 9, 0.053, 20);
    play(5000);
    rt._rs_stre_slide(c, 3, 2, 0.23, 0);
    play(4096 + 2000);
    // the slide goes on over the next runs, while another string is plucked and a change waits past a run
    pluck(0, 0.12, 0.012, 1.2, 4, 0.012, 30);
    pluck(1, 0.12, 0.012, 1.2, 2, 0.012, 900);
    play(256); play(256); play(700);
    // more events than a batch takes: every string plucked and damped, and played
    for (let s = 0; s < S; s++) for (let k = 0; k < 3; k++) {
      rt._rs_stre_damp(c, s, k, 7 * k + s);
      pluck(s, 0.12, 0.012, 1.2, 2 + k, 0.012, 100 * k + s);
    }
    play(128); play(512);
    // twenty events of other kinds in one run (no string changed twice): the sixteenth fills the batch
    for (let k = 0; k < 20; k++) rt._rs_stre_damp(c, k % S, 0.5 * k, 3 * k);
    play(256);
    // two changes to one string at one sample (the second waits a sample), twenty events at one sample, and a
    // change at the very end of a run (the next run's first)
    rt._rs_stre_fret(c, 1, 5, 40);
    rt._rs_stre_fret(c, 1, 7, 40);
    for (let k = 0; k < 20; k++) rt._rs_stre_damp(c, k % S, 0.3 * k, 60);
    pluck(2, 0.12, 0.012, 1.2, 3, 0.012, 256);
    play(256); play(256);
    // an event on the boundary between two batches of a long run, and one at the very sample a run is flushed to
    pluck(0, 0.12, 0.012, 1.2, 6, 0.012, 4096);
    rt._rs_stre_damp(c, 0, 2, 4096);
    rt._rs_stre_fret(c, 1, 3, 100);
    rt._rs_stre_damp(c, 2, 1, 250);
    rt._rs_stre_fret(c, 1, 4, 250);
    play(6000);
    // new tables for every string (the action, pickups and age), as a page's controls do
    const opts = { age: 4, pickup: 0.85, action: 0.55e-3 }, po = put(Object.values(opts));
    rt._rs_stre_set_opts(c, po); rt._free(po);
    const now = frets();
    for (let s = 0; s < S; s++) rt._rs_stre_fret(c, s, now[s], 5);
    play(800);
    // the strings' shapes
    const sh = rt._malloc(4 * 48);
    for (let s = 0; s < S; s++) { rt._rs_stre_shape(c, s, sh, 48); check(`${what}: shape ${s}`, f32(sh, 48).slice()); }
    rt._free(sh);
    // reloaded fresh (as the page's clear), high up the neck: modes there go inert
    const high = frets().map((f, s) => (s % 2 ? nf - s : f));
    const up = cppModel(I, fs, high, opts);
    assert.ok(up.table('K1').some((x) => x === 2), `${what}: inert modes`);
    up.close();
    load(high, opts);
    check(`${what}: reloaded`, block(c));
    pluck(0, 0.12, 0.012, 1.2, 8, 0.012, 0);
    play(2048);
    assert.ok(peak > 1e-3 && Number.isFinite(peak), `${what} made a sound (${peak})`);
    rt._rs_stre_free(c); rt._free(out); rt._rs_strp_free(I.h);
  }
});
