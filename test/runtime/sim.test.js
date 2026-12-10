/**
 * The C++ runtime's simulating voices (runtime/src/sim.cpp) against src/cpu/sim.js and src/engine/sleep.js
 * (docs/native.md, step 3, module 8). Needs npm run runtime.
 *
 * Each voice is driven alike on both sides, block by block on one clock, at a simulation rate other than the
 * sound card's: the mixed output, sleeping, the resampled queue and every visual report agree to the bit. The
 * cymbal (grid and modes, hits, the finger, the mic, a new step count, an old configuration's modes, a clear,
 * sleep and waking), the hi-hat (its rod), the kick (strokes now and later, held and released, the beater, the
 * mics, a retuning, a clear) and the guitar (notes, hammer-ons, bends, damping, new tables, the amp, a clear).
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { ENGINE } from '../../src/engine/params.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { probeOperators, solveModes } from '../../src/modal/modes.js';
import { lambdaBound } from '../../src/modal/bank.js';
import { airyModes } from '../../src/engine/coupling.js';
import { kickModel, KICK_DEFAULTS, strikeWeights, kickDisplay } from '../../src/kick/model.js';
import { kick } from '../../src/instruments/kick.js';
import { GridSim, KickSim, StringSim } from '../../src/cpu/sim.js';
import { SILENT, peakOf, quietAfter } from '../../src/engine/sleep.js';
import { cpuCore, wasmInstance } from '../unit/helpers.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

const f32 = (p, n) => new Float32Array(rt.HEAPU8.buffer, p, n);
function put(arr, T = Float64Array) {
  const p = rt._malloc(Math.max(8, arr.length * T.BYTES_PER_ELEMENT));
  new T(rt.HEAPU8.buffer, p, arr.length).set(arr);
  return p;
}
const str = (s) => rt.stringToNewUTF8(s);
const specIndex = (id) => { for (let s = 0; s < rt._rs_spec_count(); s++) if (rt.UTF8ToString(rt._rs_spec_id(s)) === id) return s; return -1; };
function same(a, b, what) {
  assert.equal(b.length, a.length, `${what}: length`);
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) assert.fail(`${what}[${i}]: ${b[i]} (C++) vs ${a[i]} (JS)`);
}
const NONE = NaN;
const RATE = 48000, L = 128;

/** A voice on both sides, on one clock: mix(blocks) compares everything a block at a time. */
function pair(makeJs, makeCpp) {
  const reports = [], clock = { t: 0.25 }, host = { rate: RATE, now: () => clock.t };
  const js = makeJs((m) => reports.push(m), host), c = makeCpp();
  const block = rt._malloc(4 * L);
  rt._rs_sim_now(c, clock.t);
  let blocks = 0, peak = 0, slept = 0;
  const mix = (n, what = '') => {
    for (let b = 0; b < n; b++, blocks++) {
      const w = `${what} block ${blocks}`, x = new Float32Array(L);
      rt._rs_sim_now(c, clock.t);
      js.mixInto(x, L);
      f32(block, L).fill(0);
      rt._rs_sim_mix(c, block, L);
      same(x, f32(block, L), w);
      for (const v of x) peak = Math.max(peak, Math.abs(v));
      assert.equal(rt._rs_sim_asleep(c), js.asleep ? 1 : 0, `${w}: asleep`);
      if (js.asleep && !js.fn) slept++;                   // asleep and idle: nothing queued, nothing simulated
      assert.equal(rt._rs_sim_queued(c), js.fn ?? 0, `${w}: queued`);
      assert.equal(rt._rs_sim_reports(c), reports.length, `${w}: reports`);
      reports.forEach((m, i) => sameReport(m, c, i, `${w}: report`));
      reports.length = 0; rt._rs_sim_reports_clear(c);
      clock.t += L / RATE;
      rt._rs_sim_now(c, clock.t);
    }
  };
  return { js, c, clock, mix, stats: () => ({ peak, slept }), free: () => { rt._rs_sim_free(c); rt._free(block); } };
}
function sameReport(m, c, i, what) {
  assert.equal(rt._rs_report_asleep(c, i), m.asleep ? 1 : 0, `${what}: asleep`);
  assert.equal(rt.UTF8ToString(rt._rs_report_engine(c, i)), m.engine, `${what}: engine`);
  if (m.asleep) return;
  assert.equal(rt._rs_report_modes(c, i), m.modes ?? 0, `${what}: modes`);
  if (m.u) { same(m.u, f32(rt._rs_report_data(c, i, 0), rt._rs_report_n(c, i, 0)), `${what}: u`); same(m.e, f32(rt._rs_report_data(c, i, 1), rt._rs_report_n(c, i, 1)), `${what}: e`); }
  if (m.beater) { assert.ok(Object.is(rt._rs_report_beater(c, i, 0), m.beater.Fc), `${what}: Fc`); assert.ok(Object.is(rt._rs_report_beater(c, i, 1), m.beater.zb), `${what}: zb`); }
  if (m.strings) {
    assert.equal(rt._rs_report_n(c, i, 2), m.strings.length, `${what}: strings`);
    const fp = rt._malloc(4);
    m.strings.forEach((s, k) => { const y = rt._rs_report_string(c, i, k, fp); assert.equal(new Int32Array(rt.HEAPU8.buffer, fp, 1)[0], s.fret, `${what}: fret ${k}`); same(s.y, f32(y, 48), `${what}: string ${k}`); });
    rt._free(fp);
  }
}

test('sleep: peaks and quiet time agree', { skip }, () => {
  const x = new Float32Array([0, -3e-6, 2e-6, -0, 9e-6, -1.2e-5, 4e-7]), p = put(x, Float32Array);
  for (let n = 0; n <= x.length; n++) assert.ok(Object.is(rt._rs_peak_of(p, n), peakOf(x, n)), `peak of ${n}`);
  rt._free(p);
  for (const [q, pk, s, push] of [[0, 0, 0.01, false], [0.3, SILENT * 0.99, 0.2, false], [0.3, SILENT, 0.2, false], [0.4, 0, 0.1, true]])
    assert.ok(Object.is(rt._rs_quiet_after(q, pk, s, push ? 1 : 0), quietAfter(q, pk, s, push)), `${q} ${pk}`);
});

/** A grid instrument's setup, parameters and modes on both sides. */
function gridSetup(id, fs) {
  const spec = INSTRUMENTS[id], s = specIndex(id), ui = defaultsFor(spec), { G, R } = spec.grid.cpu;
  const grid = buildGrid(spec, G, R, { shape: ui.shape }), K = spec.steps(ui, fs, R), P = spec.setParams(ui, fs, K, R);
  const out = { spec, s, ui, grid, G, R, K, P, mk: grid.ix[Math.floor(grid.ix.length * 0.41)], frad: ENGINE.fingerRadius * R };
  if (spec.modal) {
    const ops = probeOperators(cpuCore(spec), spec, grid), want = spec.coupling?.airyModes ?? 0;
    out.modes = solveModes(ops.B, ops.L, grid, { lambdaMax: lambdaBound(spec) });
    out.ops = ops; out.airy = want ? airyModes(ops.L, grid, want, spec.coupling.kind) : null;
    const sh = str(ui.shape ?? 'default'), g = rt._rs_grid_new(s, G, R, sh), core = rt._rs_core_new(s), hops = rt._rs_probe(core, g);
    rt._free(sh); rt._rs_core_free(core);
    const nm = str('B'), nl = str('L'), hB = rt._rs_ops_get(hops, nm), hL = rt._rs_ops_get(hops, nl);
    rt._free(nm); rt._free(nl);
    out.cpp = { g, hops, hm: rt._rs_solve(hB, hL, g, rt._rs_lambda_bound(s)), ha: want ? rt._rs_airy(hL, g, want, spec.coupling.kind === 'stretch' ? 1 : 2) : 0 };
  }
  return out;
}
const paramsOf = (spec, P) => spec.params.map((n) => P[n]);

function gridPair(S, fs, act) {
  const actArr = act ? put([act.z, act.v, act.T, act.w]) : 0;
  const v = pair(
    (post, host) => new GridSim('v', post, wasmInstance(), { inst: S.spec.id, G: S.G, R: S.R, ui: { shape: S.ui.shape }, K: S.K, fs, frad: S.frad, mk: S.mk, cfg: 1, act }, host),
    () => { const i = str(S.spec.id), sh = str(S.ui.shape ?? 'default'); const c = rt._rs_gsim_new(i, fs, S.G, S.R, sh, S.K, S.frad, S.mk, actArr, 1, RATE); rt._free(i); rt._free(sh); return c; });
  if (actArr) rt._free(actArr);
  const { js, c } = v;
  v.params = (K, P) => { js.onMessage({ t: 'params', P, K }); const p = put(paramsOf(S.spec, P)); rt._rs_gsim_params(c, K, p, S.spec.params.length); rt._free(p); };
  v.hit = (h, at) => { js.onMessage({ t: 'hit', h, at }); rt._rs_gsim_hit(c, h.x, h.y, h.w, h.amp, h.durS, at ?? NONE); };
  v.finger = (on, pos, rub) => { js.onMessage({ t: 'finger', on, pos, rub }); rt._rs_gsim_finger(c, on ? 1 : 0, pos[0], pos[1], rub ?? 0); };
  v.mic = (mk) => { js.onMessage({ t: 'mic', mk }); rt._rs_gsim_mic(c, mk); };
  v.act = (a) => { js.onMessage({ t: 'act', act: a }); const p = put([a.z ?? NONE, a.v ?? NONE, a.T ?? NONE, a.w ?? NONE]); rt._rs_gsim_act(c, p); rt._free(p); };
  v.clear = () => { js.onMessage({ t: 'clear' }); rt._rs_sim_clear(c); };
  v.modes = (cfg) => { js.onMessage({ t: 'modes', cfg, modes: S.modes, ops: S.ops, airy: S.airy }); rt._rs_gsim_modes(c, cfg, S.cpp.hm, S.cpp.hops, S.cpp.ha); };
  return v;
}

test('the cymbal plays the same: grid and modes, hits, the finger, new steps, a clear, sleep and waking', { skip }, () => {
  const fs = 44100, S = gridSetup('cymbal', fs), v = gridPair(S, fs), G = S.G;
  const hit = (k, at, amp = 0.6) => v.hit({ x: G / 2 + 2.5 * Math.cos(k), y: G / 2 + 2 * Math.sin(k), w: 1.2, amp, durS: Math.round(fs * 0.002) + k }, at);
  v.mix(3, 'not ready');                                   // no parameters yet: silent, nothing simulated
  v.params(S.K, S.P);
  v.modes(7);                                              // an older configuration's: ignored
  hit(0);
  v.mix(30, 'struck, no modes');
  v.modes(1);
  assert.ok(v.js.modal, 'modes taken');
  hit(1, v.clock.t + 0.05); hit(2, v.clock.t + 0.0503, 0.3);
  const engines = new Set();
  for (let i = 0; i < 300; i++) { v.mix(1, 'ringing'); engines.add(v.js.engine); }
  assert.ok(engines.has('grid') && engines.has('modal'), `both engines played (${[...engines]})`);
  // the finger on, rubbing, then off; the mic moved
  v.finger(true, [G / 2 + 3, G / 2 - 1], 0.5); v.mix(40, 'finger');
  v.finger(false, [G / 2 + 3, G / 2 - 1]); v.mix(20, 'finger off');
  v.mic(S.grid.ix[7]); hit(3); v.mix(60, 'new mic');
  // a new step count while it rings (the motion kept in both engines), then the step count back
  const P2 = S.spec.setParams({ ...S.ui, wash: 0.7 }, fs, S.K + 1, S.R);
  v.params(S.K + 1, P2); v.mix(80, 'more steps');
  v.params(S.K, S.P); hit(4); v.mix(200, 'steps back');
  // new parameters at the same step count glide from the old ones
  v.params(S.K, S.spec.setParams({ ...S.ui, tension: S.ui.tension + 0.02, wash: 0.7 }, fs, S.K, S.R)); hit(6); v.mix(40, 'glide');
  // a soft hit: back to the grid for the shortest stay, then the modes again
  for (let i = 0; i < 200 && v.js.engine !== 'modal'; i++) v.mix(1, 'settling');
  assert.equal(v.js.engine, 'modal', 'modes again');
  hit(7, undefined, 0.002);
  const stay = [];
  for (let i = 0; i < 60; i++) { v.mix(1, 'soft'); stay.push(v.js.engine); }
  assert.ok(stay.includes('grid') && stay.at(-1) === 'modal', `a short stay on the grid (${stay.filter((e) => e === 'grid').length} blocks)`);
  // cleared: silent, then asleep; a hit wakes it
  v.clear(); v.mix(260, 'cleared');
  assert.ok(v.js.asleep, 'asleep after half a second of silence');
  // woken by a silent message: half a second more before it sleeps again
  v.mic(S.grid.ix[3]); v.mix(30, 'woken by the mic');
  assert.ok(!v.js.asleep, 'awake after the mic moved');
  v.mix(200, 'asleep again');
  // a hit due later keeps it awake until it plays
  hit(5, v.clock.t + 0.7); v.mix(300, 'a hit later');
  hit(8, v.clock.t + 0.01); v.mix(120, 'woken');
  const { peak, slept } = v.stats();
  assert.ok(peak > 1e-3 && slept > 10, `played (${peak}) and slept (${slept} blocks)`);
  v.free();
});

test('the hi-hat plays the same: its rod moved by the pedal', { skip }, () => {
  const fs = 44100, S = gridSetup('hihat', fs), T0 = S.spec.rodTarget(S.ui.pedal), G = S.G;
  const v = gridPair(S, fs, { z: T0, v: 0, T: T0, w: 300 });
  v.params(S.K, S.P);
  v.hit({ x: G / 2 + 4, y: G / 2 - 2, w: 1.5, amp: 0.8, durS: 90 });
  v.mix(60, 'open');
  v.act({ T: S.spec.rodTarget(0.95), w: 400 }); v.mix(80, 'closing');
  v.hit({ x: G / 2 - 3, y: G / 2 + 1, w: 1.5, amp: 0.5, durS: 70 }, v.clock.t + 0.02); v.mix(80, 'closed');
  // silent, the rod still creeping: awake until it settles, then asleep
  // silent, then the rod nudged a hair, slowly: awake while it creeps, asleep once it settles
  v.clear();
  for (let i = 0; i < 2000 && !v.js.asleep; i++) v.mix(1, 'settling');
  assert.ok(v.js.asleep, 'asleep');
  const T1 = v.js.ex.act.T + 2e-4;
  v.act({ T: T1, w: 3 });
  const awake = [];
  for (let i = 0; i < 1500 && !v.js.asleep; i++) { v.mix(1, 'the rod creeps'); awake.push(Math.abs(v.js.ex.act.z - T1)); }
  assert.ok(v.js.asleep && awake.length > 300, `awake ${awake.length} blocks while the rod crept`);
  v.mix(20, 'asleep');
  // the rod held a hair off its target, barely moving: awake however slowly it goes
  v.act({ T: T1 + 2e-4, w: 0.02 }); v.mix(400, 'the rod barely moves');
  assert.ok(!v.js.asleep, 'awake while the rod is off its target');
  v.act({ w: 30 }); v.mix(600, 'the rod arrives');
  assert.ok(v.js.asleep, 'asleep once it arrives');
  const { peak, slept } = v.stats();
  assert.ok(peak > 1e-4 && slept > 10, `played (${peak}) and slept (${slept})`);
  v.free();
});

/** The C++ kick parameters (KICK_DEFAULTS filled in), as test/runtime/kick.test.js. */
function cppKickParams(p) {
  const h = rt._rs_kickp_new(), all = { ...KICK_DEFAULTS, ...p };
  for (const [k, val] of Object.entries(all)) {
    const name = str(k);
    if (Array.isArray(val) || val === null) { const list = val ?? [], q = put(list); rt._rs_kickp_list(h, name, q, list.length); rt._free(q); } else rt._rs_kickp_set(h, name, val);
    rt._free(name);
  }
  return h;
}

test('the kick plays the same: strokes now and later, held, the beater, the mics, a retuning, sleep', { skip }, () => {
  const fs = 44100, ui = defaultsFor(kick), { G, R } = kick.grid.cpu, grid = buildGrid(kick, G, R, {});
  const ixp = put(grid.ix, Uint32Array), g = rt._rs_grid_from(G, R, ixp, grid.ix.length), scale = 1 / (30 * 2e-3);
  const make = (u) => {
    const p = kick.modelParams(u), model = kickModel(p, fs), hp = cppKickParams(p), h = rt._rs_kick_model(hp, fs);
    rt._rs_kickp_free(hp);
    const d = kickDisplay(model, grid), hd = rt._rs_kick_display(h, g, 500);
    return { model, h, display: { idx: d.idx, basis: d.basis, ix: grid.ix, scale }, hd };
  };
  const A = make(ui), B = make({ ...ui, tension: 0.8 });
  const beater = (b) => put([b.K, b.p, b.lam]);
  const b0 = kick.beater(ui.hard), bp = beater(b0);
  const v = pair(
    (post, host) => new KickSim('k', post, wasmInstance(), { model: A.model, beater: b0, gain: 1.7, display: A.display, NN: grid.NN }, host),
    () => rt._rs_ksim_new(A.h, bp, 1.7, A.hd, ixp, grid.ix.length, scale, grid.NN, RATE));
  rt._free(bp);
  const { js, c } = v;
  const stroke = (s, at) => {
    js.onMessage({ t: 'stroke', ...s, at });
    const kin = s.kin ? put(s.kin, Float32Array) : 0;
    rt._rs_ksim_stroke(c, s.v, s.hold ?? 0, kin, s.kin?.length ?? 0, 0, 0, at ?? NONE);
    if (kin) rt._free(kin);
  };
  stroke({ v: kick.speed(1) });
  v.mix(60, 'stroke');
  stroke({ v: kick.speed(0.5), kin: strikeWeights(A.model, 0.6) }, v.clock.t + 0.0371);
  stroke({ v: kick.speed(0.7) }, v.clock.t + 0.0372);
  v.mix(80, 'strokes later');
  stroke({ v: kick.speed(0.8), hold: kick.hold }); v.mix(40, 'held');
  js.onMessage({ t: 'release' }); rt._rs_ksim_release(c); v.mix(30, 'released');
  const b1 = kick.beater(0.9), bq = put([b1.K, b1.p, b1.lam]);
  js.onMessage({ t: 'beater', beater: b1 }); rt._rs_ksim_beater(c, b1.K, b1.p, b1.lam); rt._free(bq);
  const fm = str('front'), out = put([0.8, 0.2]);
  js.onMessage({ t: 'mic', mic: 'front', gain: 2.2, outside: { front: 0.8, top: 0.2 } }); rt._rs_ksim_mic(c, fm, 2.2, out); rt._free(fm); rt._free(out);
  stroke({ v: kick.speed(0.9) }); v.mix(60, 'front mic');
  // retuned while it rings
  js.onMessage({ t: 'model', model: B.model, display: B.display, NN: grid.NN });
  rt._rs_ksim_model(c, B.h, 0, NONE, B.hd, ixp, grid.ix.length, scale, grid.NN);
  v.mix(40, 'retuned');
  js.onMessage({ t: 'clear' }); rt._rs_sim_clear(c); v.mix(260, 'cleared');
  assert.ok(js.asleep, 'asleep');
  stroke({ v: kick.speed(0.3) }, v.clock.t + 0.7); v.mix(300, 'a stroke later');   // kept awake until it plays
  stroke({ v: kick.speed(0.4) }, v.clock.t + 0.01); v.mix(60, 'woken');
  const { peak, slept } = v.stats();
  assert.ok(peak > 1e-3 && slept > 10, `played (${peak}) and slept (${slept})`);
  v.free();
  for (const x of [A, B]) { rt._rs_kick_display_free(x.hd); rt._rs_kick_free(x.h); }
  rt._rs_grid_free(g); rt._free(ixp);
});

test('the guitar plays the same: notes, hammer-ons, bends, damping, new tables, the amp, sleep', { skip }, () => {
  const fs = 44100, tables = { age: 2, pickup: 0.7, action: 1.2e-3, relief: 1.5e-4 }, amp = { tone: 0.6, drive: 0.4 };
  const arr = (t) => put([t.age, t.pickup, t.action, t.relief]), knobs = (a) => put([a.tone ?? NONE, a.drive ?? NONE, a.mid ?? NONE, a.inGain ?? NONE]);
  const tp = arr(tables), kp = knobs(amp);
  const v = pair(
    (post, host) => new StringSim('g', post, wasmInstance(), { inst: 'guitar', fs, tables, gain: 0.7, amp: { kind: 'guitar', ...amp } }, host),
    () => { const i = str('guitar'), c = rt._rs_ssim_new(i, fs, tp, 0.7, 1, kp, RATE); rt._free(i); return c; });
  rt._free(tp); rt._free(kp);
  const { js, c } = v;
  const pl = (h) => ({ x: 0.12, width: 0.012, angle: 1.2, force: 3, time: 0.01, ...h });
  const note = (s, fret, how, hold, at, later) => {
    js.onMessage({ t: 'note', s, fret, how: how && pl(how), hold, at, later });
    const hp = how ? put(Object.values(pl(how))) : 0;
    rt._rs_ssim_note(c, s, fret, hp, hold ?? NONE, at ?? NONE, later ?? NONE);
    if (hp) rt._free(hp);
  };
  const off = (s, damp, at) => { js.onMessage({ t: 'off', s, damp, at }); rt._rs_ssim_off(c, s, damp, at ?? NONE, NONE); };
  const bend = (s, semis, vib, at) => { js.onMessage({ t: 'bend', s, semis, vib, at }); rt._rs_ssim_bend(c, s, semis, vib, at ?? NONE, NONE); };
  // a strum (each string a little later), then a hammer-on and a pull-off
  for (let s = 0; s < 6; s++) note(s, [0, 2, 2, 1, 0, 0][s], { force: 2 + s / 3 }, 0, undefined, 0.012 * s);
  v.mix(60, 'strum');
  note(2, 4, null, null, v.clock.t + 0.01); note(2, 2, null, null, v.clock.t + 0.05);
  v.mix(40, 'hammer-on, pull-off');
  bend(1, 1.5, 0.3, v.clock.t + 0.005); v.mix(40, 'bend');
  bend(1, 0, 0); off(0, 25, v.clock.t + 0.02); v.mix(30, 'damped');
  // new tables for every string, and the amp turned
  const t2 = { ...tables, pickup: 0.1, age: 5 }, p2 = arr(t2);
  js.onMessage({ t: 'strings', tables: t2 }); rt._rs_ssim_tables(c, p2, NONE, NONE); rt._free(p2);
  const a2 = { drive: 0.9, mid: 0.3 }, k2 = knobs(a2);
  js.onMessage({ t: 'amp', amp: a2 }); rt._rs_ssim_amp(c, k2); rt._free(k2);
  note(3, 5, { force: 4, x: 0.05 }, 2); v.mix(60, 'new tables');
  // muted, cleared, asleep; a note wakes it
  for (let s = 0; s < 6; s++) off(s, 400);
  js.onMessage({ t: 'clear' }); rt._rs_sim_clear(c);
  v.mix(300, 'cleared');
  assert.ok(js.asleep, 'asleep');
  for (let s = 0; s < 6; s++) assert.equal(rt._rs_ssim_fret(c, s), js.e.model.frets[s], `fret ${s} kept`);
  note(4, 3, { force: 3 }, undefined, v.clock.t + 0.02); v.mix(60, 'woken');
  const { peak, slept } = v.stats();
  assert.ok(peak > 1e-3 && slept > 10, `played (${peak}) and slept (${slept})`);
  v.free();
});
