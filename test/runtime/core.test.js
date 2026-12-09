/**
 * The C++ runtime's grid core (runtime/src/core.cpp) against src/cpu/core.js (docs/native.md, step 3, module 4).
 * Needs npm run runtime.
 *
 * Each grid instrument is set up as a voice is (its default settings, its grid, the plate coupling), in the
 * JavaScript core on dist/kit.wasm and in the C++ core on the same C built by Emscripten, and both play the same
 * script for a second: hits, a finger pressed and rubbed, the hi-hat's rod, a change of parameters that glides,
 * in batches of odd sizes. The samples and the state (displacement now and before, energy) must agree after every
 * batch. Then a state is moved over (setState) and both play on from it.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { makeExcitation, addHit, rampTo, carriesFor } from '../../src/engine/params.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { cpuCore } from '../unit/helpers.js';
import { airyModes } from '../../src/engine/coupling.js';
import { probeOperators } from '../../src/modal/modes.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();
const specIndex = (id) => { for (let s = 0; s < rt._rs_spec_count(); s++) if (rt.UTF8ToString(rt._rs_spec_id(s)) === id) return s; return -1; };
const F = { finger: 0, fx: 1, fy: 2, frad: 3, press: 4, rub: 5, mk: 6, seed: 7, samp: 8, az: 9, av: 10, aT: 11, aw: 12 };
const GRID = Object.values(INSTRUMENTS);

function put(arr, T = Float32Array) {
  const p = rt._malloc(arr.length * T.BYTES_PER_ELEMENT || 8);
  new T(rt.HEAPU8.buffer, p, arr.length).set(arr);
  return p;
}
const view = (p, n) => new Float32Array(rt.HEAPU8.buffer, p, n);

/** Both cores, set up alike. */
function pair(spec, ui) {
  const grid = buildGrid(spec, spec.grid.cpu.G, spec.grid.cpu.R, ui), s = specIndex(spec.id);
  const js = cpuCore(spec);
  js.setup(grid);
  let airy = null;
  if (spec.coupling) {
    const L = spec.coupling.kind === 'stretch' ? null : probeOperators(cpuCore(spec), spec, grid).L;
    js.setAiry(airy = airyModes(L, grid, spec.coupling.airyModes, spec.coupling.kind));
  }
  const sh = rt.stringToNewUTF8(ui.shape ?? 'default'), g = rt._rs_grid_new(s, grid.G, grid.R, sh);
  rt._free(sh);
  const c = rt._rs_core_new(s);
  rt._rs_core_setup(c, g);
  rt._rs_grid_free(g);
  if (spec.coupling) {
    loadStress(c, airy);
  }
  return { grid, js, c, s, airy };
}
function loadStress(c, a) {
  if (a?.psi) { const p = put(a.psi); rt._rs_core_stress(c, a.na, a.NI, p); rt._free(p); } else rt._rs_core_stress(c, 0, 0, 0);
}

/** A voice's excitation on both sides, changed alike. */
function excitation(grid) {
  const ex = makeExcitation(), cx = rt._rs_ex_new(), mk = grid.ix[grid.ix.length >> 2];
  ex.mk = mk; ex.frad = 2.5; rt._rs_ex_set(cx, F.mk, mk); rt._rs_ex_set(cx, F.frad, 2.5);
  return {
    ex, cx,
    set(f, v, apply) { apply(ex, v); rt._rs_ex_set(cx, F[f], v); },
    hit(h, at) { addHit(ex, h, at); rt._rs_add_hit(cx, h.x, h.y, h.w, h.amp, h.durS, at); },
  };
}

function compareState(js, c, NN, what) {
  const st = js.getState(), e = js.state().e;
  for (const [name, a, b] of [['now', st.cur, view(rt._rs_core_state(c, 0), NN)], ['before', st.prev, view(rt._rs_core_state(c, 1), NN)],
    ['energy', e, view(rt._rs_core_state(c, 2), NN)]])
    for (let i = 0; i < NN; i++) if (a[i] !== b[i]) assert.fail(`${what}: ${name}, cell ${i}: ${b[i]} vs ${a[i]}`);
}

const RATE = 48000, K = 4, BATCHES = [128, 37, 256, 1, 90, 128, 333];

for (const spec of GRID) {
  const outlines = spec.id === 'drum' ? ['round', 'star'] : [undefined];
  for (const shape of outlines) test(`the grid cores play the same: ${spec.id}${shape ? ` (${shape})` : ''}`, { skip }, () => {
    const ui = { ...defaultsFor(spec), ...(shape ? { shape } : {}) };
    const { grid, js, c, s, airy } = pair(spec, ui), G = grid.G, NN = grid.NN;
    const P0 = spec.setParams(ui, RATE, K, grid.R), names = spec.params;
    const P1 = { ...P0, [names[0]]: P0[names[0]] * 0.8 };   // a retuning, which glides
    const dbl = (P) => put(names.map((n) => P[n]), Float64Array);
    const x = excitation(grid), out = rt._malloc(4 * 4096);
    x.hit({ x: G / 2 + 2, y: G / 2, w: 1.5, amp: 0.4, durS: 20 }, 0);
    let P = P0, samp = 0, b = 0, peak = 0;
    const script = [
      [0.15, () => { x.set('fx', G / 2 - 4, (e, v) => { e.fpos[0] = v; }); x.set('fy', G / 2 + 1, (e, v) => { e.fpos[1] = v; }); x.set('finger', 1, (e) => { e.finger = true; }); }],
      [0.25, () => x.set('rub', 0.7, (e, v) => { e.rub = v; })],
      [0.35, () => x.set('finger', 0, (e) => { e.finger = false; })],
      [0.4, () => x.hit({ x: G / 2 - 3, y: G / 2 + 2, w: 1.2, amp: 0.3, durS: 15 }, Math.round(0.4 * RATE) + 17)],
      [0.5, () => { x.set('aT', 0.4, (e, v) => { e.act.T = v; }); x.set('aw', 200, (e, v) => { e.act.w = v; }); }],
      [0.6, () => { rampTo(x.ex, spec, P1, P0, RATE); const p = dbl(P1), q = dbl(P0); rt._rs_ramp_to(s, x.cx, p, q, RATE, 0, 0.03); rt._free(p); rt._free(q); P = P1; }],
    ];
    while (samp < RATE) {
      while (script.length && samp >= script[0][0] * RATE) script.shift()[1]();
      const k = Math.min(BATCHES[b % BATCHES.length], RATE - samp), what = `batch ${b} (sample ${samp})`;
      const a = js.run(k, P, x.ex, K, RATE).slice();
      const p = dbl(P), got = rt._rs_core_run(c, k, p, x.cx, K, RATE, out);
      rt._free(p);
      assert.equal(got, a.length, `${what}: samples`);
      const o = view(out, got);
      for (let i = 0; i < got; i++) {
        peak = Math.max(peak, Math.abs(a[i]));
        if (!Object.is(o[i], a[i])) assert.fail(`${what}: sample ${i}: ${o[i]} vs ${a[i]}`);
      }
      if (b % 16 === 0) compareState(js, c, NN, what);
      samp += k; b++;
    }
    assert.ok(peak > 1e-4 && Number.isFinite(peak), `${spec.id} made a sound (${peak})`);
    compareState(js, c, NN, 'the end');

    // a state moved over (as from the modal engine): into a fresh core on each side, and both play on
    const st = js.getState(), e = js.state().e.slice(), carries = carriesFor(spec, grid, st.cur, st.prev);
    const c2 = rt._rs_core_new(s), g2 = rt.stringToNewUTF8(ui.shape ?? 'default'), gg = rt._rs_grid_new(s, G, grid.R, g2);
    rt._free(g2); rt._rs_core_setup(c2, gg); rt._rs_grid_free(gg);
    const js2 = cpuCore(spec);
    js2.setup(grid);
    if (spec.coupling) { loadStress(c2, airy); js2.setAiry(airy); }
    const first = carries[spec.carries?.[0]], pc = put(st.cur), pp = put(st.prev), pe = put(e), pk = first ? put(first) : 0;
    rt._rs_core_set_state(c2, pc, pp, pk, pe);
    [pc, pp, pe, pk].forEach((q) => q && rt._free(q));
    js2.setState({ cur: st.cur, prev: st.prev, carries, e });
    compareState(js2, c2, NN, 'just after setState');
    x.hit({ x: G / 2, y: G / 2 - 2, w: 1.4, amp: 0.35, durS: 18 }, x.ex.samp);
    for (let i = 0; i < 40; i++) {
      const a = js2.run(128, P, x.ex, K, RATE).slice(), p = dbl(P), got = rt._rs_core_run(c2, 128, p, x.cx, K, RATE, out);
      rt._free(p);
      const o = view(out, got);
      for (let j = 0; j < got; j++) if (o[j] !== a[j]) assert.fail(`after setState, call ${i}: sample ${j}: ${o[j]} vs ${a[j]}`);
    }
    compareState(js2, c2, NN, 'after setState');   // the energy too (it lights the drawing)
    rt._rs_core_free(c); rt._rs_core_free(c2); rt._rs_ex_free(x.cx); rt._free(out); js.close(); js2.close();
  });
}
