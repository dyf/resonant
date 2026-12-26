/**
 * The C++ runtime's grid core (runtime/src/core.cpp), as src/cpu/core.js played it (docs/native.md, step 3,
 * module 4). Needs npm run runtime.
 *
 * Each grid instrument is set up as a voice is (its default settings, its grid, the plate coupling) and plays a
 * script for a second: hits, a finger pressed and rubbed, the hi-hat's rod, a change of parameters that glides, in
 * batches of odd sizes. The samples after every batch, and the state now and then (displacement now and before,
 * energy), are what the JavaScript core on dist/kit.wasm produced, to the bit (frozen in test/fixtures/core.json).
 * Then a state is moved over (setState) into a fresh core, which plays on from it.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { rampTo, carriesFor } from '../../src/engine/params.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { airyModes } from '../../src/engine/coupling.js';
import { probeOperators } from '../../src/modal/modes.js';
import { rt, skip, put, f32, specIndex, withStr, cppCore } from '../engine.js';
import { frozen } from '../fixtures/frozen.js';

const check = skip ? null : frozen('core');
const F = { finger: 0, fx: 1, fy: 2, frad: 3, press: 4, rub: 5, mk: 6, seed: 7, samp: 8, az: 9, av: 10, aT: 11, aw: 12 };
const GRID = Object.values(INSTRUMENTS);

/** A core set up as a voice's is. */
function setUp(spec, ui) {
  const grid = buildGrid(spec, spec.grid.cpu.G, spec.grid.cpu.R, ui), s = specIndex(spec.id);
  let airy = null;
  if (spec.coupling) {
    let L = null;
    if (spec.coupling.kind !== 'stretch') { const probe = cppCore(spec); L = probeOperators(probe, spec, grid).L; probe.close(); }
    airy = airyModes(L, grid, spec.coupling.airyModes, spec.coupling.kind);
  }
  const make = () => {
    const c = rt._rs_core_new(s), g = withStr(ui.shape ?? 'default', (sh) => rt._rs_grid_new(s, grid.G, grid.R, sh));
    rt._rs_core_setup(c, g);
    rt._rs_grid_free(g);
    if (spec.coupling) loadStress(c, airy);
    return c;
  };
  return { grid, c: make(), make, s };
}
function loadStress(c, a) {
  if (a?.psi) { const p = put(a.psi, Float32Array); rt._rs_core_stress(c, a.na, a.NI, p); rt._free(p); } else rt._rs_core_stress(c, 0, 0, 0);
}
const state = (c, NN) => ({ now: f32(rt._rs_core_state(c, 0), NN).slice(), before: f32(rt._rs_core_state(c, 1), NN).slice(), energy: f32(rt._rs_core_state(c, 2), NN).slice() });

const RATE = 48000, K = 4, BATCHES = [128, 37, 256, 1, 90, 128, 333];

for (const spec of GRID) {
  const outlines = spec.id === 'drum' ? ['round', 'star'] : [undefined];
  for (const shape of outlines) test(`the grid core plays as it did: ${spec.id}${shape ? ` (${shape})` : ''}`, { skip }, () => {
    const name = `${spec.id}${shape ? ` (${shape})` : ''}`;
    const ui = { ...defaultsFor(spec), ...(shape ? { shape } : {}) };
    const { grid, c, make, s } = setUp(spec, ui), G = grid.G, NN = grid.NN;
    const P0 = spec.setParams(ui, RATE, K, grid.R), names = spec.params;
    const P1 = { ...P0, [names[0]]: P0[names[0]] * 0.8 };   // a retuning, which glides
    const dbl = (P) => put(names.map((n) => P[n]));
    const cx = rt._rs_ex_new(), out = rt._malloc(4 * 4096), set = (f, v) => rt._rs_ex_set(cx, F[f], v);
    set('mk', grid.ix[grid.ix.length >> 2]); set('frad', 2.5);
    const hit = (h, at) => rt._rs_add_hit(cx, h.x, h.y, h.w, h.amp, h.durS, at);
    hit({ x: G / 2 + 2, y: G / 2, w: 1.5, amp: 0.4, durS: 20 }, 0);
    let P = P0, samp = 0, b = 0, peak = 0;
    const script = [
      [0.15, () => { set('fx', G / 2 - 4); set('fy', G / 2 + 1); set('finger', 1); }],
      [0.25, () => set('rub', 0.7)],
      [0.35, () => set('finger', 0)],
      [0.4, () => hit({ x: G / 2 - 3, y: G / 2 + 2, w: 1.2, amp: 0.3, durS: 15 }, Math.round(0.4 * RATE) + 17)],
      [0.5, () => { set('aT', 0.4); set('aw', 200); }],
      [0.6, () => { const p = dbl(P1), q = dbl(P0); rt._rs_ramp_to(s, cx, p, q, RATE, 0, 0.03); rt._free(p); rt._free(q); P = P1; }],
    ];
    const run = (core, k) => { const p = dbl(P), got = rt._rs_core_run(core, k, p, cx, K, RATE, out); rt._free(p); return f32(out, got).slice(); };
    while (samp < RATE) {
      while (script.length && samp >= script[0][0] * RATE) script.shift()[1]();
      const k = Math.min(BATCHES[b % BATCHES.length], RATE - samp), what = `${name} batch ${b} (sample ${samp})`;
      const o = run(c, k);
      assert.equal(o.length, k, `${what}: samples`);
      for (const v of o) peak = Math.max(peak, Math.abs(v));
      check(`${what}: samples`, o);
      if (b % 16 === 0) check(`${what}: state`, state(c, NN));
      samp += k; b++;
    }
    assert.ok(peak > (spec.stick ? 1e-6 : 1e-4) && Number.isFinite(peak), `${spec.id} made a sound (${peak})`);
    check(`${name} the end: state`, state(c, NN));

    // a state moved over (as from the modal engine): into a fresh core, which plays on
    const st = state(c, NN), carries = carriesFor(spec, grid, st.now, st.before), c2 = make();
    const first = carries[spec.carries?.[0]], p = [put(st.now, Float32Array), put(st.before, Float32Array), first ? put(first, Float32Array) : 0, put(st.energy, Float32Array)];
    rt._rs_core_set_state(c2, ...p);
    p.forEach((q) => q && rt._free(q));
    check(`${name} just after setState: state`, state(c2, NN));
    hit({ x: G / 2, y: G / 2 - 2, w: 1.4, amp: 0.35, durS: 18 }, rt._rs_ex_get(cx, F.samp));
    for (let i = 0; i < 40; i++) check(`${name} after setState, call ${i}`, run(c2, 128));
    check(`${name} after setState: state`, state(c2, NN));   // the energy too (it lights the drawing)
    rt._rs_core_free(c); rt._rs_core_free(c2); rt._rs_ex_free(cx); rt._free(out);
  });
}
