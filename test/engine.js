/**
 * The engine's test build (dist/runtime/runtime_test.mjs, npm run runtime) for tests in Node: the module, memory
 * helpers, and cppCore, a grid core on the C++ with what tests used of src/cpu/core.js's CpuCore.
 *
 *   import { rt, skip, cppCore } from '../engine.js';
 *   test('...', { skip }, () => { const core = cppCore(spec); core.setup(grid); core.run(k, P, ex, K, fs); });
 */
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { advance } from '../src/engine/params.js';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const MOD = join(ROOT, 'dist', 'runtime', 'runtime_test.mjs');
export const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
export const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

export const f32 = (p, n) => new Float32Array(rt.HEAPU8.buffer, p, n);
export const f64 = (p, n) => new Float64Array(rt.HEAPU8.buffer, p, n);
export const i32 = (p, n) => new Int32Array(rt.HEAPU8.buffer, p, n);
export const u32 = (p, n) => new Uint32Array(rt.HEAPU8.buffer, p, n);
/** A copy of arr on the C++ heap (free it with rt._free). */
export function put(arr, T = Float64Array) {
  const p = rt._malloc(Math.max(8, arr.length * T.BYTES_PER_ELEMENT));
  new T(rt.HEAPU8.buffer, p, arr.length).set(arr);
  return p;
}
/** fn(pointer to s as C text), freed after. */
export function withStr(s, fn) {
  const p = rt.stringToNewUTF8(s);
  try { return fn(p); } finally { rt._free(p); }
}
export const specIndex = (id) => {
  for (let s = 0; s < rt._rs_spec_count(); s++) if (rt.UTF8ToString(rt._rs_spec_id(s)) === id) return s;
  throw new Error(`no instrument ${id}`);
};

const F = { finger: 0, fx: 1, fy: 2, frad: 3, press: 4, rub: 5, mk: 6, seed: 7, samp: 8, az: 9, av: 10, aT: 11, aw: 12 };
/** The C++ excitation for a JavaScript one (src/engine/params.js makeExcitation): free it with rt._rs_ex_free. */
export function cppExcitation(ex, spec) {
  const cx = rt._rs_ex_new(), set = (f, v) => rt._rs_ex_set(cx, f, v);
  set(F.finger, ex.finger ? 1 : 0); set(F.fx, ex.fpos[0]); set(F.fy, ex.fpos[1]); set(F.frad, ex.frad);
  set(F.press, ex.press); set(F.rub, ex.rub); set(F.mk, ex.mk); set(F.seed, ex.seed); set(F.samp, ex.samp);
  if (ex.act) { set(F.az, ex.act.z); set(F.av, ex.act.v); set(F.aT, ex.act.T); set(F.aw, ex.act.w); }
  for (const h of ex.hits) rt._rs_add_hit(cx, h.x, h.y, h.w, h.amp, h.durS, h.startS);
  rt._rs_ex_last_hit(cx, ex.lastHit ?? -1e9);
  if (ex.ramps && spec?.ramps) {   // the glides rampTo set, in spec.ramps order
    const r = put(spec.ramps.flatMap((n) => { const x = ex.ramps[n]; return [x.from, x.to, x.t0, x.t1]; }));
    rt._rs_ex_ramps(cx, r, spec.ramps.length);
    rt._free(r);
  }
  return cx;
}

/**
 * A grid core on the C++ (runtime/src/core.cpp), as tests used src/cpu/core.js's: setup(grid, shape), reset(),
 * setAiry(airy), run(k, P, ex, K, fs) (P by name, ex a JavaScript excitation, moved on as the run moves it),
 * state() (views of u and e, valid until the next call), getState(), setState(), close().
 */
export function cppCore(spec) {
  const s = specIndex(spec.id), c = rt._rs_core_new(s);
  let g = 0, NN = 0, out = 0, outN = 0;
  const core = {
    spec,
    /** The grid as the C++ builds it for this outline (default: the first), checked against the JavaScript's. */
    setup(grid, shape) {
      if (g) rt._rs_grid_free(g);
      g = withStr(shape ?? grid.shape ?? 'default', (sh) => rt._rs_grid_new(s, grid.G, grid.R, sh));
      const n = rt._rs_grid_nix(g), ix = new Uint32Array(rt.HEAPU8.buffer, rt._rs_grid_data(g, 1), n);
      if (n !== grid.ix.length || ix.some((k, i) => k !== grid.ix[i])) throw new Error(`${spec.id}: the C++ grid is not this one (outline ${shape})`);
      rt._rs_core_setup(c, g);
      NN = grid.NN;
      core.grid = grid;
    },
    reset() { rt._rs_core_reset(c); },
    setAiry(airy) {
      if (!airy) { rt._rs_core_stress(c, ~0 >>> 0, 0, 0); return; }
      if (!airy.psi) { rt._rs_core_stress(c, 0, 0, 0); return; }   // stretching: no stress modes
      const p = put(airy.psi, Float32Array);
      rt._rs_core_stress(c, airy.na, airy.NI, p);
      rt._free(p);
    },
    run(k, P, ex, K, fs) {
      const pp = put(spec.params.map((n) => P[n] ?? 0)), cx = cppExcitation(ex, spec);
      if (outN < k) { if (out) rt._free(out); out = rt._malloc(4 * k); outN = k; }
      const got = rt._rs_core_run(c, k, pp, cx, K, fs, out);
      rt._free(pp); rt._rs_ex_free(cx);
      ex.seed = (ex.seed * 1664525 + 1013904223) >>> 0;   // as packing a batch moves it (the rub's noise)
      advance(ex, k, fs);
      return f32(out, got).slice();
    },
    state() { return { u: f32(rt._rs_core_state(c, 0), NN), e: f32(rt._rs_core_state(c, 2), NN) }; },
    getState() { return { cur: f32(rt._rs_core_state(c, 0), NN).slice(), prev: f32(rt._rs_core_state(c, 1), NN).slice() }; },
    setState({ cur, prev, carries = {}, e }) {
      const carry = spec.carries?.[0] && carries[spec.carries[0]];
      const p = [put(cur, Float32Array), put(prev, Float32Array), carry ? put(carry, Float32Array) : 0, e ? put(e, Float32Array) : 0];
      rt._rs_core_set_state(c, ...p);
      p.forEach((q) => q && rt._free(q));
    },
    close() { rt._rs_core_free(c); if (g) rt._rs_grid_free(g); if (out) rt._free(out); },
  };
  return core;
}
