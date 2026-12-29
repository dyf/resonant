/**
 * The grid instruments in the engine's test build, played by themselves: a core or the GPU's kernel, a grid, and what excites it,
 * without a session or a voice.
 *
 *   import { GRIDS, buildGrid, Excitation, cppCore } from '../grids.js';
 *   const spec = GRIDS.drum, { G, R } = spec.grid.cpu, grid = buildGrid(spec, G, R, ui), core = cppCore(spec, grid);
 *   const ex = new Excitation({ mk: grid.ix[7] }); ex.hit({ x: G / 2, y: G / 2, w: 1.5, amp: 0.5, durS: 10 });
 *   const K = spec.steps(ui, fs, R), samples = core.run(128, spec.setParams(ui, fs, K, R), ex, K, fs);
 *
 * ui: settings by name, as the controls have them (a shape by its name or its number), and physics.<value>; what is not in it is as
 * the engine has it by default. Parameters are objects by name.
 */
import { rt, skip, put, f32, withStr, Pickup } from './engine.js';

/** fn(pointer), its n numbers of type T copied out. */
function written(n, T, fn) {
  const p = rt._malloc(Math.max(8, n * T.BYTES_PER_ELEMENT));
  try { fn(p); return new T(rt.HEAPU8.buffer, p, n).slice(); } finally { rt._free(p); }
}
/** fn(a pointer to each array), freed after. */
function held(arrays, fn) {
  const ps = arrays.map((a) => (a ? put(a, a.constructor === Array ? Float64Array : a.constructor) : 0));
  try { return fn(...ps); } finally { for (const p of ps) if (p) rt._free(p); }
}

/** One of them, as the engine describes it (runtime/include/resonant/spec.hpp), and what its controls set. */
class GridSpec {
  constructor(s, json) { this.s = s; Object.assign(this, json); }
  /** The settings it takes: its inputs, and its physical values. */
  #values(ui, fn) {
    const names = [...this.inputs, 'shape', ...this.physics.map((p) => `physics.${p.id}`)];
    const shape = typeof ui.shape === 'number' ? ui.shape : Math.max(0, this.shapes.indexOf(ui.shape));
    return withStr(names.join(','), (n) => held([names.map((k) => (k === 'shape' ? shape : ui[k] ?? NaN))], (v) => fn(n, v, names.length)));
  }
  /** Steps a sample, that either engine can take; and that the CPU takes, as few or fewer. */
  steps(ui, fs, R) { return this.#values(ui, (names, v, n) => rt._rs_steps_for(this.s, names, v, n, fs, R, 0)); }
  cpuSteps(ui, fs, R) { return this.#values(ui, (names, v, n) => rt._rs_steps_for(this.s, names, v, n, fs, R, 1)); }
  setParams(ui, fs, K, R) {
    const P = written(this.params.length, Float64Array, (o) => this.#values(ui, (names, v, n) => {
      if (rt._rs_params_for(this.s, names, v, n, fs, K, R, o) !== this.params.length) throw new Error(`${this.id}: other parameters`);
    }));
    return Object.fromEntries(this.params.map((n, i) => [n, P[i]]));
  }
  /** Parameters by name as a list, in order (those not there: 0). */
  list(P) { return this.params.map((n) => P[n] ?? 0); }
  /** Where the hi-hat's rod is with the pedal pressed so far. */
  rodTarget(pedal) { return this.rod[0] * (1 - pedal) * (1 - pedal) - pedal * this.rod[1]; }
}
/** The drum, the cymbal and the hi-hat, by id. */
export const GRIDS = skip ? {} : Object.fromEntries(JSON.parse(rt.UTF8ToString(rt._rs_specs_json())).map((x, s) => [x.id, new GridSpec(s, x)]));

/** The engine's grid itself: fn(its handle), freed after. */
export function withGrid(spec, G, R, shape, fn) {
  const g = withStr(shape ?? 'default', (sh) => rt._rs_grid_new(spec.s, G, R, sh));
  try { return fn(g); } finally { rt._rs_grid_free(g); }
}
/** All there is of it, copied: the cells inside (a flag each, and their numbers in order), the fields, the drawing's mask, the rows' first and last cells. */
export function gridOf(g, G, R, fields = [], shape) {
  const NN = G * G, view = (T, what, n) => new T(rt.HEAPU8.buffer, rt._rs_grid_data(g, what), n).slice();
  return { G, R, NN, shape, inside: view(Uint8Array, 0, NN), ix: view(Uint32Array, 1, rt._rs_grid_nix(g)), tex: view(Uint8Array, 2, 4 * NN),
    lo: view(Uint32Array, 3, G), hi: view(Uint32Array, 4, G), fields: Object.fromEntries(fields.map((f, i) => [f, view(Float32Array, 10 + i, NN)])) };
}
export const buildGrid = (spec, G, R, ui = {}) => withGrid(spec, G, R, ui.shape, (g) => gridOf(g, G, R, spec.fields, ui.shape));

// (runtime/test/api.cpp's order)
const FIELDS = ['finger', 'fx', 'fy', 'frad', 'press', 'rub', 'mk', 'seed', 'samp', 'az', 'av', 'aT', 'aw', 'nhits', 'lastHit'];
/** What excites a grid (resonant/params.hpp): hits, the finger, the rod; mk: the cell the microphone is on. Running a batch moves it on. */
export class Excitation {
  constructor(values = {}) {
    this.h = rt._rs_ex_new();
    // the rod, moving towards T at rate w
    this.act = Object.defineProperties({}, Object.fromEntries(['z', 'v', 'T', 'w'].map((k) => [k, { enumerable: true, get: () => this.get(`a${k}`), set: (x) => this.set(`a${k}`, x) }])));
    Object.assign(this, values);
  }
  get(f) { return rt._rs_ex_get(this.h, FIELDS.indexOf(f)); }
  set(f, v) { rt._rs_ex_set(this.h, FIELDS.indexOf(f), v); }
  get fpos() { return [this.get('fx'), this.get('fy')]; }
  set fpos([x, y]) { this.set('fx', x); this.set('fy', y); }
  /** The finger touches, or still settles or rings from a rub. */
  get active() { return rt._rs_ex_active(this.h) === 1; }
  /** A hit (x, y and w in cells; durS in samples) from sample `at`. */
  hit(h, at = h.startS ?? 0) { rt._rs_add_hit(this.h, h.x, h.y, h.w, h.amp, h.durS, at); }
  /** New parameters: the ramped ones glide to them. */
  rampTo(spec, P, prev, fs, stepsChanged = false, over = 0.03) {
    held([spec.list(P), prev && spec.list(prev)], (p, q) => rt._rs_ramp_to(spec.s, this.h, p, q, fs, stepsChanged ? 1 : 0, over));
  }
  advance(k, fs) { rt._rs_advance(this.h, k, fs); }
  /** The parameter block for the next k samples (its bytes), and on by them. */
  pack(spec, P, K, k, fs) { return written(layout(spec).size, Uint8Array, (o) => held([spec.list(P)], (p) => rt._rs_pack(spec.s, this.h, p, K, k, fs, o))); }
  free() { rt._rs_ex_free(this.h); }
}
for (const f of ['finger', 'frad', 'press', 'rub', 'mk', 'seed', 'samp', 'nhits', 'lastHit'])
  Object.defineProperty(Excitation.prototype, f, { get() { return this.get(f); }, set(v) { this.set(f, Number(v)); } });

/** The parameter block's size in bytes, and off(name): the word a parameter is at. */
export const layout = (spec) => ({ size: rt._rs_layout_size(spec.s), off: (name) => withStr(name, (n) => rt._rs_layout_off(spec.s, n)) });

/**
 * A grid core (runtime/src/core.cpp) on a grid: run(k, P, ex, K, fs), its samples; state() (views of the displacement u and the
 * energy e, valid until the next call), getState(), setState(), retimeSticks(), reset(), close().
 */
export function cppCore(spec, grid) {
  const c = rt._rs_core_new(spec.s);
  let g = 0, NN = 0;
  const core = {
    spec,
    setup(to) {
      if (g) rt._rs_grid_free(g);
      g = withStr(to.shape ?? 'default', (sh) => rt._rs_grid_new(spec.s, to.G, to.R, sh));
      rt._rs_core_setup(c, g);
      NN = to.NN;
      core.grid = to;
    },
    reset() { rt._rs_core_reset(c); },
    run(k, P, ex, K, fs) { return written(k, Float32Array, (o) => held([spec.list(P)], (p) => rt._rs_core_run(c, k, p, ex.h, K, fs, o))); },
    state() { return { u: f32(rt._rs_core_state(c, 0), NN), e: f32(rt._rs_core_state(c, 2), NN) }; },
    getState() { return { cur: f32(rt._rs_core_state(c, 0), NN).slice(), prev: f32(rt._rs_core_state(c, 1), NN).slice() }; },
    /** The displacement now and a step ago (and the energy); what else it carries, the last step's Laplacian, from them. */
    setState({ cur, prev, e }) { held([cur, prev, laplacian(core.grid, prev), e], (...p) => rt._rs_core_set_state(c, ...p)); },
    /** The step got `ratio` times shorter: the motion kept (setState's displacements, and the sticks). */
    retime(ratio) {
      const { cur, prev } = core.getState();
      core.setState({ cur, prev: retime(cur, prev, ratio) });
      rt._rs_core_retime_sticks(c, ratio);
    },
    /** The state struct's bytes, and the parameter block the last run wrote. */
    raw() { return new Uint8Array(rt.HEAPU8.buffer, rt._rs_core_raw(c), rt._rs_core_raw_size(c)).slice(); },
    paramBlock() { return new Uint8Array(rt.HEAPU8.buffer, rt._rs_core_params(c), layout(spec).size).slice(); },
    close() { rt._rs_core_free(c); if (g) rt._rs_grid_free(g); },
  };
  if (grid) core.setup(grid);
  return core;
}

/** The displacement a step ago when steps get `ratio` times shorter. */
export const retime = (cur, prev, ratio) => written(cur.length, Float32Array, (o) => held([cur, prev], (a, b) => rt._rs_retime(a, b, o, cur.length, ratio)));
/** v's five-point Laplacian on the cells inside. */
export const laplacian = (grid, v) => written(v.length, Float32Array, (o) => held([grid.ix, v], (ix, p) => rt._rs_laplacian(grid.G, ix, grid.ix.length, p, o, v.length)));

/** What an instrument's pickup and gain make of its samples: a function of each batch. */
export function pickupOf(spec, fs = 48000) {
  const p = new Pickup(spec.pickup, rt._rs_pickup_gain(spec.pickup, spec.gain, 48000, fs), (2 * Math.PI * spec.nearHz) / fs);
  return (x) => p.run(x);
}
/** The cell inside nearest a place (in cells). */
export const nearestInside = (spec, grid, x, y) => withGrid(spec, grid.G, grid.R, grid.shape, (g) => rt._rs_grid_nearest(g, x, y));
