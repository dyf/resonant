/**
 * The engine's test build (dist/runtime/runtime_test.mjs, npm run runtime) for tests in Node: the module, memory
 * helpers, cppCore (a grid core on the C++ as the tests drive it), and the drums' and strings' models and engines (drum,
 * strings).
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
 * A grid core on the C++ (runtime/src/core.cpp): setup(grid, shape), reset(),
 * run(k, P, ex, K, fs) (P by name, ex a JavaScript excitation, moved on as the run moves it),
 * state() (views of u and e, valid until the next call), getState(), setState(), retimeSticks(), close().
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
    /** The step got `ratio` times shorter: the sticks' speeds with it (setState moves the plate's). */
    retimeSticks(ratio) { rt._rs_core_retime_sticks(c, ratio); },
    /** The state struct's bytes, and the parameter block the last run wrote (bytes bytes of it). */
    raw() { return new Uint8Array(rt.HEAPU8.buffer, rt._rs_core_raw(c), rt._rs_core_raw_size(c)).slice(); },
    paramBlock(bytes) { return new Uint8Array(rt.HEAPU8.buffer, rt._rs_core_params(c), bytes).slice(); },
    close() { rt._rs_core_free(c); if (g) rt._rs_grid_free(g); if (out) rt._free(out); },
  };
  return core;
}

// ---- the DSP blocks, kept from call to call

/** x (a Float32Array, perhaps a view) through fn(pointer, n) in the engine's memory, in place; returns x. */
function inPlace(x, fn) {
  const p = put(x, Float32Array);
  try { fn(p, x.length); x.set(f32(p, x.length)); } finally { rt._free(p); }
  return x;
}
const NaNs = (p, ks) => ks.map((k) => p[k] ?? NaN);
export class StringAmp {
  constructor(fs, kind = 'bass') { this.h = rt._rs_dsp_amp_new(fs, kind === 'guitar' ? 1 : 0); this.p = {}; this.out = 1; }
  /** Knobs: tone, drive, mid, inGain (those not given left as they were); out: a gain after the amp. */
  set(p, out = this.out) { this.p = { ...this.p, ...p }; this.out = out; rt._rs_dsp_amp_set(this.h, ...NaNs(this.p, ['tone', 'drive', 'mid', 'inGain']), out); }
  run(x) { return inPlace(x, (p, n) => rt._rs_dsp_amp_run(this.h, p, n)); }
  close() { rt._rs_dsp_amp_free(this.h); }
}
export class Resampler {
  constructor(inRate, outRate) { this.h = rt._rs_dsp_rs_new(inRate, outRate); }
  /** The samples x brings out. */
  push(x) {
    const p = put(x, Float32Array);
    try { const n = rt._rs_dsp_rs_push(this.h, p, x.length); return f32(rt._rs_dsp_rs_out(this.h), n).slice(); } finally { rt._free(p); }
  }
  close() { rt._rs_dsp_rs_free(this.h); }
}
export class Limiter {
  constructor(sr, raw = null) {
    if (raw) { this.h = raw; return; }
    const L = rt._malloc(4);
    this.h = rt._rs_dsp_lim_new(sr, L); this.L = i32(L, 1)[0]; this.own = true;
    rt._free(L);
  }
  get g() { return rt._rs_dsp_lim_gain(this.h); }
  /** The least gain since it was last set (to anything: that clears it). */
  get minGain() { return rt._rs_dsp_lim_min(this.h, 0); }
  set minGain(_v) { rt._rs_dsp_lim_min(this.h, 1); }
  run(l, r) {
    const n = l.length, p = rt._malloc(8 * n);
    try {
      f32(p, n).set(l); f32(p + 4 * n, n).set(r);
      rt._rs_dsp_lim_run(this.h, p, p + 4 * n, n);
      l.set(f32(p, n)); r.set(f32(p + 4 * n, n));
    } finally { rt._free(p); }
  }
  close() { if (this.own) rt._rs_dsp_free(this.h); }
}
export class Pickup {
  constructor(kind, g, lows = 0) { this.h = rt._rs_dsp_pickup_new(kind, g, lows); }
  run(x) { return inPlace(x, (p, n) => rt._rs_dsp_pickup_run(this.h, p, n)); }
  close() { rt._rs_dsp_pickup_free(this.h); }
}
export class Bus {
  constructor(sr, most = 4096) {
    this.h = rt._rs_dsp_bus_new(sr); this.most = most; this.buf = rt._malloc(12 * most);
    this.limiter = new Limiter(sr, rt._rs_dsp_bus_lim(this.h));
  }
  set(gain, send) { rt._rs_dsp_bus_set(this.h, gain, send); }
  /** Views of the left, right and room-send buffers, n long (valid until the engine's memory grows). */
  views(n) { return [0, 1, 2].map((k) => f32(this.buf + 4 * k * this.most, n)); }
  run(n) { rt._rs_dsp_bus_run(this.h, this.buf, this.buf + 4 * this.most, this.buf + 8 * this.most, n); }
  close() { rt._rs_dsp_free(this.h); rt._free(this.buf); }
}
// ---- what the instruments' controls set

const setAll = (h, set, values, what) => {
  for (const [k, v] of Object.entries(values)) if (withStr(k, (s) => set(h, s, v)) !== 1) throw new Error(`the engine's ${what} have no ${k}`);
};
/** fn(settings) with these values (over the defaults of an instrument, or of none). */
export function withSettings(ui, fn, inst = '') {
  const h = withStr(inst, (i) => rt._rs_settings_new(i));
  try {
    for (const [k, v] of Object.entries(ui)) {
      if (typeof v === 'number') withStr(k, (kp) => rt._rs_settings_num(h, kp, v));
      else withStr(k, (kp) => withStr(v, (vp) => rt._rs_settings_word(h, kp, vp)));
    }
    return fn(h);
  } finally { rt._rs_settings_free(h); }
}
/** The n doubles fn(pointer) writes. */
function doubles(n, fn) {
  const o = rt._malloc(8 * n);
  try { fn(o); return Array.from(f64(o, n)); } finally { rt._free(o); }
}
/** What fn(pointer to a count) returns the address of: that many floats, copied. */
function counted(fn) {
  const pn = rt._malloc(4);
  try { const p = fn(pn); return f32(p, u32(pn, 1)[0]).slice(); } finally { rt._free(pn); }
}

// ---- the strings' and the drums' models and engines

/** The eigenvalues (ascending) and vectors (rows) of a symmetric matrix A, row-major n x n. */
export function eigh(A, n) {
  const p = put(A), o = rt._rs_eigh(p, n);
  try { return { values: f64(o, n).slice(), vectors: f64(o + 8 * n, n * n).slice() }; } finally { rt._free(p); rt._free(o); }
}
/** J_0..J_M at x. */
export const besselJAll = (x, M) => doubles(M + 1, (o) => rt._rs_bessel_all(x, M, o));

/** A string instrument in the engine: its strings, and what its controls (ui) and its hands do. */
export const strings = (id) => {
  const guitar = id === 'guitar' ? 1 : 0, named = (fn) => withStr(id, fn);
  const pluck = (ui, s, fret, vel, pull) => {
    const [x, width, angle, force, time, slip] = withSettings(ui, (h) => doubles(6, (o) => named((n) => rt._rs_string_pluck_how(n, h, s, fret, vel, pull, o))));
    return { x, width, angle, force, time, slip };
  };
  return {
    id,
    /** Its neck, pickups, open strings and their names (src/strings/necks.js has them too). */
    info: () => JSON.parse(named((n) => rt.UTF8ToString(rt._rs_strings_json(n)))),
    /** Its physical parameters, freshly made, with these changed (scalars and the pickups' by name; strings and necks by index): rt._rs_strp_free them. */
    params(values = {}, strs = {}, necks = {}) {
      const h = rt._rs_strp_new(guitar);
      setAll(h, rt._rs_strp_set, values, 'strings');
      for (const [i, t] of Object.entries(strs)) rt._rs_strp_string(h, Number(i), t.f, t.T, t.B, t.core, t.pole);
      for (const [i, n] of Object.entries(necks)) rt._rs_strp_neck(h, Number(i), n.f, n.Q, n.kg);
      return h;
    },
    /** Its model at rate fs, stopped at frets (none: open), with the tables' options and parameters (default: its own). */
    model({ fs = 48000, frets = [], opts = {}, params } = {}) {
      const p = params ?? this.params(), pf = put(frets, Int32Array), po = put([opts.age ?? 1, opts.pickup ?? 0.5, opts.action ?? 1.6e-3]);
      try { return new StringModel(rt._rs_str_model(p, fs, pf, frets.length, po), this.info().strings.length); } finally { rt._free(pf); rt._free(po); if (!params) rt._rs_strp_free(p); }
    },
    tables(ui) { const [age, pickup, action] = withSettings(ui, (h) => doubles(3, (o) => named((n) => rt._rs_string_tables_for(n, h, o)))); return { age, pickup, action }; },
    /** The amp's knobs, and the gain after it. */
    amp(ui) { const [tone, drive, mid, inGain, outGain] = withSettings(ui, (h) => doubles(5, (o) => named((n) => rt._rs_string_amp_for(n, h, o)))); return { tone, drive, mid, inGain, outGain }; },
    pluckHow: (ui, s, fret, vel) => pluck(ui, s, fret, vel, 0),
    pullHow: (ui, s, fret) => pluck(ui, s, fret, 0, 1),
    holdDamp: (ui) => withSettings(ui, (h) => named((n) => rt._rs_string_hold_damp(n, h))),
    /** Where a note goes: { s, fret, cost } or null. busy: which strings hold another note. */
    place(pitch, hand = 3, last = -1, busy = [], legato = -1) {
      const mask = busy.reduce((m, b, s) => m | (b ? 1 << s : 0), 0);
      const [s, fret, cost] = doubles(3, (o) => named((n) => rt._rs_string_place(n, pitch, hand, last, mask, legato, o)));
      return s < 0 ? null : { s, fret, cost };
    },
  };
};
const TABLES = ['K1', 'K2', 'UD', 'UDH', 'LAM', 'PA', 'PB', 'BR'];
/** A string instrument's model in the engine: h, its handle (close() frees it); M modes, string s's 2 Ns[s] of them from starts[s]. */
class StringModel {
  constructor(h, count) {
    const each = (f) => Array.from({ length: count }, (_, s) => f(h, s));
    this.h = h; this.M = rt._rs_str_M(h); this.Ns = each(rt._rs_str_N); this.starts = each(rt._rs_str_start); this.betas = each(rt._rs_str_beta);
  }
  table(name) { return f32(rt._rs_str_table(this.h, TABLES.indexOf(name)), this.M).slice(); }
  /** All of its numbers. */
  all() { return { M: this.M, Ns: this.Ns, starts: this.starts, betas: this.betas, ...Object.fromEntries(TABLES.map((k) => [k, this.table(k)])) }; }
  close() { rt._rs_str_free(this.h); }
}
export class StringEngine {
  constructor() { this.e = rt._rs_stre_new(); this.m = null; this.out = 0; this.outN = 0; }
  setModel(m) { rt._rs_stre_set_model(this.e, m.h); this.m = m; }
  /** Each string's modes (as its model has them), and its fret as it is now. */
  get model() { const { Ns, starts } = this.m; return { Ns, starts, frets: Ns.map((_, s) => rt._rs_stre_fret_of(this.e, s)) }; }
  /** The assembly's arrays (live views) and scalars by name. */
  get c() {
    const e = this.e;
    return {
      array(name) { const pn = rt._malloc(4); try { const p = withStr(name, (s) => rt._rs_stre_array(e, s, pn)); return f32(p, u32(pn, 1)[0]); } finally { rt._free(pn); } },
      set(name, v) { withStr(name, (s) => rt._rs_stre_set(e, s, v)); },
      get(name) { return withStr(name, (s) => rt._rs_stre_get(e, s)); },
    };
  }
  /** Changes waiting (only their count). */
  get events() { return { length: rt._rs_stre_pending(this.e) }; }
  fret(s, fret, at = 0) { rt._rs_stre_fret(this.e, s, fret, at); }
  pluck(s, { x = 0.12, width = 0.012, angle = 1.2, force = 5, time = 0.012, slip = 0 } = {}, at = 0) { rt._rs_stre_pluck(this.e, s, x, width, angle, force, time, slip, at); }
  damp(s, rate, at = 0) { rt._rs_stre_damp(this.e, s, rate, at); }
  bend(s, semis, vib = 0, at = 0) { rt._rs_stre_bend(this.e, s, semis, vib, at); }
  slide(s, to, dur = 0.12, at = 0) { rt._rs_stre_slide(this.e, s, to, dur, at); }
  run(n) {
    if (this.outN < n) { if (this.out) rt._free(this.out); this.out = rt._malloc(4 * n); this.outN = n; }
    rt._rs_stre_run(this.e, n, this.out);
    return { pickup: f32(this.out, n).slice() };
  }
  close() { rt._rs_stre_free(this.e); if (this.out) rt._free(this.out); }
}

const HEAD = ['head', 'm', 'j', 'w', 'norm', 'Jm1', 'kin', 'reach', 'lam', 'vol', 'sg'], AIR = ['m', 's', 'p', 'w', 'Js', 'sk', 'sg'];
const DRUM_ARRAYS = {
  modes: ['W', 'A1', 'A2', 'K1', 'K2', 'UD', 'UDH', 'LAM', 'KIN', 'VOL'], mics: ['TOP0', 'TOS0', 'TOP', 'TOS', 'OUT'], air: ['CW', 'B1', 'B2', 'CUDH', 'val'],
  wires: ['WV', 'FQ', 'GG', 'GS', 'wc', 'wp'],
};
const DRUM_SCALARS = ['h', 'betaB', 'betaR', 'stretch', 'Mm', 'Rm', 'Mf', 'Rf', 'Cf', 'beaterMass', 'delay', 'gain', 'floorDelay'], WIRE_SCALARS = ['im', 'kc', 'dck', 'wloss', 'wbend'];
/** A two-head drum's model in the engine: h, its handle (close() frees it), M modes of its heads and port, NC of its air. */
class DrumModel {
  constructor(h) {
    this.h = h;
    [this.M, this.Mb, this.Mr, this.NC, this.nnz, this.port, this.heads] = [0, 1, 2, 3, 4, 5, 6].map((i) => rt._rs_drum_size(h, i));
  }
  array(name) { return counted((pn) => withStr(name, (s) => rt._rs_drum_array(this.h, s, pn))); }
  arrays(names) { return Object.fromEntries(names.map((n) => [n, this.array(n)])); }
  scalar(name) { return withStr(name, (s) => rt._rs_drum_scalar(this.h, s)); }
  get wired() { return rt._rs_drum_size(this.h, 8) > 0; }
  /** The heads' modes, the air's, and each mode's name. */
  get kept() { return Array.from({ length: this.heads }, (_, i) => Object.fromEntries(HEAD.map((f, k) => [f, rt._rs_drum_kept(this.h, i, k)]))); }
  get cav() { return Array.from({ length: this.NC }, (_, i) => Object.fromEntries(AIR.map((f, k) => [f, rt._rs_drum_cav(this.h, i, k)]))); }
  get ids() { return Array.from({ length: rt._rs_drum_size(this.h, 7) }, (_, i) => rt.UTF8ToString(rt._rs_drum_id(this.h, i))); }
  /** How many of the batter's modes are the uneven lugs' (the first). */
  get low() { return this.ids.filter((id) => id.startsWith('lug:')).length; }
  /** The air's coupling, by air mode: rowPtr, col (mode), val. */
  get coupling() { return { rowPtr: i32(rt._rs_drum_index(this.h, 0), this.NC + 1).slice(), col: i32(rt._rs_drum_index(this.h, 1), this.nnz).slice(), val: this.array('val') }; }
  /** The batter modes' weights for a stroke at fraction f of the radius and angle phi. */
  strikeWeights(f, phi = 0) { return f32(rt._rs_strike_weights(this.h, f, phi), this.M).slice(); }
  /** The close mic's weights (TOP then TOS) after a stroke at angle phi; null without one. */
  micWeights(phi) { const p = rt._rs_mic_weights(this.h, phi); return p ? f32(p, 2 * this.M).slice() : null; }
  /** The batter's low shapes on a grid (an engine's handle, ni cells inside): which modes, and their shapes. */
  display(g, ni, fmax) {
    const d = rt._rs_drum_display(this.h, g, fmax), n = rt._rs_drum_display_count(d);
    try { return { idx: i32(rt._rs_drum_display_data(d, 0), n).slice(), basis: f32(rt._rs_drum_display_data(d, 1), n * ni).slice() }; } finally { rt._rs_drum_display_free(d); }
  }
  /** All of its numbers, by what they are of. */
  all() {
    const { M, Mb, Mr, NC, nnz, port, ids, kept, cav } = this, scalars = (names) => Object.fromEntries(names.map((n) => [n, this.scalar(n)]));
    return {
      sizes: { M, Mb, Mr, NC, nnz, port }, ids, kept, cav, coupling: this.coupling, scalars: scalars(DRUM_SCALARS),
      modes: this.arrays(DRUM_ARRAYS.modes), mics: this.arrays(DRUM_ARRAYS.mics), air: this.arrays(DRUM_ARRAYS.air),
      wires: this.wired ? { sizes: [8, 9, 10, 11, 12, 13].map((i) => rt._rs_drum_size(this.h, i)), ...scalars(WIRE_SCALARS), ...this.arrays(DRUM_ARRAYS.wires) } : null,
    };
  }
  close() { rt._rs_drum_free(this.h); }
}
/** A drum model of parameters (an engine's handle, freed here) with these changed: numbers, lists, topMic null for none. */
function drumModel(p, changes, fs) {
  try {
    const list = (h, s, v) => { const q = put(v ?? []); try { return rt._rs_drump_list(h, s, q, v?.length ?? 0); } finally { rt._free(q); } };
    setAll(p, (h, s, v) => (typeof v === 'number' ? rt._rs_drump_set(h, s, v) : list(h, s, v)), changes, 'drums');
    return new DrumModel(rt._rs_drum_model(p, fs));
  } finally { rt._rs_drump_free(p); }
}
/** The simpler drum the NumPy prototype has (DrumParams' defaults), with these parameters changed. */
export const plainDrum = (changes = {}, fs = 48000) => drumModel(rt._rs_drump_new(), changes, fs);
/** A two-head drum in the engine (kick, tom, snare): what its controls (ui) and its beater or stick are. */
export const drum = (id) => {
  const named = (fn) => withStr(id, fn);
  return {
    id,
    params: (ui) => JSON.parse(withSettings(ui, (h) => named((n) => rt.UTF8ToString(rt._rs_drum_params_json(n, h))))),
    model: (ui, fs = 48000, changes = {}) => drumModel(withSettings(ui, (h) => named((n) => rt._rs_drump_for(n, h))), changes, fs),
    /** The contact law of its beater or stick, soft (0) to hard (1). */
    beater(hard) { const [K, p, lam] = doubles(3, (o) => named((n) => rt._rs_drum_beater(n, hard, o))); return { K, p, lam }; },
    speed: (vel) => named((n) => rt._rs_drum_speed(n, vel)),
    get hold() { return named((n) => rt._rs_drum_hold(n)); },
    outGain: (mic) => named((n) => withStr(mic, (m) => rt._rs_drum_out_gain(n, m))),
    get mic() { return named((n) => rt.UTF8ToString(rt._rs_drum_mic_default(n))); },
  };
};
export class DrumEngine {
  constructor() { this.e = rt._rs_drume_new(); this.buf = 0; this.bufN = 0; }
  get count() { return rt._rs_drume_count(this.e); }
  setModel(m) { rt._rs_drume_set_model(this.e, m.h); }
  setBeater(b) { rt._rs_drume_set_beater(this.e, b.K, b.p, b.lam); }
  setKin(w) { const p = put(w, Float32Array); rt._rs_drume_set_kin(this.e, p, w.length); rt._free(p); }
  setTop(w) { const p = put(w, Float32Array); rt._rs_drume_set_top(this.e, p, w.length); rt._free(p); }
  setOutside(o) { rt._rs_drume_set_outside(this.e, o.front, o.top); }
  stroke(v, hold = 0) { rt._rs_drume_stroke(this.e, v, hold); }
  release() { rt._rs_drume_release(this.e); }
  get holding() { return !!rt._rs_drume_holding(this.e); }
  reset() { rt._rs_drume_reset(this.e); }
  /** n samples inside the drum and in front of it. */
  run(n) {
    if (this.bufN < n) { if (this.buf) rt._free(this.buf); this.buf = rt._malloc(8 * n); this.bufN = n; }
    rt._rs_drume_run(this.e, n, this.buf, this.buf + 4 * n);
    return { inside: f32(this.buf, n).slice(), front: f32(this.buf + 4 * n, n).slice() };
  }
  get beaterState() { return { Fc: rt._rs_drume_beater(this.e, 0), zb: rt._rs_drume_beater(this.e, 1) }; }
  /**
   * The drum2 assembly under it, driven directly: array(name) (a live view), get, set, and run(n, events) with
   * events as the assembly takes them ({ name, at, args }), giving { inside, front }.
   */
  get c() {
    const e = this.e;
    return {
      array(name) { const pn = rt._malloc(4); try { const p = withStr(name, (s) => rt._rs_drume_array(e, s, pn)); return f32(p, u32(pn, 1)[0]); } finally { rt._free(pn); } },
      set(name, v) { withStr(name, (s) => rt._rs_drume_aset(e, s, v)); },
      get(name) { return withStr(name, (s) => rt._rs_drume_aget(e, s)); },
      run(n, events = []) {
        const text = [...events].sort((a, b) => a.at - b.at)
          .map((ev) => [ev.name, ev.at, ...Object.entries(ev.args ?? {}).flat()].join(' ')).join('\n');
        const out = rt._malloc(8 * n);
        try {
          withStr(text, (s) => rt._rs_drume_asm_run(e, n, s, out));
          return { inside: f32(out, n).slice(), front: f32(out + 4 * n, n).slice() };
        } finally { rt._free(out); }
      },
    };
  }
  close() { rt._rs_drume_free(this.e); if (this.buf) rt._free(this.buf); }
}
// ---- the offline renderer (runtime/src/offline.cpp, CPU voices)

/** A score rendered on the CPU: { left, right, stems (when asked), unders }; throws the renderer's error. */
export function render(score, { rate = 48000, seed = score.seed ?? 1, stems = false } = {}) {
  const o = withStr(JSON.stringify(score), (s) => rt._rs_offline_render(s, rate, seed, stems ? 1 : 0, 0));
  try {
    const err = rt.UTF8ToString(rt._rs_rendered_error(o));
    if (err) throw new Error(err);
    const n = rt._rs_rendered_length(o), copy = (p) => f32(p, n).slice(), out = { left: copy(rt._rs_rendered_left(o)), right: copy(rt._rs_rendered_right(o)), unders: rt._rs_rendered_unders(o) };
    if (stems) { out.stems = {}; for (let i = 0; i < rt._rs_rendered_stems(o); i++) out.stems[rt.UTF8ToString(rt._rs_rendered_stem_name(o, i))] = copy(rt._rs_rendered_stem(o, i)); }
    return out;
  } finally { rt._rs_rendered_free(o); }
}