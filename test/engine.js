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
    /** The state struct's bytes, and the parameter block the last run wrote (bytes bytes of it). */
    raw() { return new Uint8Array(rt.HEAPU8.buffer, rt._rs_core_raw(c), rt._rs_core_raw_size(c)).slice(); },
    paramBlock(bytes) { return new Uint8Array(rt.HEAPU8.buffer, rt._rs_core_params(c), bytes).slice(); },
    close() { rt._rs_core_free(c); if (g) rt._rs_grid_free(g); if (out) rt._free(out); },
  };
  return core;
}

// ---- the DSP blocks, kept from call to call (as src/dsp/dsp.js had them)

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
  constructor(kind, g, lows = 0, cancel = 0) { this.h = rt._rs_dsp_pickup_new(kind, g, lows, cancel); }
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
// ---- the modes: probed, solved, and the modal engine and its policy on them (as src/modal/{engine,policy}.js)

const KINDS = { none: 0, stretch: 1, vk: 2 };
/** spec's operators probed on grid, its modes solved and its stress modes made, all by the engine. */
export function cppModes(spec, grid) {
  const s = specIndex(spec.id), g = withStr(grid.shape ?? 'default', (sh) => rt._rs_grid_new(s, grid.G, grid.R, sh));
  const nix = rt._rs_grid_nix(g), ix = new Uint32Array(rt.HEAPU8.buffer, rt._rs_grid_data(g, 1), nix);
  if (nix !== grid.ix.length || ix.some((k, i) => k !== grid.ix[i])) throw new Error(`${spec.id}: the C++ grid is not this one`);
  const probe = rt._rs_core_new(s), hops = rt._rs_probe(probe, g);
  rt._rs_core_free(probe);
  const hB = withStr('B', (n) => rt._rs_ops_get(hops, n)), hL = withStr('L', (n) => rt._rs_ops_get(hops, n));
  const hm = rt._rs_solve(hB, hL, g, rt._rs_lambda_bound(s)), kind = KINDS[spec.coupling?.kind ?? 'none'];
  const ha = kind ? rt._rs_airy(hL, g, spec.coupling.airyModes, kind) : 0;
  const NN = grid.NN, params = (P) => put(spec.params.map((n) => P[n] ?? 0));
  /** fn(pointers) with P, ex, and u, up put in the engine's memory, then freed. */
  const withAll = (P, ex, u, up, fn) => {
    const pp = params(P), cx = ex ? cppExcitation(ex, spec) : 0, pu = u ? put(u, Float32Array) : 0, pv = up ? put(up, Float32Array) : 0;
    try { return fn(pp, cx, pu, pv); } finally { rt._free(pp); if (cx) rt._rs_ex_free(cx); if (pu) rt._free(pu); if (pv) rt._free(pv); }
  };
  return {
    count: rt._rs_modes_size(hm, 0),
    /** A modal engine on these modes: setParams, setMic, reset, run(n, ex) (ex not moved on), fromGrid, toGrid, close. */
    engine() {
      const e = rt._rs_modal_new(s);
      rt._rs_modal_set_modes(e, hm, g, hops, ha);
      return {
        setParams(P, K, fs) { const pp = params(P); rt._rs_modal_set_params(e, pp, K, fs); rt._free(pp); },
        setMic(mk) { rt._rs_modal_set_mic(e, mk); },
        reset() { rt._rs_modal_reset(e); },
        run(n, ex) {
          const out = rt._malloc(4 * n);
          try { return withAll({}, ex, null, null, (_, cx) => f32(out, rt._rs_modal_run(e, n, cx, out)).slice()); } finally { rt._free(out); }
        },
        fromGrid(cur, prev) { withAll({}, null, cur, prev, (_, __, pu, pv) => rt._rs_modal_from_grid(e, pu, pv)); },
        toGrid() {
          const st = rt._rs_modal_to_grid(e), get = (w, c = '') => withStr(c, (cs) => rt._rs_gridstate_data(st, w, cs));
          const copy = (p) => (p ? f32(p, NN).slice() : null);
          const carries = Object.fromEntries((spec.carries ?? []).map((c) => [c, copy(get(3, c))]).filter(([, v]) => v));
          const r = { cur: copy(get(0)), prev: copy(get(1)), e: copy(get(2)), carries };
          rt._rs_gridstate_free(st);
          return r;
        },
        close() { rt._rs_modal_free(e); },
      };
    },
    needsGrid: (P, ex, k) => !!withAll(P, ex, null, null, (pp, cx) => rt._rs_needs_grid(s, pp, cx, k)),
    canUseModes: (P, ex, cur, prev, since, k) => !!withAll(P, ex, cur, prev, (pp, cx, pu, pv) => rt._rs_can_use_modes(s, pp, g, cx, pu, pv, since, k, ha, hB)),
    crashLevel: (P, cur, prev) => withAll(P, null, cur, prev, (pp, _, pu, pv) => rt._rs_crash_level(s, pp, g, pu, pv, ha, hB)),
    close() { rt._rs_modes_free(hm); if (ha) rt._rs_airy_free(ha); rt._rs_ops_free(hops); rt._rs_grid_free(g); },
  };
}
// ---- the strings' and the kick's engines (as src/strings/engine.js and src/kick/engine.js had them)

/** The engine's string model for a JavaScript one (its P, rate, frets and table options), built by the engine. */
function cppStringModel(m) {
  const h = rt._rs_strp_new(m.P.name === 'guitar' ? 1 : 0);
  try {
    for (const [k, v] of Object.entries({ ...m.P, ...m.P.pickups })) {
      if (typeof v !== 'number') continue;
      if (withStr(k, (s) => rt._rs_strp_set(h, s, v)) !== 1) throw new Error(`the engine's strings have no ${k}`);
    }
    m.P.strings.forEach((t, i) => rt._rs_strp_string(h, i, t.f, t.T, t.B, t.core, t.pole));
    m.P.necks.forEach((n, i) => rt._rs_strp_neck(h, i, n.f, n.Q, n.kg));
    const o = m.opts ?? {}, po = put([o.age ?? 1, o.pickup ?? 0.5, o.action ?? 1.6e-3]), pf = put(m.frets, Int32Array);
    try { return rt._rs_str_model(h, m.fs, pf, m.frets.length, po); } finally { rt._free(po); rt._free(pf); }
  } finally { rt._rs_strp_free(h); }
}
export class StringEngine {
  constructor() { this.e = rt._rs_stre_new(); this.js = null; this.out = 0; this.outN = 0; }
  get ready() { return !!this.js; }
  setModel(m) {
    const h = cppStringModel(m);
    if (rt._rs_str_M(h) !== m.M) throw new Error(`the engine's string model has ${rt._rs_str_M(h)} modes, the JavaScript's ${m.M}`);
    rt._rs_stre_set_model(this.e, h); rt._rs_str_free(h);
    this.js = m;
  }
  /** The model, its frets as they are now. */
  get model() { return { ...this.js, frets: this.js.frets.map((_, s) => rt._rs_stre_fret_of(this.e, s)) }; }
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
export { StringEngine as BassEngine };

/** The engine's kick parameters for a kick model's P (KICK_DEFAULTS and the changes, as kickSystem has it). */
function cppKickParams(P) {
  const h = rt._rs_kickp_new();
  for (const [k, v] of Object.entries(P)) {
    const ok = Array.isArray(v) || v === null
      ? (() => { const list = v ?? [], q = put(list); try { return withStr(k, (s) => rt._rs_kickp_list(h, s, q, list.length)); } finally { rt._free(q); } })()
      : withStr(k, (s) => rt._rs_kickp_set(h, s, v));
    if (ok !== 1) { rt._rs_kickp_free(h); throw new Error(`the engine's kick has no ${k}`); }
  }
  return h;
}
export class KickEngine {
  constructor() { this.e = rt._rs_kicke_new(); this.model = null; this.buf = 0; this.bufN = 0; }
  get ready() { return !!this.model; }
  get count() { return rt._rs_kicke_count(this.e); }
  setModel(m) {
    const hp = cppKickParams(m.P), hm = rt._rs_kick_model(hp, m.fs);
    rt._rs_kickp_free(hp);
    if (rt._rs_kick_size(hm, 0) !== m.M) throw new Error(`the engine's kick model has ${rt._rs_kick_size(hm, 0)} modes, the JavaScript's ${m.M}`);
    rt._rs_kicke_set_model(this.e, hm); rt._rs_kick_free(hm);
    this.model = m;
  }
  setBeater(b) { rt._rs_kicke_set_beater(this.e, b.K, b.p, b.lam); }
  setKin(w) { const p = put(w, Float32Array); rt._rs_kicke_set_kin(this.e, p, w.length); rt._free(p); }
  setTop(w) { const p = put(w, Float32Array); rt._rs_kicke_set_top(this.e, p, w.length); rt._free(p); }
  setOutside(o) { rt._rs_kicke_set_outside(this.e, o.front, o.top); }
  stroke(v, hold = 0) { rt._rs_kicke_stroke(this.e, v, hold); }
  release() { rt._rs_kicke_release(this.e); }
  get holding() { return !!rt._rs_kicke_holding(this.e); }
  reset() { rt._rs_kicke_reset(this.e); }
  /** n samples inside the drum and in front of it. */
  run(n) {
    if (this.bufN < n) { if (this.buf) rt._free(this.buf); this.buf = rt._malloc(8 * n); this.bufN = n; }
    rt._rs_kicke_run(this.e, n, this.buf, this.buf + 4 * n);
    return { inside: f32(this.buf, n).slice(), front: f32(this.buf + 4 * n, n).slice() };
  }
  get beaterState() { return { Fc: rt._rs_kicke_beater(this.e, 0), zb: rt._rs_kicke_beater(this.e, 1) }; }
  /**
   * The drum2 assembly under it, driven directly: array(name) (a live view), get, set, and run(n, events) with
   * events as the assembly takes them ({ name, at, args }), giving { inside, front }.
   */
  get c() {
    const e = this.e;
    return {
      array(name) { const pn = rt._malloc(4); try { const p = withStr(name, (s) => rt._rs_kicke_array(e, s, pn)); return f32(p, u32(pn, 1)[0]); } finally { rt._free(pn); } },
      set(name, v) { withStr(name, (s) => rt._rs_kicke_aset(e, s, v)); },
      get(name) { return withStr(name, (s) => rt._rs_kicke_aget(e, s)); },
      run(n, events = []) {
        const text = [...events].sort((a, b) => a.at - b.at)
          .map((ev) => [ev.name, ev.at, ...Object.entries(ev.args ?? {}).flat()].join(' ')).join('\n');
        const out = rt._malloc(8 * n);
        try {
          withStr(text, (s) => rt._rs_kicke_asm_run(e, n, s, out));
          return { inside: f32(out, n).slice(), front: f32(out + 4 * n, n).slice() };
        } finally { rt._free(out); }
      },
    };
  }
  close() { rt._rs_kicke_free(this.e); if (this.buf) rt._free(this.buf); }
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