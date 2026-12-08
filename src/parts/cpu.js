/**
 * An assembly on the CPU: its C run function (emitC) in the WebAssembly module, on a block in the module's heap
 * laid out by cLayout. Generic: everything is by name.
 *   load(model)        allocate and fill (model: counts, arrays, params, init: see src/parts/assembly.js)
 *   set(name, v)       a count, param or state;  get(name)
 *   array(name)        a view of an array (per-mode ones M long)
 *   run(n, events)     n samples; events this batch: [{ name, at, args }] -> { output: Float32Array view }
 */
import { cLayout, eventSlots, EV_MAX, OUT_MAX } from './assembly.js';
import { heapAlloc } from '../engine/heap.js';

export class AssemblyCpu {
  /** owner: whose heap region this is (an engine that reloads keeps one region; default: this runner) */
  constructor(instance, a, owner = null) { this.owner = owner ?? this; this.instance = instance; this.x = instance.exports; this.a = a; this.L = cLayout(a); this.fn = this.x[`${a.id}_run`]; }

  sizes(c) {
    const s = {};
    for (const n of [...Object.keys(this.a.perMode), 'F_']) s[n] = c.M;
    for (const x of this.a.arrays) s[x.name] = x.size(c);
    for (const o of this.a.outputs) s[`out_${o}`] = OUT_MAX;
    return s;
  }

  load(model) {
    const { a, L } = this, c = model.counts, sz = this.sizes(c);
    let off = L.header;
    const at = {};
    for (const n of L.arrays) { at[n] = off; off += (sz[n] + 3) & ~3; }
    const base = heapAlloc(this.instance, this.owner, off * 4);
    if (!base) throw new Error(`not enough memory for ${a.id}`);
    this.base = base; this.at = at; this.sz = sz; this.model = model;
    new Uint32Array(this.x.memory.buffer, base, off).fill(0);   // the heap may hold anything
    const H = this.u32();
    for (const n of L.arrays) H[L.words[`o_${n}`]] = at[n];
    for (const n of a.counts) H[L.words[n]] = c[n] ?? 0;
    for (const [k, v] of Object.entries(model.params ?? {})) if (k in L.words) this.set(k, v);
    for (const [k, v] of Object.entries(model.init ?? {})) this.set(k, v);
    for (const [k, v] of Object.entries(model.arrays)) if (k in at) this.array(k).set(v.subarray ? v.subarray(0, sz[k]) : v.slice(0, sz[k]));
    return this;
  }

  u32() { return new Uint32Array(this.x.memory.buffer, this.base, this.L.header); }
  f32() { return new Float32Array(this.x.memory.buffer, this.base, this.L.header); }
  set(name, v) {
    const w = this.L.words[name];
    if (w === undefined) throw new Error(`${this.a.id}: no ${name}`);
    if (this.a.counts.includes(name)) this.u32()[w] = v; else this.f32()[w] = v;
  }
  get(name) { const w = this.L.words[name]; return this.a.counts.includes(name) ? this.u32()[w] : this.f32()[w]; }
  array(name) {
    const kind = this.a.arrayKind[name];
    const T = kind === 'index' ? Uint32Array : Float32Array;
    return new T(this.x.memory.buffer, this.base + this.at[name] * 4, this.sz[name]);
  }

  /** n samples (at most OUT_MAX); events at sample offsets this batch. Views valid until the next run. */
  run(n, events = []) {
    const H = this.u32(), F = this.f32(), L = this.L, ev = L.words.ev, eva = L.words.eva;
    eventSlots(this.a, events, (k, at, kind) => { H[ev + 2 * k] = at; H[ev + 2 * k + 1] = kind; }, (k, j, v) => { F[eva + 4 * k + j] = v; });
    this.fn(this.base, n);
    for (let k = 0; k < EV_MAX; k++) H[ev + 2 * k] = 0xffffffff;
    return Object.fromEntries(this.a.outputs.map((o) => [o, this.array(`out_${o}`).subarray(0, n)]));
  }
}
