/**
 * An assembly on the CPU: its C run function (emitC) in the WebAssembly module, on a block in the module's heap
 * laid out by cLayout. Generic: everything is by name.
 *   load(model)        allocate and fill (model: counts, arrays, params, init: see src/parts/assembly.js)
 *   set(name, v)       a count, param or state;  get(name)
 *   array(name)        a view of an array (per-mode ones M long)
 *   run(n, at)         n samples; at: { event: sample } for events this batch -> { output: Float32Array view }
 */
import { cLayout, OUT_MAX } from './assembly.js';

export class AssemblyCpu {
  constructor(instance, a) { this.x = instance.exports; this.a = a; this.L = cLayout(a); this.fn = this.x[`${a.id}_run`]; }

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
    const base = this.x.md_heap(off * 4);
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
  run(n, at = {}) {
    const H = this.u32(), L = this.L;
    for (const e of this.a.events) H[L.words[`at_${e.name}`]] = at[e.name] ?? 0xffffffff;
    this.fn(this.base, n);
    for (const e of this.a.events) H[L.words[`at_${e.name}`]] = 0xffffffff;
    return Object.fromEntries(this.a.outputs.map((o) => [o, this.array(`out_${o}`).subarray(0, n)]));
  }
}
