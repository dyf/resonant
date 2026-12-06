import { ADDR } from '../engine/c.js';
import { layout, packParams } from '../engine/params.js';

/**
 * Drives one instrument's generated WebAssembly functions.
 * Used in the AudioWorklet, in the benchmark, and in tests (node).
 */
export class CpuCore {
  constructor(instance, spec) {
    this.spec = spec; this.p = spec.id + '_'; this.x = instance.exports; this.mem = this.x.memory;
    this.lay = layout(spec);
    const a = (slot) => this.x[this.p + 'addr'](slot);
    this.at = {
      params: a(ADDR.params), state: a(ADDR.state), energy: a(ADDR.energy), tape: a(ADDR.tape),
      mask: a(ADDR.mask), rowLo: a(ADDR.rowLo), rowHi: a(ADDR.rowHi),
      fields: spec.fields.map((f, i) => a(ADDR.field + i)),
    };
  }
  /** Load a grid from buildGrid(): mask, row spans, fields; then zero the state. */
  setup(grid) {
    if (grid.G > this.x[this.p + 'gmax']()) throw new Error(`${this.spec.name}: grid ${grid.G} exceeds the CPU maximum`);
    this.grid = grid;
    this.x[this.p + 'setG'](grid.G);
    const b = this.mem.buffer, G = grid.G;
    const M = new Float32Array(b, this.at.mask, grid.NN), LO = new Uint32Array(b, this.at.rowLo, G), HI = new Uint32Array(b, this.at.rowHi, G);
    M.fill(0); LO.fill(0); HI.fill(0);
    for (let j = 0; j < G; j++) {
      let lo = G, hi = 0;
      for (let i = 0; i < G; i++) if (grid.inside[j * G + i]) { M[j * G + i] = 1; lo = Math.min(lo, i); hi = i + 1; }
      if (hi > lo) { LO[j] = lo; HI[j] = hi; }
    }
    this.spec.fields.forEach((f, i) => new Float32Array(b, this.at.fields[i], grid.NN).set(grid.fields[f]));
    this.reset();
  }
  reset() { this.x[this.p + 'reset'](); }

  /** Load in-plane stress modes for the plate coupling (from airyModes(); null switches the coupling off). */
  setAiry(airy) {
    if (!this.spec.coupling) return;
    if (this.spec.coupling.kind === 'stretch') { this.x[this.p + 'vkInit'](); return; }
    const b = this.mem.buffer, NN = this.grid.NN, max = this.spec.coupling.airyModes + 2;
    const P = new Float32Array(b, this.x[this.p + 'addr'](30), max * NN), vk = new Float32Array(b, this.x[this.p + 'addr'](31), 2);
    P.fill(0);
    if (!airy) { vk[1] = 0; return; }
    if (airy.na > max) throw new Error('too many stress modes');
    const ix = this.grid.ix;
    for (let n = 0; n < airy.na; n++) for (let c = 0; c < ix.length; c++) P[n * NN + ix[c]] = airy.psi[n * airy.NI + c];
    vk[1] = airy.na;
    this.x[this.p + 'vkInit']();
  }
  /** Simulate k audio samples. Returns a view of the k mic samples (valid until the next call). */
  run(k, P, ex, K, fs) {
    const b = this.mem.buffer, n = this.lay.size / 4;
    packParams(this.spec, this.lay, ex, P, K, k, fs, new Float32Array(b, this.at.params, n), new Uint32Array(b, this.at.params, n));
    const got = this.x[this.p + 'run']();
    return new Float32Array(this.mem.buffer, this.at.tape, got);
  }
  /** Views of the displacement now and one step earlier (valid until the next run). */
  views() {
    const b = this.mem.buffer, NN = this.grid.NN, cu = this.x[this.p + 'cur']();
    return { cur: new Float32Array(b, this.at.state + cu * NN * 4, NN), prev: new Float32Array(b, this.at.state + (1 - cu) * NN * 4, NN) };
  }
  /** Copies of the displacement now and one step earlier. */
  getState() {
    const b = this.mem.buffer, NN = this.grid.NN, cu = this.x[this.p + 'cur']();
    return { cur: new Float32Array(b, this.at.state + cu * NN * 4, NN).slice(), prev: new Float32Array(b, this.at.state + (1 - cu) * NN * 4, NN).slice() };
  }
  /** Load a state (from the modal engine): displacement, previous step, carried values by name, glow. */
  setState({ cur, prev, carries = {}, e }) {
    const b = this.mem.buffer, NN = this.grid.NN, cu = this.x[this.p + 'cur']();
    new Float32Array(b, this.at.state + cu * NN * 4, NN).set(cur);
    new Float32Array(b, this.at.state + (1 - cu) * NN * 4, NN).set(prev);
    this.spec.carries.forEach((c, i) => { if (carries[c]) new Float32Array(b, this.x[this.p + 'addr'](ADDR.carry + i), NN).set(carries[c]); });
    if (e) new Float32Array(b, this.at.energy, NN).set(e);
    if (this.spec.coupling) this.x[this.p + 'vkInit']();
  }
  /** Views of the current displacement and energy (valid until the next call). */
  state() {
    const b = this.mem.buffer, NN = this.grid.NN, cu = this.x[this.p + 'cur']();
    return { u: new Float32Array(b, this.at.state + cu * NN * 4, NN), e: new Float32Array(b, this.at.energy, NN) };
  }
}
