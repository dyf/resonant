/**
 * Modal engine: plays an instrument's linear behaviour as a bank of modes
 * (src/modal/bank.js) using the md_* WebAssembly functions, and converts state
 * to and from the explicit engines' grid (for handovers). Runs in the audio
 * worklet (CPU backend) and in the page (GPU backend).
 *
 *   setModes(modes, grid, ops, airy)  modes from solveModes(); ops = probed operators (carries, energy);
 *                     airy = in-plane stress modes for the plate coupling (or null)
 *   setParams(P, K, fs)  setMic(mk)  reset()
 *   run(n, ex)        -> Float32Array of n mic samples (displacement, like the explicit tape; valid until the next run)
 *   fromGrid(cur, prev)   toGrid() -> {cur, prev, carries, e}   field() -> {u, e}
 */
import { makeBank } from './bank.js';
import { stepScale } from '../engine/params.js';
import { spmv } from './modes.js';
import { couplingEnergy, VK_EPS } from '../engine/coupling.js';
import { heapAlloc } from '../engine/heap.js';
import { sin, exp } from '../engine/math.js';

const MAX_BATCH = 4096;       // samples per run() call
const HITS = 4;

export class ModalEngine {
  constructor(instance, spec) {
    this.instance = instance; this.x = instance.exports; this.spec = spec;
    this.modes = null; this.bank = null; this.mk = -1; this.ver = 0;
  }
  get ready() { return !!(this.modes && this.bank); }
  get count() { return this.bank ? this.bank.M : 0; }

  setModes(modes, grid, ops, airy = null) {
    this.modes = modes; this.grid = grid; this.ops = ops; this.airy = airy; this.ver++;
    const { count, NI } = modes;
    this.at = new Int32Array(grid.NN).fill(-1);
    grid.ix.forEach((k, n) => { this.at[k] = n; });
    // heap layout, in floats
    const lay = {}; let off = 0;
    const put = (name, n) => { lay[name] = off; off += (n + 3) & ~3; };
    put('phi', count * NI); put('x', count); put('y', count); put('C', 6 * count); put('proj', HITS * count);
    put('kin', 2 * 8 * count); put('kout', 8 * count); put('F', HITS * MAX_BATCH * 8); put('tape', MAX_BATCH);
    put('u', NI); put('w', Math.max(NI, count));
    const base = heapAlloc(this.instance, this, off * 4);
    if (!base) throw new Error('not enough memory for the modes');
    this.base = base; this.lay = lay;
    this.f32('phi', count * NI).set(modes.phi);
    this.e = new Float32Array(NI);
    this.bank = null; this.mk = -1;
    this.reset();
  }

  /** Float32 view of a heap array (views are recreated because memory can grow). */
  f32(name, n) { return new Float32Array(this.x.memory.buffer, this.base + this.lay[name] * 4, n); }
  ptr(name) { return this.base + this.lay[name] * 4; }

  setParams(P, K, fs) {
    this.P = P;
    if (!this.modes) return;
    const old = this.bank?.M ?? 0;
    this.bank = makeBank(this.modes, this.spec.modal.coef(P), K, fs);
    if (this.bank.K > 8) throw new Error('modal engine supports at most 8 steps per sample');
    const { count } = this.modes, M = this.bank.M;
    if (M < old) { this.f32('x', count).fill(0, M); this.f32('y', count).fill(0, M); }
    this.weigh();
  }

  setMic(mk) { this.mk = mk; this.weigh(); }

  /** Mic weights per mode (the explicit engines' 5-point mic, / 3), folded into the output tables. */
  weigh() {
    if (!this.bank || this.mk < 0) return;
    const { NI } = this.modes, { M, K, C, kout } = this.bank, phi = this.f32('phi', this.modes.count * NI), G = this.grid.G;
    const taps = [[this.mk, 1], [this.mk - 1, 0.5], [this.mk + 1, 0.5], [this.mk - G, 0.5], [this.mk + G, 0.5]]
      .map(([k, w]) => [this.at[k], w / 3]).filter(([n]) => n >= 0);
    const m = new Float32Array(M);
    for (let i = 0; i < M; i++) { let s = 0; for (const [n, w] of taps) s += w * phi[i * NI + n]; m[i] = s; }
    const Cw = this.f32('C', 6 * M);
    Cw.set(C.subarray(0, 4 * M));
    for (let i = 0; i < M; i++) { Cw[4 * M + i] = C[4 * M + i] * m[i]; Cw[5 * M + i] = C[5 * M + i] * m[i]; }
    const kw = this.f32('kout', K * M);
    for (let s = 0; s < K; s++) for (let i = 0; i < M; i++) kw[s * M + i] = kout[s * M + i] * m[i];
    this.f32('kin', 2 * K * M).set(this.bank.kin);
  }

  reset() { if (this.modes) { this.f32('x', this.modes.count).fill(0); this.f32('y', this.modes.count).fill(0); this.e.fill(0); } }

  /**
   * Spatial weights of a hit on every mode (cached on the hit; all the modes, not just the bank's, so a change of
   * parameters during the hit cannot leave the cache short). Kicks push the plate down, like hitF.
   */
  hitWeights(h) {
    if (h._ver === this.ver && h._proj) return h._proj;
    const { NI, count } = this.modes, phi = this.f32('phi', count * NI), G = this.grid.G;
    const w = Math.max(0.7, h.w), r = Math.ceil(4 * w), cells = [];
    for (let j = Math.floor(h.y - r); j <= h.y + r; j++) for (let i = Math.floor(h.x - r); i <= h.x + r; i++) {
      if (i < 0 || j < 0 || i >= G || j >= G) continue;
      const n = this.at[j * G + i]; if (n < 0) continue;
      const dx = i + 0.5 - h.x, dy = j + 0.5 - h.y;
      cells.push([n, -exp(-(dx * dx + dy * dy) / (2 * w * w))]);
    }
    const p = new Float32Array(count);
    for (let i = 0; i < count; i++) { let s = 0; for (const [n, g] of cells) s += g * phi[i * NI + n]; p[i] = s; }
    h._proj = p; h._ver = this.ver;
    return p;
  }

  /**
   * Simulate n samples from ex.samp with the hits in ex (the excitation is not
   * advanced here). Same force profile as the explicit kernels.
   */
  run(n, ex) {
    const { M, K } = this.bank, count = this.modes.count;
    if (!this.tape || this.tape.length < n) this.tape = new Float32Array(Math.max(n, 1024));
    const tape = this.tape.subarray(0, n);
    for (let t0 = 0; t0 < n; t0 += MAX_BATCH) {
      const m = Math.min(MAX_BATCH, n - t0), samp = ex.samp + t0;
      const hits = ex.hits.filter((h) => h.startS < samp + m && h.startS + h.durS > samp).slice(-HITS);
      if (hits.length) {
        const F = this.f32('F', HITS * m * K), proj = this.f32('proj', HITS * count);
        F.fill(0, 0, hits.length * m * K);
        hits.forEach((h, hi) => {
          const steps = h.durS * K, start = (h.startS - samp) * K, peak = ((h.amp / stepScale(K, this.bank.fs)) * 2) / steps;
          for (let g = Math.max(0, Math.ceil(start)); g < m * K; g++) {
            const ph = (g - start) / Math.max(steps, 1);
            if (ph >= 1) break;
            if (ph >= 0) { const q = sin(Math.PI * ph); F[hi * m * K + g] = peak * q * q; }
          }
          proj.set(this.hitWeights(h).subarray(0, M), hi * count);
        });
        // proj rows are 'count' apart in memory but md_run expects M: pack them
        if (count !== M) for (let hi = 1; hi < hits.length; hi++) proj.copyWithin(hi * M, hi * count, hi * count + M);
      }
      this.x.md_run(m, M, K, this.ptr('x'), this.ptr('y'), this.ptr('C'), hits.length, this.ptr('proj'), this.ptr('F'),
        this.ptr('kin'), this.ptr('kout'), this.ptr('tape'));
      tape.set(this.f32('tape', m), t0);
    }
    return tape;
  }

  /** Take over from an explicit engine: grid displacement now and one step earlier. */
  fromGrid(cur, prev) {
    const { NI, count } = this.modes, M = this.bank.M, u = this.f32('u', NI), ix = this.grid.ix;
    for (const [src, dst] of [[cur, 'x'], [prev, 'y']]) {
      for (let n = 0; n < NI; n++) u[n] = src[ix[n]];
      this.x.md_project(M, NI, this.ptr('phi'), this.ptr('u'), this.ptr(dst));
      this.f32(dst, count).fill(0, M);
    }
  }

  /** Hand over to an explicit engine: grid displacement, previous step, carried values, and glow. */
  toGrid() {
    const { NI } = this.modes, M = this.bank.M, { NN, ix } = this.grid;
    const grid = (src) => {
      this.x.md_expand(M, NI, this.ptr('phi'), this.ptr(src), this.ptr('u'), 0);
      const g = new Float32Array(NN), u = this.f32('u', NI);
      for (let n = 0; n < NI; n++) g[ix[n]] = u[n];
      return g;
    };
    const cur = grid('x'), prev = grid('y');
    const carries = {};
    for (const [name, c] of Object.entries(this.spec.modal.carries)) {
      const src = c.of === 'prev' ? prev : cur, v = new Float64Array(NI);
      for (let n = 0; n < NI; n++) v[n] = src[ix[n]];
      const r = spmv(this.ops[c.op], v), g = new Float32Array(NN);
      for (let n = 0; n < NI; n++) g[ix[n]] = r[n];
      carries[name] = g;
    }
    return { cur, prev, carries, e: this.field().e, r: Math.sqrt(2 * (couplingEnergy(this.airy, this.grid, cur, this.P ? this.spec.modal.nonlinear(this.P) : 0) + VK_EPS)) };
  }

  /** Displacement and a smooth amplitude envelope over the grid, for drawing. */
  field(decay = 1) {
    const { NI } = this.modes, M = this.bank.M, { NN, ix } = this.grid;
    const xs = this.f32('x', M), ys = this.f32('y', M), w = this.f32('w', M), { cos, inv } = this.bank;
    for (let i = 0; i < M; i++) { const a = xs[i], b = ys[i]; w[i] = Math.max(0, (a * a - 2 * a * b * cos[i] + b * b) * inv[i]); }
    this.x.md_expand(M, NI, this.ptr('phi'), this.ptr('w'), this.ptr('u'), 1);
    let ua = this.f32('u', NI);
    for (let n = 0; n < NI; n++) this.e[n] = Math.max(Math.sqrt(ua[n]), this.e[n] * decay);
    this.x.md_expand(M, NI, this.ptr('phi'), this.ptr('x'), this.ptr('u'), 0);
    ua = this.f32('u', NI);
    const u = new Float32Array(NN), e = new Float32Array(NN);
    for (let n = 0; n < NI; n++) { u[ix[n]] = ua[n]; e[ix[n]] = this.e[n]; }
    return { u, e };
  }

  /** The step length changed (ratio = old / new): move each mode's earlier value to keep its velocity. */
  retime(ratio) {
    if (!this.modes) return;
    const n = this.modes.count, x = this.f32('x', n), y = this.f32('y', n);
    for (let i = 0; i < n; i++) y[i] = x[i] - (x[i] - y[i]) / ratio;
  }

  /** Policy context for grid states: stress modes and the stiffness operator. */
  get ctx() { return { airy: this.airy, B: this.ops?.B }; }

  /** Seed the glow envelope from an explicit engine's energy field. */
  setGlow(eGrid) { const ix = this.grid.ix; for (let n = 0; n < ix.length; n++) this.e[n] = eGrid[ix[n]]; }
}
