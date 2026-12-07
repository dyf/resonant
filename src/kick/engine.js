/**
 * Kick engine: runs a kickModel() with the kk_run WebAssembly function.
 *   setModel(model)    load (or replace, keeping the motion of modes both models share)
 *   stroke(v, hold)    the beater leaves the pedal at v m/s; hold > 0 keeps pushing it (N): a buried stroke
 *   release()          the foot lets go
 *   run(n)             -> { inside, front } pressures in Pa at the two mics
 *   field(display)     batter displacement on the display grid from its low modes
 */
import { KK } from './kernel.js';

const MAX_BATCH = 4096;

export class KickEngine {
  constructor(instance) { this.x = instance.exports; this.model = null; }
  get ready() { return !!this.model; }
  get count() { return this.model ? this.model.M : 0; }

  setModel(m) {
    const old = this.model ? { ids: this.model.ids, u: this.arr('u', this.model.M).slice(), up: this.arr('up', this.model.M).slice(),
      NC: this.model.NC, q: this.arr('q', this.model.NC).slice(), qp: this.arr('qp', this.model.NC).slice(), hdr: this.hdrF().slice(0, 40) } : null;
    // layout in 32-bit words
    const lay = {}; let off = KK.HEADER;
    const put = (name, n) => { lay[name] = off; off += (n + 3) & ~3; };
    const M = m.M, NC = m.NC, nnz = m.val.length, dlen = Math.max(1, m.front.delay);
    for (const k of ['A1', 'A2', 'UD', 'UDH', 'LAM', 'KIN', 'VOL', 'TOP', 'u', 'up', 'F']) put(k, M);
    for (const k of ['CW', 'B1', 'B2', 'CUDH', 'OUT', 'q', 'qp', 'z']) put(k, NC);
    put('rowPtr', NC + 1); put('col', nnz); put('val', nnz); put('dbuf', dlen);
    put('tin', MAX_BATCH); put('tfr', MAX_BATCH);
    const base = this.x.md_heap(off * 4);
    if (!base) throw new Error('not enough memory for the kick');
    this.base = base; this.lay = lay; this.model = m;
    const H = this.hdrU(), Hf = this.hdrF();
    H.fill(0);
    H[KK.M] = M; H[KK.Mb] = m.Mb; H[KK.NC] = NC; H[KK.DLEN] = dlen; H[KK.DPOS] = 0;
    for (const k of ['A1', 'A2', 'UD', 'UDH', 'LAM', 'KIN', 'VOL', 'TOP', 'u', 'up', 'F', 'CW', 'B1', 'B2', 'CUDH', 'OUT', 'q', 'qp', 'z', 'rowPtr', 'col', 'val', 'dbuf']) H[KK[k]] = lay[k];
    new Uint32Array(this.x.memory.buffer, base + KK.HEADER * 4, off - KK.HEADER).fill(0);   // the heap may hold anything
    for (const k of ['A1', 'A2', 'UD', 'UDH', 'LAM', 'KIN', 'VOL']) this.arr(k, M).set(m[k]);
    if (m.TOP) this.arr('TOP', M).set(m.TOP);
    for (const k of ['CW', 'B1', 'B2', 'CUDH', 'OUT']) this.arr(k, NC).set(m[k]);
    new Uint32Array(this.x.memory.buffer, base + lay.rowPtr * 4, NC + 1).set(m.rowPtr);
    new Uint32Array(this.x.memory.buffer, base + lay.col * 4, nnz).set(m.col);
    this.arr('val', nnz).set(m.val);
    const h = m.h;
    Hf[KK.h] = h; Hf[KK.betaB] = m.betaB * h * h; Hf[KK.betaR] = m.betaR * h * h; Hf[KK.eps] = 1e-12; Hf[KK.r] = Math.sqrt(2e-12);
    const R = m.room;
    Hf[KK.Mm] = R.Mm; Hf[KK.Rm] = R.Rm; Hf[KK.Mf] = R.Mf; Hf[KK.Rf] = R.Rf; Hf[KK.Cf] = R.Cf;
    Hf[KK.gFront] = m.front.gain; Hf[KK.gTop] = 0; Hf[KK.zb] = -0.02; Hf[KK.mb] = m.beaterMass ?? 0.06;   // the kick's beater, or a drumstick's effective mass
    this.setBeater(this.beater ?? { K: 3e8, p: 2.3, lam: 0.3 });
    if (this.outside) this.setOutside(this.outside);
    if (old) {   // keep the motion: same modes by identity, the air, the beater, the room and r
      const at = new Map(old.ids.map((id, i) => [id, i])), u = this.arr('u', M), up = this.arr('up', M);
      m.ids.forEach((id, i) => { const j = at.get(id); if (j !== undefined) { u[i] = old.u[j]; up[i] = old.up[j]; } });
      if (old.NC === NC) { this.arr('q', NC).set(old.q); this.arr('qp', NC).set(old.qp); }
      for (const k of ['r', 'UMm', 'UMf0', 'UMf1', 'Qf0', 'Qf1', 'zb', 'vb', 'hold', 'dprev', 'UrPrev', 'UbPrev']) Hf[KK[k]] = old.hdr[KK[k]];
    }
  }

  hdrU() { return new Uint32Array(this.x.memory.buffer, this.base, KK.HEADER); }
  hdrF() { return new Float32Array(this.x.memory.buffer, this.base, KK.HEADER); }
  arr(name, n) { return new Float32Array(this.x.memory.buffer, this.base + this.lay[name] * 4, n); }

  /** Contact law F = K delta^p (1 + lam delta'), from felt (soft, p ~ 2.3) to plastic (stiff, p ~ 1.5). */
  setBeater(b) {
    this.beater = b;
    if (!this.model) return;
    const Hf = this.hdrF(); Hf[KK.Kb] = b.K; Hf[KK.pb] = b.p; Hf[KK.lb] = b.lam;
  }

  /** Where strokes land from now on: the batter modes' weights (strikeWeights). */
  setKin(w) { if (this.model && w?.length === this.model.M) this.arr('KIN', this.model.M).set(w); }
  /** The close mic's weights for the latest stroke's direction (micWeights). */
  setTop(w) {
    if (!this.model || w?.length !== this.model.M) return;
    const M = this.model.M, u = this.arr('u', M), up = this.arr('up', M), Hf = this.hdrF();
    this.arr('TOP', M).set(w);
    // the mic's last two readings, as the new weights read the head: else its acceleration jumps
    let a = 0, b = 0; for (let i = 0; i < M; i++) { a += w[i] * u[i]; b += w[i] * up[i]; }
    Hf[KK.wm1] = a; Hf[KK.wm2] = b;
  }
  /** The outside channel: the front mic's gain (1: as the model says) and the close mic's. */
  setOutside(o) { this.outside = o; if (this.model) { const Hf = this.hdrF(); Hf[KK.gFront] = this.model.front.gain * o.front; Hf[KK.gTop] = o.top; } }

  stroke(v, hold = 0) {
    const Hf = this.hdrF();
    // the beater starts 1 mm from the head (or where it is, if it is already close)
    Hf[KK.zb] = Math.max(Hf[KK.zb], -0.001); Hf[KK.vb] = v; Hf[KK.hold] = hold;
  }
  release() { this.hdrF()[KK.hold] = 0; }
  get holding() { return this.model ? this.hdrF()[KK.hold] > 0 : false; }

  reset() {
    if (!this.model) return;
    const { M, NC } = this.model;
    for (const k of ['u', 'up', 'F']) this.arr(k, M).fill(0);
    for (const k of ['q', 'qp', 'z']) this.arr(k, NC).fill(0);
    this.arr('dbuf', Math.max(1, this.model.front.delay)).fill(0);
    const Hf = this.hdrF();
    for (const k of ['UMm', 'UMf0', 'UMf1', 'Qf0', 'Qf1', 'vb', 'hold', 'dprev', 'UrPrev', 'UbPrev']) Hf[KK[k]] = 0;
    Hf[KK.zb] = -0.02; Hf[KK.r] = Math.sqrt(2e-12);
  }

  /** n samples at both mics: views of the engine's own buffers, valid until the next run. */
  run(n) {
    if (!this.tapes || this.tapes.inside.length < n) this.tapes = { inside: new Float32Array(Math.max(n, 1024)), front: new Float32Array(Math.max(n, 1024)) };
    const inside = this.tapes.inside.subarray(0, n), front = this.tapes.front.subarray(0, n);
    for (let t0 = 0; t0 < n; t0 += MAX_BATCH) {
      const m = Math.min(MAX_BATCH, n - t0);
      this.x.kk_run(this.base, m, this.base + this.lay.tin * 4, this.base + this.lay.tfr * 4);
      inside.set(this.arr('tin', m), t0); front.set(this.arr('tfr', m), t0);
    }
    return { inside, front };
  }

  /** Batter displacement on the display grid's inside cells (display = kickDisplay(model, grid)). */
  field(display, out) {
    const u = this.arr('u', this.model.M), { idx, basis } = display, NI = out.length;
    out.fill(0);
    for (let q = 0; q < idx.length; q++) {
      const a = u[idx[q]]; if (a === 0) continue;
      for (let n = 0, o = q * NI; n < NI; n++) out[n] += a * basis[o + n];
    }
    return out;
  }

  /** Contact force on the head (N) and the beater's position (m, positive = into the head). */
  get beaterState() { const Hf = this.hdrF(); return { Fc: Hf[KK.Fc], zb: Hf[KK.zb] }; }
}
