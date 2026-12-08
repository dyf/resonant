/**
 * Kick engine: a kickModel() on the CPU, as the drum2 assembly (src/parts/drum2.js) in WebAssembly.
 *   setModel(model)    load (or replace, keeping the motion of modes both models share)
 *   stroke(v, hold)    the beater leaves the pedal at v m/s; hold > 0 keeps pushing it (N): a buried stroke
 *   release()          the foot lets go
 *   run(n)             -> { inside, front } pressures in Pa at the two mics
 *   field(display)     batter displacement on the display grid from its low modes
 * Strokes and releases take effect at the start of the next run.
 */
import { AssemblyCpu } from '../parts/cpu.js';
import { OUT_MAX } from '../parts/assembly.js';
import { DRUM2, DRUM2_CARRY, drum2Model, drum2Params } from '../parts/drum2.js';

export class KickEngine {
  constructor(instance) { this.instance = instance; this.model = null; this.events = []; this.outside = { front: 1, top: 0 }; }
  get ready() { return !!this.model; }
  get count() { return this.model ? this.model.M : 0; }

  setModel(m) {
    const old = this.model ? { ids: this.model.ids, NC: this.model.NC, u: this.c.array('u').slice(), up: this.c.array('up').slice(),
      q: this.c.array('q').slice(), qp: this.c.array('qp').slice(), s: Object.fromEntries(DRUM2_CARRY.map((k) => [k, this.c.get(k)])) } : null;
    this.c = new AssemblyCpu(this.instance, DRUM2, this).load(drum2Model(m));
    this.model = m;
    this.setBeater(this.beater ?? { K: 3e8, p: 2.3, lam: 0.3 });
    if (old) {   // keep the motion: same modes by identity, the air, the beater, the room and r
      const at = new Map(old.ids.map((id, i) => [id, i])), u = this.c.array('u'), up = this.c.array('up');
      m.ids.forEach((id, i) => { const j = at.get(id); if (j !== undefined) { u[i] = old.u[j]; up[i] = old.up[j]; } });
      if (old.NC === m.NC) { this.c.array('q').set(old.q); this.c.array('qp').set(old.qp); }
      for (const [k, v] of Object.entries(old.s)) this.c.set(k, v);
      this.setTop(this.c.array('TOP').slice());   // the close mic's history through the new weights
    }
  }

  /** Contact law F = K delta^p (1 + lam delta'), from felt (soft, p ~ 2.3) to plastic (stiff, p ~ 1.5). */
  setBeater(b) {
    this.beater = b;
    if (this.model) for (const [k, v] of Object.entries(drum2Params(this.model, b, this.outside))) this.c.set(k, v);
  }
  /** Where strokes land from now on: the batter modes' weights (strikeWeights). */
  setKin(w) { if (this.model && w?.length === this.model.M) this.c.array('KIN').set(w); }
  /** The close mic's weights for the latest stroke's direction (micWeights). */
  setTop(w) {
    if (!this.model || w?.length !== this.model.M) return;
    const M = this.model.M, u = this.c.array('u'), up = this.c.array('up');
    this.c.array('TOP').set(w);
    // the mic's last two readings, as the new weights read the head: else its acceleration jumps
    let a = 0, b = 0; for (let i = 0; i < M; i++) { a += w[i] * u[i]; b += w[i] * up[i]; }
    this.c.set('wm1', a); this.c.set('wm2', b);
  }
  /** The outside channel: the front mic's gain (1: as the model says) and the close mic's. */
  setOutside(o) { this.outside = o; if (this.model) this.setBeater(this.beater); }

  stroke(v, hold = 0) { this.events = [{ name: 'stroke', at: 0, args: { sV: v, sHold: hold, land: 0 } }]; }
  release() { this.events.push({ name: 'release', at: 0 }); }
  get holding() {
    if (!this.model) return false;
    const last = this.events.at(-1);
    return last ? last.name === 'stroke' && last.args.sHold > 0 : this.c.get('hold') > 0;
  }

  reset() {
    if (!this.model) return;
    for (const k of ['u', 'up', 'F_', 'q', 'qp', 'z', 'dbuf']) this.c.array(k).fill(0);
    for (const k of DRUM2_CARRY) this.c.set(k, 0);
    this.c.set('zb', -0.02); this.c.set('r_batter', Math.sqrt(2e-12)); this.c.set('r_reso', Math.sqrt(2e-12));
    this.events = [];
  }

  /** n samples at both mics: views of the engine's own buffers, valid until the next run. */
  run(n) {
    if (!this.tapes || this.tapes.inside.length < n) this.tapes = { inside: new Float32Array(Math.max(n, 1024)), front: new Float32Array(Math.max(n, 1024)) };
    const inside = this.tapes.inside.subarray(0, n), front = this.tapes.front.subarray(0, n);
    for (let t0 = 0; t0 < n; t0 += OUT_MAX) {
      const m = Math.min(OUT_MAX, n - t0), o = this.c.run(m, this.events);
      this.events = [];
      inside.set(o.inside, t0); front.set(o.front, t0);
    }
    return { inside, front };
  }

  /** Batter displacement on the display grid's inside cells (display = kickDisplay(model, grid)). */
  field(display, out) {
    const u = this.c.array('u'), { idx, basis } = display, NI = out.length;
    out.fill(0);
    for (let q = 0; q < idx.length; q++) {
      const a = u[idx[q]]; if (a === 0) continue;
      for (let n = 0, o = q * NI; n < NI; n++) out[n] += a * basis[o + n];
    }
    return out;
  }

  /** Contact force on the head (N) and the beater's position (m, positive = into the head). */
  get beaterState() { return { Fc: this.c.get('Fc'), zb: this.c.get('zb') }; }
}
