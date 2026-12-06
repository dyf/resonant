/**
 * AudioWorklet processor (bundled separately and loaded from a string).
 *   mode 'ring': plays samples the GPU engine posts.
 *   mode 'cpu':  runs the instrument itself with the WebAssembly engines: the
 *                explicit grid, and (once the page sends mode shapes) the modal
 *                engine, switching between them as src/modal/policy.js says.
 *                It simulates at its own rate (fs) and resamples to the sound card's.
 *   mode 'kick': runs the kick drum's modal engine (src/kick) the same way.
 * Messages in:  wasm, ring, samples, cpu, modes, params, hit, finger, mic, clear, gain,
 *               kick (model), kickStroke, kickRelease, kickBeater, kickMic, act (actuator target).
 * Messages out: vis (displacement, energy, load, engine) about 30 times a second; under (GPU samples ran out); err.
 */
import { INSTRUMENTS } from '../instruments/index.js';
import { buildGrid } from '../engine/grid.js';
import { makeExcitation, makeOutput, addHit, advance, retime, carriesFor, ENGINE } from '../engine/params.js';
import { Resampler } from '../engine/resample.js';
import { CpuCore } from './core.js';
import { ModalEngine } from '../modal/engine.js';
import { KickEngine } from '../kick/engine.js';
import { airyModes } from '../engine/coupling.js';
import { needsGrid, canUseModes } from '../modal/policy.js';

const RING = 32768;          // GPU mode: samples posted by the page
const FIFO = 16384;          // CPU and kick modes: resampled output waiting for the next blocks
const nowMs = () => (globalThis.performance?.now ? performance.now() : Date.now());

class KitProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.mode = 'ring';
    this.ring = new Float32Array(RING); this.w = 0; this.r = 0; this.n = 0;
    this.gain = 1; this.x1 = 0; this.y1 = 0;
    this.blocks = 0; this.busyMs = 0; this.audioMs = 0;
    this.fifo = new Float32Array(FIFO); this.fr = 0; this.fn = 0; this.blk = new Float32Array(128);
    this.port.onmessage = (e) => { try { this.onMessage(e.data); } catch (err) { this.report(err); } };
  }
  report(err) { this.port.postMessage({ t: 'err', m: String(err?.stack || err) }); }

  onMessage(d) {
    switch (d.t) {
      case 'gain': this.gain = d.g; break;
      case 'wasm': this.instance = new WebAssembly.Instance(new WebAssembly.Module(d.bytes)); break;
      case 'ring': this.mode = 'ring'; this.n = 0; this.r = this.w; this.fed = false; break;
      case 'samples': this.fed = true; for (const v of d.s) { this.ring[this.w] = v; this.w = (this.w + 1) & (RING - 1); } this.n = Math.min(RING, this.n + d.s.length); break;
      case 'cpu': {
        this.kick = null;
        const spec = INSTRUMENTS[d.id];
        this.core = new CpuCore(this.instance, spec);
        this.core.setup(buildGrid(spec, d.G, d.R, d.ui));
        // a plate coupling with no modes to wait for (the hi-hat): the stretching crash needs only the mask
        if (spec.coupling?.kind === 'stretch' && !spec.modal) this.core.setAiry(airyModes(null, this.core.grid, 0, 'stretch'));
        this.K = d.K; this.fs = d.fs; this.ex = makeExcitation(); this.ex.frad = d.frad; this.ex.mk = d.mk;
        if (d.act) Object.assign(this.ex.act, d.act);
        this.out = makeOutput(spec, d.fs); this.rs = new Resampler(d.fs, sampleRate); this.fn = 0;
        this.P = null; this.mode = 'cpu';
        this.cfg = d.cfg; this.modal = null; this.engine = 'grid'; this.since = 0;
        break;
      }
      case 'modes': {
        if (d.cfg !== this.cfg || !this.core) break;          // for an older configuration
        const m = new ModalEngine(this.instance, this.core.spec);
        m.setModes(d.modes, this.core.grid, d.ops, d.airy);
        this.core.setAiry(d.airy);
        if (this.P) m.setParams(this.P, this.K, this.fs);
        m.setMic(this.ex.mk);
        this.modal = m;
        break;
      }
      case 'params': {
        if (d.K !== this.K && this.core) {        // step count changed: keep the motion of both engines
          const ratio = d.K / this.K, st = this.core.getState(), prev = retime(st.cur, st.prev, ratio);
          this.core.setState({ cur: st.cur, prev, carries: carriesFor(this.core.spec, this.core.grid, st.cur, prev) });
          this.modal?.retime(ratio);
          this.K = d.K;
        }
        this.P = d.P; this.modal?.setParams(d.P, this.K, this.fs);
        break;
      }
      case 'hit': if (this.mode === 'cpu') addHit(this.ex, d.h, this.ex.samp); break;
      case 'finger': if (this.mode === 'cpu') { this.ex.finger = d.on; this.ex.fpos = d.pos; if (d.rub) this.ex.rub = Math.max(this.ex.rub, d.rub); } break;
      case 'mic': if (this.ex) { this.ex.mk = d.mk; this.modal?.setMic(d.mk); } break;
      case 'clear': if (this.core) this.core.reset(); this.modal?.reset(); this.kick?.reset(); break;
      case 'kick': {
        if (this.mode !== 'kick' || !this.kick) { this.kick = new KickEngine(this.instance); this.core = null; this.modal = null; }
        if (this.fs !== d.model.fs || !this.rs) { this.fs = d.model.fs; this.rs = new Resampler(d.model.fs, sampleRate); this.fn = 0; }
        this.kick.setModel(d.model); if (d.beater) this.kick.setBeater(d.beater);
        this.display = d.display; this.kgain = d.gain; this.mode = 'kick'; this.engine = 'modes';
        this.disp = new Float32Array(d.NN); this.glow = new Float32Array(d.NN); this.dispU = new Float32Array(d.display.ix.length);
        break;
      }
      case 'kickStroke': this.kick?.stroke(d.v, d.hold); break;
      case 'act': if (this.ex) Object.assign(this.ex.act, d.act); break;   // the hi-hat pedal: new target and rate
      case 'kickRelease': this.kick?.release(); break;
      case 'kickBeater': this.kick?.setBeater(d.beater); break;
      case 'kickMic': this.kmic = d.mic; this.kgain = d.gain; break;
    }
  }

  process(_inputs, outputs) {
    try { this.render(outputs[0]); } catch (err) { if (!this.failed) { this.failed = true; this.report(err); } }
    return true;
  }

  /** L samples from whichever engine fits, handing state over when that changes. */
  step(L) {
    const spec = this.core.spec, m = this.modal?.ready ? this.modal : null;
    if (this.engine === 'modal' && (!m || needsGrid(spec, this.P, this.ex, L))) {
      if (m) this.core.setState(m.toGrid());
      this.engine = 'grid'; this.since = 0;
    }
    if (this.engine === 'grid') {
      const out = this.core.run(L, this.P, this.ex, this.K, this.fs);
      this.gridRan = true;
      this.since += L / this.fs;
      if (m) {
        const st = this.core.views();   // read in place: no copy every chunk
        if (canUseModes(spec, this.P, this.core.grid, this.ex, st.cur, st.prev, this.since, L, m.ctx)) {
          m.fromGrid(st.cur, st.prev); m.setGlow(this.core.state().e); this.engine = 'modal';
        }
      }
      return out;
    }
    const out = m.run(L, this.ex);
    advance(this.ex, L, this.fs);
    return out;
  }

  /**
   * L samples at the card's rate into this.blk: simulate in chunks at the simulation rate (produce(n) returns n
   * samples), resample, and queue in the FIFO until there is a block's worth. Allocates nothing once warmed up.
   */
  fill(L, produce) {
    const t0 = nowMs();
    while (this.fn < L) {
      const n = Math.max(16, Math.ceil(((L - this.fn) * this.fs) / sampleRate) + 4);
      const y = this.rs.push(produce(n));
      for (let i = 0; i < y.length; i++) this.fifo[(this.fr + this.fn + i) & (FIFO - 1)] = y[i];
      this.fn += y.length;
    }
    if (this.blk.length !== L) this.blk = new Float32Array(L);
    for (let i = 0; i < L; i++) this.blk[i] = this.fifo[(this.fr + i) & (FIFO - 1)];
    this.fr = (this.fr + L) & (FIFO - 1); this.fn -= L;
    this.busyMs += nowMs() - t0; this.audioMs += (L / sampleRate) * 1000;
    return this.blk;
  }

  render(out) {
    const L = out[0].length;
    let src = null;
    if (this.mode === 'kick' && this.kick?.ready) {
      src = this.fill(L, (n) => {
        const o = this.kick.run(n), x = this.kmic === 'front' ? o.front : o.inside, g = this.kgain;
        for (let i = 0; i < n; i++) x[i] *= g;
        return x;
      });
      if (++this.blocks % 12 === 0) {
        // the batter from its low modes, scaled for drawing; glow = recent peak
        const D = this.display, u = this.kick.field(D, this.dispU), dec = Math.exp((-12 * L) / (ENGINE.glowTime * sampleRate));
        this.disp.fill(0);
        for (let n = 0; n < D.ix.length; n++) { const k = D.ix[n], v = u[n] * D.scale; this.disp[k] = v; this.glow[k] = Math.max(Math.abs(v), this.glow[k] * dec); }
        this.port.postMessage({ t: 'vis', u: this.disp.slice(), e: this.glow.slice(), load: this.busyMs / this.audioMs, engine: 'modes', modes: this.kick.count, beater: this.kick.beaterState });
        this.busyMs = this.audioMs = 0;
      }
    } else if (this.mode === 'cpu' && this.core && this.P) {
      src = this.fill(L, (n) => this.out(this.step(n)));
      if (++this.blocks % 12 === 0) {
        const s = this.engine === 'modal' ? this.modal.field(Math.exp((-12 * L) / (ENGINE.glowTime * sampleRate))) : this.core.state();
        this.port.postMessage({ t: 'vis', u: s.u.slice(), e: s.e.slice(), load: this.busyMs / this.audioMs, engine: this.gridRan ? 'grid' : this.engine, modes: this.modal?.count ?? 0 });
        this.busyMs = this.audioMs = 0; this.gridRan = false;   // report the grid if it ran at all since the last report
      }
    }
    // GPU mode: the page's samples ran out mid-stream (not just before the first): tell it to work further ahead
    if (this.mode === 'ring' && this.fed && this.n < L && currentTime - (this.underAt ?? -1) > 0.25) { this.underAt = currentTime; this.port.postMessage({ t: 'under' }); }
    for (let i = 0; i < L; i++) {
      let x = 0;
      if (src) x = src[i];
      else if (this.mode === 'ring' && this.n > 0) { x = this.ring[this.r]; this.r = (this.r + 1) & (RING - 1); this.n--; }
      const y = x - this.x1 + 0.996 * this.y1; this.x1 = x; this.y1 = y;   // DC blocker
      const v = Math.tanh(y * this.gain);                                     // soft limiter
      for (const ch of out) ch[i] = v;
    }
  }
}
registerProcessor('kit', KitProcessor);
