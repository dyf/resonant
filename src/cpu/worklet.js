/**
 * AudioWorklet processor (bundled separately and loaded from a string): a set of voices, mixed.
 *
 * Every voice has an id the page chose and is one of:
 *   ring  plays samples the page posts (the GPU engine, and modes run on the page);
 *   grid  runs an instrument here with the WebAssembly engines: the explicit grid, and (once the page sends mode
 *         shapes) the modal engine, switching between them as src/modal/policy.js says;
 *   kick  runs the kick drum's modal engine (src/kick).
 * The grid and kick voices simulate at their own rate (fs) and resample to the sound card's.
 *
 * Messages in:  wasm, gain (master), voice {id, kind, ...setup} (adds or replaces), drop {id},
 *               to {id, m} (a message for one voice: see each class's onMessage).
 * Messages out: vis {id, ...} (displacement, energy, load, engine) about 30 times a second per simulating voice;
 *               under {id} (a ring voice's samples ran out); err.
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

const RING = 32768;          // a ring voice's samples posted by the page
const FIFO = 16384;          // a simulating voice's resampled output waiting for the next blocks
const VIS_BLOCKS = 12;       // blocks between visual reports
const nowMs = () => (globalThis.performance?.now ? performance.now() : Date.now());

/** Plays what the page sends. */
class RingVoice {
  constructor(id, post) { this.id = id; this.post = post; this.ring = new Float32Array(RING); this.w = 0; this.r = 0; this.n = 0; this.fed = false; }
  onMessage(d) {
    if (d.t !== 'samples') return;
    this.fed = true;
    for (const v of d.s) { this.ring[this.w] = v; this.w = (this.w + 1) & (RING - 1); }
    this.n = Math.min(RING, this.n + d.s.length);
  }
  /** Adds L samples into mix. */
  mixInto(mix, L) {
    // the page's samples ran out mid-stream (not just before the first): tell it to work further ahead
    if (this.fed && this.n < L && currentTime - (this.underAt ?? -1) > 0.25) { this.underAt = currentTime; this.post({ t: 'under', id: this.id }); }
    const m = Math.min(L, this.n);
    for (let i = 0; i < m; i++) { mix[i] += this.ring[this.r]; this.r = (this.r + 1) & (RING - 1); }
    this.n -= m;
  }
}

/** A voice that simulates here: produce(n) gives n samples at its rate fs; they are resampled and queued. */
class SimVoice {
  constructor(id, post, fs) {
    this.id = id; this.post = post; this.fs = fs; this.rs = new Resampler(fs, sampleRate);
    this.fifo = new Float32Array(FIFO); this.fr = 0; this.fn = 0;
    this.blocks = 0; this.busyMs = 0; this.audioMs = 0;
  }
  setRate(fs) { if (fs !== this.fs) { this.fs = fs; this.rs = new Resampler(fs, sampleRate); this.fn = 0; } }
  mixInto(mix, L) {
    if (!this.ready()) return;
    const t0 = nowMs();
    while (this.fn < L) {
      const n = Math.max(16, Math.ceil(((L - this.fn) * this.fs) / sampleRate) + 4);
      const y = this.rs.push(this.produce(n));
      for (let i = 0; i < y.length; i++) this.fifo[(this.fr + this.fn + i) & (FIFO - 1)] = y[i];
      this.fn += y.length;
    }
    for (let i = 0; i < L; i++) mix[i] += this.fifo[(this.fr + i) & (FIFO - 1)];
    this.fr = (this.fr + L) & (FIFO - 1); this.fn -= L;
    this.busyMs += nowMs() - t0; this.audioMs += (L / sampleRate) * 1000;
    if (++this.blocks % VIS_BLOCKS === 0) { this.report(L); this.busyMs = this.audioMs = 0; }
  }
}

/** A grid instrument (and its modes) on the CPU. */
class GridVoice extends SimVoice {
  constructor(id, post, instance, d) {
    super(id, post, d.fs);
    this.instance = instance;
    const spec = INSTRUMENTS[d.inst];
    this.core = new CpuCore(instance, spec);
    this.core.setup(buildGrid(spec, d.G, d.R, d.ui));
    // a plate coupling with no modes to wait for (the hi-hat): the stretching crash needs only the mask
    if (spec.coupling?.kind === 'stretch' && !spec.modal) this.core.setAiry(airyModes(null, this.core.grid, 0, 'stretch'));
    this.K = d.K; this.ex = makeExcitation(); this.ex.frad = d.frad; this.ex.mk = d.mk;
    if (d.act) Object.assign(this.ex.act, d.act);
    this.out = makeOutput(spec, d.fs);
    this.P = null; this.cfg = d.cfg; this.modal = null; this.engine = 'grid'; this.since = 0;
  }
  ready() { return !!this.P; }
  onMessage(d) {
    switch (d.t) {
      case 'modes': {
        if (d.cfg !== this.cfg) break;          // for an older configuration
        const m = new ModalEngine(this.instance, this.core.spec);
        m.setModes(d.modes, this.core.grid, d.ops, d.airy);
        this.core.setAiry(d.airy);
        if (this.P) m.setParams(this.P, this.K, this.fs);
        m.setMic(this.ex.mk);
        this.modal = m;
        break;
      }
      case 'params': {
        if (d.K !== this.K) {        // step count changed: keep the motion of both engines
          const ratio = d.K / this.K, st = this.core.getState(), prev = retime(st.cur, st.prev, ratio);
          this.core.setState({ cur: st.cur, prev, carries: carriesFor(this.core.spec, this.core.grid, st.cur, prev) });
          this.modal?.retime(ratio);
          this.K = d.K;
        }
        this.P = d.P; this.modal?.setParams(d.P, this.K, this.fs);
        break;
      }
      case 'hit': addHit(this.ex, d.h, this.ex.samp); break;
      case 'finger': this.ex.finger = d.on; this.ex.fpos = d.pos; if (d.rub) this.ex.rub = Math.max(this.ex.rub, d.rub); break;
      case 'mic': this.ex.mk = d.mk; this.modal?.setMic(d.mk); break;
      case 'act': Object.assign(this.ex.act, d.act); break;   // the hi-hat pedal: new target and rate
      case 'clear': this.core.reset(); this.modal?.reset(); break;
    }
  }
  /** n samples from whichever engine fits, handing state over when that changes. */
  produce(n) { return this.out(this.step(n)); }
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
  report(L) {
    const s = this.engine === 'modal' ? this.modal.field(Math.exp((-VIS_BLOCKS * L) / (ENGINE.glowTime * sampleRate))) : this.core.state();
    this.post({ t: 'vis', id: this.id, u: s.u.slice(), e: s.e.slice(), load: this.busyMs / this.audioMs, engine: this.gridRan ? 'grid' : this.engine, modes: this.modal?.count ?? 0 });
    this.gridRan = false;   // report the grid if it ran at all since the last report
  }
}

/** The kick drum's modal engine. */
class KickVoice extends SimVoice {
  constructor(id, post, instance, d) {
    super(id, post, d.model.fs);
    this.kick = new KickEngine(instance); this.mic = 'inside'; this.gain = 1;
    this.onMessage({ ...d, t: 'model' });
  }
  ready() { return this.kick.ready; }
  onMessage(d) {
    switch (d.t) {
      case 'model':
        this.setRate(d.model.fs);
        this.kick.setModel(d.model); if (d.beater) this.kick.setBeater(d.beater);
        if (d.gain != null) this.gain = d.gain;
        this.display = d.display;
        this.disp = new Float32Array(d.NN); this.glow = new Float32Array(d.NN); this.dispU = new Float32Array(d.display.ix.length);
        break;
      case 'stroke': this.kick.stroke(d.v, d.hold); break;
      case 'release': this.kick.release(); break;
      case 'beater': this.kick.setBeater(d.beater); break;
      case 'mic': this.mic = d.mic; this.gain = d.gain; break;
      case 'clear': this.kick.reset(); break;
    }
  }
  produce(n) {
    const o = this.kick.run(n), x = this.mic === 'front' ? o.front : o.inside, g = this.gain;
    for (let i = 0; i < n; i++) x[i] *= g;
    return x;
  }
  report(L) {
    // the batter from its low modes, scaled for drawing; glow = recent peak
    const D = this.display, u = this.kick.field(D, this.dispU), dec = Math.exp((-VIS_BLOCKS * L) / (ENGINE.glowTime * sampleRate));
    this.disp.fill(0);
    for (let n = 0; n < D.ix.length; n++) { const k = D.ix[n], v = u[n] * D.scale; this.disp[k] = v; this.glow[k] = Math.max(Math.abs(v), this.glow[k] * dec); }
    this.post({ t: 'vis', id: this.id, u: this.disp.slice(), e: this.glow.slice(), load: this.busyMs / this.audioMs, engine: 'modes', modes: this.kick.count, beater: this.kick.beaterState });
  }
}

class KitProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.voices = new Map();
    this.gain = 1; this.x1 = 0; this.y1 = 0; this.mix = new Float32Array(128);
    this.post = (m) => this.port.postMessage(m);
    this.port.onmessage = (e) => { try { this.onMessage(e.data); } catch (err) { this.report(err); } };
  }
  report(err) { this.post({ t: 'err', m: String(err?.stack || err) }); }

  onMessage(d) {
    switch (d.t) {
      case 'gain': this.gain = d.g; break;
      case 'wasm': this.instance = new WebAssembly.Instance(new WebAssembly.Module(d.bytes)); break;
      case 'voice': {
        const v = d.kind === 'ring' ? new RingVoice(d.id, this.post)
          : d.kind === 'grid' ? new GridVoice(d.id, this.post, this.instance, d)
          : d.kind === 'kick' ? new KickVoice(d.id, this.post, this.instance, d) : null;
        if (!v) throw new Error(`unknown voice kind ${d.kind}`);
        this.voices.set(d.id, v);
        break;
      }
      case 'drop': this.voices.delete(d.id); break;
      case 'to': this.voices.get(d.id)?.onMessage(d.m); break;
    }
  }

  process(_inputs, outputs) {
    try { this.render(outputs[0]); } catch (err) { if (!this.failed) { this.failed = true; this.report(err); } }
    return true;
  }

  render(out) {
    const L = out[0].length;
    if (this.mix.length !== L) this.mix = new Float32Array(L);
    const mix = this.mix; mix.fill(0);
    for (const v of this.voices.values()) v.mixInto(mix, L);
    for (let i = 0; i < L; i++) {
      const x = mix[i];
      const y = x - this.x1 + 0.996 * this.y1; this.x1 = x; this.y1 = y;   // DC blocker
      const s = Math.tanh(y * this.gain);                                     // soft limiter
      for (const ch of out) ch[i] = s;
    }
  }
}
registerProcessor('kit', KitProcessor);
