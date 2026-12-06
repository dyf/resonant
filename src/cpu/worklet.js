/**
 * AudioWorklet processor (bundled separately and loaded from a string).
 *   mode 'ring': plays samples the GPU engine posts.
 *   mode 'cpu':  runs the instrument itself with the WebAssembly engines: the
 *                explicit grid, and (once the page sends mode shapes) the modal
 *                engine, switching between them as src/modal/policy.js says.
 * Messages in:  wasm, ring, samples, cpu, modes, params, hit, finger, mic, clear, gain.
 * Messages out: vis (displacement, energy, load, engine) about 30 times a second; err.
 */
import { INSTRUMENTS } from '../instruments/index.js';
import { buildGrid } from '../engine/grid.js';
import { makeExcitation, makeOutput, addHit, advance, ENGINE } from '../engine/params.js';
import { CpuCore } from './core.js';
import { ModalEngine } from '../modal/engine.js';
import { needsGrid, canUseModes } from '../modal/policy.js';

const RING = 32768;
const nowMs = () => (globalThis.performance?.now ? performance.now() : Date.now());

class KitProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.mode = 'ring';
    this.ring = new Float32Array(RING); this.w = 0; this.r = 0; this.n = 0;
    this.gain = 1; this.x1 = 0; this.y1 = 0;
    this.blocks = 0; this.busyMs = 0; this.audioMs = 0;
    this.port.onmessage = (e) => { try { this.onMessage(e.data); } catch (err) { this.report(err); } };
  }
  report(err) { this.port.postMessage({ t: 'err', m: String(err?.stack || err) }); }

  onMessage(d) {
    switch (d.t) {
      case 'gain': this.gain = d.g; break;
      case 'wasm': this.instance = new WebAssembly.Instance(new WebAssembly.Module(d.bytes)); break;
      case 'ring': this.mode = 'ring'; this.n = 0; this.r = this.w; break;
      case 'samples': for (const v of d.s) { this.ring[this.w] = v; this.w = (this.w + 1) & (RING - 1); } this.n = Math.min(RING, this.n + d.s.length); break;
      case 'cpu': {
        const spec = INSTRUMENTS[d.id];
        this.core = new CpuCore(this.instance, spec);
        this.core.setup(buildGrid(spec, d.G, d.R, d.ui));
        this.K = d.K; this.ex = makeExcitation(); this.ex.frad = d.frad; this.ex.mk = d.mk;
        this.out = makeOutput(spec); this.P = null; this.mode = 'cpu';
        this.cfg = d.cfg; this.modal = null; this.engine = 'grid'; this.since = 0;
        break;
      }
      case 'modes': {
        if (d.cfg !== this.cfg || !this.core) break;          // for an older configuration
        const m = new ModalEngine(this.instance, this.core.spec);
        m.setModes(d.modes, this.core.grid, d.ops, d.airy);
        this.core.setAiry(d.airy);
        if (this.P) m.setParams(this.P, this.K, sampleRate);
        m.setMic(this.ex.mk);
        this.modal = m;
        break;
      }
      case 'params': this.P = d.P; this.modal?.setParams(d.P, this.K, sampleRate); break;
      case 'hit': if (this.mode === 'cpu') addHit(this.ex, d.h, this.ex.samp); break;
      case 'finger': if (this.mode === 'cpu') { this.ex.finger = d.on; this.ex.fpos = d.pos; if (d.rub) this.ex.rub = Math.max(this.ex.rub, d.rub); } break;
      case 'mic': if (this.ex) { this.ex.mk = d.mk; this.modal?.setMic(d.mk); } break;
      case 'clear': if (this.core) this.core.reset(); this.modal?.reset(); break;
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
      const out = this.core.run(L, this.P, this.ex, this.K, sampleRate);
      this.since += L / sampleRate;
      if (m) {
        const st = this.core.getState();
        if (canUseModes(spec, this.P, this.core.grid, this.ex, st.cur, st.prev, this.since, L, m.ctx)) {
          m.fromGrid(st.cur, st.prev); m.setGlow(this.core.state().e); this.engine = 'modal';
        }
      }
      return out;
    }
    const out = m.run(L, this.ex);
    advance(this.ex, L, sampleRate);
    return out;
  }

  render(out) {
    const L = out[0].length;
    let src = null;
    if (this.mode === 'cpu' && this.core && this.P) {
      const t0 = nowMs();
      src = this.out(this.step(L));
      this.busyMs += nowMs() - t0; this.audioMs += (L / sampleRate) * 1000;
      if (++this.blocks % 12 === 0) {
        const s = this.engine === 'modal' ? this.modal.field(Math.exp((-12 * L) / (ENGINE.glowTime * sampleRate))) : this.core.state();
        this.port.postMessage({ t: 'vis', u: s.u.slice(), e: s.e.slice(), load: this.busyMs / this.audioMs, engine: this.engine, modes: this.modal?.count ?? 0 });
        this.busyMs = this.audioMs = 0;
      }
    }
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
