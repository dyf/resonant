/**
 * AudioWorklet processor (bundled separately and loaded from a string).
 *   mode 'ring': plays samples the GPU engine posts.
 *   mode 'cpu':  runs the instrument itself with the WebAssembly engine.
 * Messages in:  wasm, ring, samples, cpu, params, hit, finger, mic, clear, gain.
 * Messages out: vis (displacement, energy, load) about 30 times a second; err.
 */
import { INSTRUMENTS } from '../instruments/index.js';
import { buildGrid } from '../engine/grid.js';
import { makeExcitation, makeOutput, addHit } from '../engine/params.js';
import { CpuCore } from './core.js';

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
        break;
      }
      case 'params': this.P = d.P; break;
      case 'hit': if (this.mode === 'cpu') addHit(this.ex, d.h, this.ex.samp); break;
      case 'finger': if (this.mode === 'cpu') { this.ex.finger = d.on; this.ex.fpos = d.pos; if (d.rub) this.ex.rub = Math.max(this.ex.rub, d.rub); } break;
      case 'mic': if (this.ex) this.ex.mk = d.mk; break;
      case 'clear': if (this.core) this.core.reset(); break;
    }
  }

  process(_inputs, outputs) {
    try { this.render(outputs[0]); } catch (err) { if (!this.failed) { this.failed = true; this.report(err); } }
    return true;
  }

  render(out) {
    const L = out[0].length;
    let src = null;
    if (this.mode === 'cpu' && this.core && this.P) {
      const t0 = nowMs();
      src = this.out(this.core.run(L, this.P, this.ex, this.K, sampleRate));
      this.busyMs += nowMs() - t0; this.audioMs += (L / sampleRate) * 1000;
      if (++this.blocks % 12 === 0) {
        const s = this.core.state();
        this.port.postMessage({ t: 'vis', u: s.u.slice(), e: s.e.slice(), load: this.busyMs / this.audioMs });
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
