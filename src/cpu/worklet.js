/**
 * AudioWorklet processor (bundled separately and loaded from a string): the band's mix as the page's sound, in the
 * engine's WebAssembly (runtime/engine/engine.cpp, through src/engine/host.js). The page's session sends its
 * messages as bytes; what the mix has to say (each voice's report, a ring running dry) goes back as bytes.
 *
 * From the page: wasm {module | bytes} (engine.wasm), b {b} (a message for the mix: wire.hpp ToMix), port {id, port}
 * (a voice simulating in a thread of the pool plays here: its samples come over the port), peaks (for tests).
 * To the page: b {b} (wire.hpp FromMix), peaks {v}, err {m}.
 * To a voice thread, over its port, after every block: played {C, T} (samples played, and the audio time after
 * this block), under (it ran dry).
 */
import { Engine, head, MIX, utf8 } from '../engine/host.js';

const enc = utf8;

class KitProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ports = new Map();   // voice id -> { port, id: [ptr, n] (its id in the engine's memory) }
    this.early = [];          // messages before the engine's module
    this.port.onmessage = (e) => { try { this.onMessage(e.data); } catch (err) { this.report(err); } };
  }
  report(err) { this.port.postMessage({ t: 'err', m: String(err?.stack || err) }); }

  onMessage(d) {
    if (d.t === 'wasm') {
      this.en = new Engine(d.module ?? new WebAssembly.Module(d.bytes));
      this.mix = this.en.check(this.en.x.en_mix_new(sampleRate));
      for (const m of this.early.splice(0)) this.onMessage(m);
      return;
    }
    if (!this.en) { this.early.push(d); return; }
    const en = this.en;
    if (d.t === 'b') {
      const h = head(d.b);
      if (h.kind === MIX.drop) this.closePort(h.id);
      en.x.en_mix_now(this.mix, currentTime);
      en.with([d.b], (p, n) => en.check(en.x.en_mix_receive(this.mix, p, n)));
      this.flush();
    } else if (d.t === 'port') {
      this.closePort(d.id);
      const id = en.put(enc.encode(d.id));
      en.x.en_port_add(this.mix, ...id);
      this.ports.set(d.id, { port: d.port, id });
      d.port.onmessage = (e) => { try { this.fromThread(d.id, e.data); } catch (err) { this.report(err); } };
    } else if (d.t === 'peaks') {
      const v = JSON.parse(utf8.decode(en.cstr(en.x.en_mix_peaks(this.mix))));
      this.port.postMessage({ t: 'peaks', v });
    }
  }
  closePort(id) {
    const p = this.ports.get(id);
    if (!p) return;
    p.port.close(); this.en.free(p.id[0]); this.ports.delete(id);
  }
  /** Samples a voice thread made, at the output rate; or idle (asleep: no samples is no dropout). */
  fromThread(id, d) {
    const p = this.ports.get(id), en = this.en;
    if (!p) return;
    if (d.t === 'idle') { en.x.en_port_idle(this.mix, ...p.id); return; }
    if (d.t !== 'samples') return;
    const [q] = en.put(new Uint8Array(d.s.buffer, d.s.byteOffset, d.s.byteLength));
    try { en.x.en_port_samples(this.mix, ...p.id, q, d.wide ? d.s.length / 2 : d.s.length, d.wide ? 1 : 0); } finally { en.free(q); }
  }
  /** What the mix has to say, to the page. */
  flush() { for (const b of this.en.out()) this.port.postMessage({ t: 'b', b }, [b.buffer]); }

  process(_inputs, outputs) {
    try { this.render(outputs[0]); } catch (err) { if (!this.failed) { this.failed = true; this.report(err); } }
    return true;
  }

  render(out) {
    const L = out[0].length, chans = Math.min(2, out.length);   // the node is made with two output channels
    if (!this.en) { for (let ch = 0; ch < chans; ch++) out[ch].fill(0); return; }   // silent until the engine's module comes
    const en = this.en;
    en.x.en_mix_now(this.mix, currentTime);
    const q = en.check(en.x.en_mix_render(this.mix, L)), f = en.f32;
    for (let ch = 0; ch < chans; ch++) out[ch].set(f.subarray(q / 4 + ch * L, q / 4 + (ch + 1) * L));
    // each voice thread: how far playback has got, and whether it ran dry
    const T = currentTime + L / sampleRate, under = en.x.en_alloc(4);
    try {
      for (const p of this.ports.values()) {
        const C = en.x.en_port_played(this.mix, ...p.id, under);
        if (C < 0) continue;
        if (new Int32Array(en.x.memory.buffer, under, 1)[0]) p.port.postMessage({ t: 'under' });
        p.port.postMessage({ t: 'played', C, T });
      }
    } finally { en.free(under); }
    this.flush();
  }
}
registerProcessor('kit', KitProcessor);
