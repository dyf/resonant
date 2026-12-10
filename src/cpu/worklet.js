/**
 * AudioWorklet processor (bundled separately and loaded from a string): the band's mixer (src/core/mixer.js) as
 * the page's sound. Its messages are the mixer's; this only connects it to the port and the sound card.
 */
import { Mixer } from '../core/mixer.js';

class KitProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    const post = (m) => this.port.postMessage(m);
    this.mixer = new Mixer({ rate: sampleRate, now: () => currentTime }, post);
    this.port.onmessage = (e) => { try { this.mixer.onMessage(e.data); } catch (err) { this.report(err); } };
  }
  report(err) { this.port.postMessage({ t: 'err', m: String(err?.stack || err) }); }

  process(_inputs, outputs) {
    try { this.render(outputs[0]); } catch (err) { if (!this.failed) { this.failed = true; this.report(err); } }
    return true;
  }

  render(out) {
    const L = out[0].length, chans = Math.min(2, out.length);   // the node is made with two output channels
    const lr = this.mixer.render(L);
    for (let ch = 0; ch < chans; ch++) if (lr) out[ch].set(lr[ch]); else out[ch].fill(0);   // silent until the engine's module comes
  }
}
registerProcessor('kit', KitProcessor);
