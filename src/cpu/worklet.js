/**
 * AudioWorklet processor (bundled separately and loaded from a string): plays the mix the mix worker
 * (src/cpu/mix-worker.js) wrote ahead into the shared ring (src/cpu/ring.js). No engine here: a block is a copy.
 *
 * From the page: ring {sab}. To the page: err {m}.
 */
import { ringOn, CTL, FRAMES } from './ring.js';

const MASK = FRAMES - 1;

class KitProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ring = null;
    this.port.onmessage = (e) => { if (e.data.t === 'ring') this.ring = ringOn(e.data.sab); };
  }

  process(_inputs, outputs) {
    try { this.play(outputs[0]); } catch (err) { if (!this.failed) { this.failed = true; this.port.postMessage({ t: 'err', m: String(err?.stack || err) }); } }
    return true;
  }

  play(out) {
    const L = out[0].length, chans = Math.min(2, out.length), r = this.ring;
    if (!r) { for (let ch = 0; ch < chans; ch++) out[ch].fill(0); return; }
    const { ctl } = r;
    if (!Atomics.load(ctl, CTL.started)) {   // frame 0 plays now
      r.t0[0] = currentTime;
      Atomics.store(ctl, CTL.started, 1);
    }
    const read = Atomics.load(ctl, CTL.read), written = Atomics.load(ctl, CTL.written);
    const n = Math.max(0, Math.min(L, (written - read) | 0));
    for (let ch = 0; ch < chans; ch++) {
      const src = ch ? r.right : r.left, o = out[ch];
      for (let i = 0; i < n; i++) o[i] = src[(read + i) & MASK];
      o.fill(0, n);
    }
    if (n < L && written) Atomics.add(ctl, CTL.unders, 1);   // the mix fell behind (before it first wrote: not yet)
    // on a block, written or not: frames keep their times
    Atomics.store(ctl, CTL.read, (read + L) | 0);
    Atomics.notify(ctl, CTL.read);
  }
}
registerProcessor('kit', KitProcessor);
