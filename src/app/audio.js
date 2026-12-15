/**
 * Audio output (docs/native.md, step 11): the mix worker (src/cpu/mix-worker.js) runs the band's mix on threads and
 * writes it ahead into a shared ring (src/cpu/ring.js); one AudioWorklet (src/cpu/worklet.js) plays the ring. Needs
 * a cross-origin isolated page (SharedArrayBuffer). post() and onMessage talk to the mix worker.
 */
import { makeRing } from '../cpu/ring.js';

/** The mix's threads: the cores less two (the page, the audio thread), at least one, at most twelve; #threads=n says. */
export function mixThreads() {
  const asked = /[#?&]threads=(\d+)/.exec(globalThis.location?.href ?? '')?.[1];
  if (asked) return Math.max(1, Math.min(16, Number(asked)));
  return Math.max(1, Math.min(12, (globalThis.navigator?.hardwareConcurrency ?? 4) - 2));
}

/**
 * A mix worker (src/cpu/mix-worker.js; its source, engine-mix.mjs's text) on `threads` threads, started: with sab, it
 * plays into that ring; without, it waits to be told what to mix (the benchmark). Null where the page has no shared
 * memory (not cross-origin isolated).
 */
export function startMix(workerSrc, engineSrc, { rate = 48000, threads = mixThreads(), sab = null } = {}) {
  if (!globalThis.crossOriginIsolated) return null;
  const w = new Worker(URL.createObjectURL(new Blob([workerSrc], { type: 'application/javascript' })), { type: 'module', name: 'mix' });
  w.postMessage({ t: 'init', src: engineSrc, rate, threads, sab });
  return w;
}

export class AudioOut {
  /** workletSource, mixWorker: bundled source; mixEngine: engine-mix.mjs's text; onMessage: the mix worker's. */
  constructor({ workletSource, mixWorker, mixEngine, onMessage }) {
    Object.assign(this, { src: workletSource, mixWorker, mixEngine, onMessage });
    this.ctx = null; this.node = null; this.worker = null; this.ready = false; this.starting = null;
    this.threads = mixThreads();
    this.mix = { load: 0, ahead: 512, threads: this.threads };   // what the mix worker last said of itself
  }
  get sampleRate() { return this.ctx ? this.ctx.sampleRate : 48000; }
  get now() { return this.ctx ? this.ctx.currentTime : 0; }

  /** Start on a user gesture. Resolves once the worklet and the mix worker are running (or rejects with a readable message). */
  start() {
    if (this.ctx) { if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {}); return this.starting; }
    this.starting = (async () => {
      if (!globalThis.crossOriginIsolated) throw new Error('the page is not cross-origin isolated: no shared memory for the mix');
      this.ctx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
      this.ctx.resume().catch(() => {});
      await this.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([this.src], { type: 'application/javascript' })));
      const ring = makeRing();
      this.worker = startMix(this.mixWorker, this.mixEngine, { rate: this.ctx.sampleRate, threads: this.threads, sab: ring.sab });
      this.worker.onmessage = (e) => {
        const d = e.data;
        if (d.t === 'load') this.mix = { load: d.load, ahead: d.ahead, threads: d.threads };
        else if (d.t === 'ready') this.mix = { ...this.mix, threads: d.threads };
        this.onMessage(d);
      };
      this.worker.onerror = (e) => this.onMessage({ t: 'err', m: e.message ?? 'the mix worker failed' });
      this.node = new AudioWorkletNode(this.ctx, 'kit', { numberOfInputs: 0, outputChannelCount: [2] });
      this.node.port.onmessage = (e) => this.onMessage(e.data);
      this.node.port.postMessage({ t: 'ring', sab: ring.sab });
      this.node.connect(this.ctx.destination);
      this.ready = true;
    })();
    return this.starting;
  }
  /** A message for the mix worker. */
  post(msg, transfer) { if (this.worker) this.worker.postMessage(msg, transfer ?? []); }
}
