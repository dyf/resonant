/**
 * Audio output: one AudioWorklet that either plays samples from the GPU engine
 * or runs the CPU engine itself (see src/cpu/worklet.js).
 */
export class AudioOut {
  constructor({ workletSource, wasm, onMessage }) {
    this.src = workletSource; this.wasm = wasm; this.onMessage = onMessage;
    this.ctx = null; this.node = null; this.ready = false; this.starting = null;
  }
  get sampleRate() { return this.ctx ? this.ctx.sampleRate : 48000; }
  get now() { return this.ctx ? this.ctx.currentTime : 0; }

  /** Start on a user gesture. Resolves once the worklet is running (or rejects with a readable message). */
  start() {
    if (this.ctx) { if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {}); return this.starting; }
    this.starting = (async () => {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
      this.ctx.resume().catch(() => {});
      try {
        await this.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([this.src], { type: 'application/javascript' })));
      } catch {
        // some sandboxed frames refuse blob: modules; a data: URL works there
        await this.ctx.audioWorklet.addModule('data:application/javascript;charset=utf-8,' + encodeURIComponent(this.src));
      }
      this.node = new AudioWorkletNode(this.ctx, 'kit', { numberOfInputs: 0, outputChannelCount: [2] });
      this.node.connect(this.ctx.destination);
      this.node.port.onmessage = (e) => this.onMessage(e.data);
      this.post({ t: 'wasm', bytes: this.wasm });
      this.ready = true;
    })();
    return this.starting;
  }
  post(msg, transfer) { if (this.node) this.node.port.postMessage(msg, transfer ?? []); }
}
