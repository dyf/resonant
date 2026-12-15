/**
 * One clock for every voice. Whatever plays a voice (a key, a click, a MIDI note, a sequencer) places it on the
 * audio clock at its own time plus one output delay that every voice keeps, so a voice on the CPU and one on the
 * GPU sound together.
 *
 * The delay is what the slowest engine in use needs to stay ahead of playback. The mix worker (src/cpu/mix-worker.js)
 * makes the whole mix its lead ahead of playback (which grows when the worklet runs dry), so every voice needs that
 * and a little more for its message to arrive; a GPU voice's samples must be in the mix before the mix gets to them,
 * so with GPU voices the GPU's look-ahead (which grows when a ring runs dry and creeps back after a while without)
 * comes on top. GPU voices keep the delay's worth of audio computed ahead.
 */
const GPU = { min: 0.04, max: 0.15, up: 0.02, down: 0.005, calm: 8000 };   // s; calm in ms
export const CPU_DELAY = 0.005;   // s: past the mix's lead, for a message to reach the mix worker

export class Clock {
  constructor(audio) { this.audio = audio; this.gpuAhead = GPU.min; this.lastUnder = 0; this.gpuVoices = 0; }
  /** The mix worker's lead (s). */
  get mixLead() { return (this.audio.mix?.ahead ?? 512) / this.audio.sampleRate; }
  /** The output delay (s): the time from a gesture to its sound, the same for every voice. */
  get delay() { return this.mixLead + (this.gpuVoices ? this.gpuAhead : CPU_DELAY); }
  /** Audio time now (s). */
  get now() { return this.audio.now; }
  /** When a gesture made now (or at performance-clock time ms) sounds, in audio time. */
  at(ms) {
    const a = this.audio;
    if (!a.ready) return null;
    let t = a.now;
    if (ms != null) { const ts = a.ctx?.getOutputTimestamp?.(); if (ts?.performanceTime) t = ts.contextTime + (ms - ts.performanceTime) / 1000; }
    return t + this.delay;
  }
  /** A GPU voice's ring ran dry in the mix: compute further ahead. */
  under(now = performance.now()) { this.gpuAhead = Math.min(GPU.max, this.gpuAhead + GPU.up); this.lastUnder = now; }
  /** Once a frame: creep back after a calm while; count the GPU voices (their look-ahead sets the delay). */
  frame(now, voices) {
    if (now - this.lastUnder > GPU.calm && this.gpuAhead > GPU.min) { this.gpuAhead = Math.max(GPU.min, this.gpuAhead - GPU.down); this.lastUnder = now; }
    let n = 0; for (const v of voices) if (v.backend === 'gpu') n++;
    this.gpuVoices = n;
  }
}

/**
 * Where a voice runs. choice: 'gpu', 'cpu' or 'auto'; auto puts each instrument where it runs best
 * (spec.prefer, else the GPU): the plates on the GPU, where they get big grids; the heads and strings on CPU
 * threads, which play them at several times real time, while the CPU has room for them (cpuRoom(spec), when
 * given), else the GPU. Without WebGPU, everything on the CPU.
 */
export function placeVoice(spec, choice, hasGpu, cpuRoom = null) {
  if (!hasGpu) return 'cpu';
  if (choice !== 'auto') return choice;
  const want = spec.prefer ?? 'gpu';
  return want === 'cpu' && cpuRoom && !cpuRoom(spec) ? 'gpu' : want;
}
