/**
 * One clock for every voice. Whatever plays a voice (a key, a click, a MIDI note, a sequencer) places it on the
 * audio clock at its own time plus one output delay that every voice keeps, so a voice on the CPU and one on the
 * GPU sound together.
 *
 * The delay is what the slowest engine in use needs to stay ahead of playback: the GPU's look-ahead (which grows
 * when the worklet runs dry and creeps back after a while without), or, with no GPU voice, the CPU threads'.
 * GPU voices keep the delay's worth of audio computed ahead; CPU threads keep their own (smaller) lead.
 */
const GPU = { min: 0.04, song: 0.12, max: 0.15, up: 0.02, down: 0.005, calm: 8000 };   // s; calm in ms
export const CPU_DELAY = 0.015;   // s: comfortably more than a CPU thread's usual lead (~11 ms)

export class Clock {
  constructor(audio) { this.audio = audio; this.gpuAhead = this.least = GPU.min; this.lastUnder = 0; this.gpuVoices = 0; this.last = 0; }
  /** The output delay (s): the time from a gesture to its sound, the same for every voice. */
  get delay() { return this.gpuVoices ? this.gpuAhead : CPU_DELAY; }
  /** Audio time now (s). */
  get now() { return this.audio.now; }
  /**
   * When a gesture made now (or at performance-clock time ms) sounds, in audio time: never before the one made before
   * it, though the delay has shrunk since (a click's release would come before its note, which was then never played).
   */
  at(ms) {
    const a = this.audio;
    if (!a.ready) return null;
    let t = a.now;
    if (ms != null) { const ts = a.ctx?.getOutputTimestamp?.(); if (ts?.performanceTime) t = ts.contextTime + (ms - ts.performanceTime) / 1000; }
    return this.last = Math.max(this.last, t + this.delay);
  }
  /** A song is playing (on), or over: the GPU voices keep further ahead, as a whole band at once makes them uneven. */
  song(on) { this.least = on ? GPU.song : GPU.min; this.gpuAhead = Math.max(this.gpuAhead, this.least); }
  /** A GPU voice ran dry in the worklet: compute further ahead. */
  under(now = performance.now()) { this.gpuAhead = Math.min(GPU.max, this.gpuAhead + GPU.up); this.lastUnder = now; }
  /** Once a frame: creep back after a calm while; count the GPU voices (their look-ahead sets the delay). */
  frame(now, voices) {
    if (now - this.lastUnder > GPU.calm && this.gpuAhead > this.least) { this.gpuAhead = Math.max(this.least, this.gpuAhead - GPU.down); this.lastUnder = now; }
    let n = 0; for (const v of voices) if (v.backend === 'gpu') n++;
    this.gpuVoices = n;
  }
}

/**
 * Where a voice runs. choice: 'gpu', 'cpu' or 'auto'; auto puts each instrument where it runs best
 * (spec.prefer, else the GPU): the plates on the GPU, where they get big grids; the heads and strings on CPU
 * threads, which play them at several times real time, while the CPU has room for them (cpuRoom(spec), when
 * given), else the GPU. Without WebGPU, everything on the CPU; what has no GPU engine (spec.cpuOnly: the snare), always.
 */
export function placeVoice(spec, choice, hasGpu, cpuRoom = null) {
  if (!hasGpu || spec.cpuOnly) return 'cpu';
  if (choice !== 'auto') return choice;
  const want = spec.prefer ?? 'gpu';
  return want === 'cpu' && cpuRoom && !cpuRoom(spec) ? 'gpu' : want;
}
