/**
 * Auto's grid sizes: how finely each plate runs, from the room the CPU's threads and the GPU have.
 *
 * A plate's grid sets the plate it plays, not only its detail: the stiffness is per cell, so a coarser grid is a
 * smaller, stiffer plate with fewer and higher partials. On the CPU's default grids the hi-hat (32) has lost its
 * tones under 1 kHz and is 10 dB quiet against the fine grid the offline renders play (88), and the ride (28) is
 * 5 dB loud; 40 brings the hi-hat's 500 Hz back (docs/native.md, "Auto's grid sizes"). So each plate has a
 * ladder of sizes on each backend, and the page plays the finest the machine keeps up with:
 *
 *   CPU  a plate starts on the coarsest rung (its default). Once it has played on its grid for a while, a quiet
 *        moment (asleep: the rebuild cuts nothing off) takes it a rung up if its busiest load so far, grown with
 *        the cells (the square of the size), still fits well in its share of its thread, and the threads together
 *        have room. Without a thread of its own pool (the audio thread) it stays where it is.
 *   GPU  a plate starts on the finest rung (its default).
 *   Either, overloaded (the CPU's threads, or the GPU's batches taking longer than the sound they make, for a
 *        few seconds): the busiest plate goes a rung down, and stays at most there until the engine choice
 *        changes, so it never goes back and forth. Only a plate on its coarsest rung moves to the GPU (Auto).
 *
 * A size chosen with the grid slider is the piece's own: Auto leaves that backend's size to it.
 */
export const LADDERS = {
  cymbal: { cpu: [28, 36, 44], gpu: [36, 48, 64] },
  hihat: { cpu: [32, 40, 48], gpu: [48, 64, 88] },
};
/**
 * Going up: the projected busiest load at most this share of a thread, after this many seconds on the grid. (The
 * hi-hat on a Ryzen 9 9900X's thread: 0.46 at its busiest on 32, so 0.72 on 40 and 1.04 on 48: it plays 40. Over
 * 0.9 for a few seconds, the overload check takes it back down.)
 */
export const UP = { share: 0.75, seconds: 2 };
/** The GPU is overloaded when its batches take this much of their sound's time, for this many seconds running. */
export const GPU_OVER = { load: 0.95, seconds: 3 };

export class Grids {
  constructor() { this.reset(); }
  /** Every plate back to its defaults (the engine choice changed). */
  reset() {
    this.rung = new Map();      // `${piece}:${backend}` -> index in the ladder
    this.cap = new Map();       // `${piece}:${backend}` -> highest rung allowed (after a step down)
    this.seen = new Map();      // piece -> { G, peak, seconds }: the CPU voice's busiest load on its grid
    this.gpuMax = 0; this.gpuStrikes = 0;
  }
  ladder(spec, backend) { return LADDERS[spec.id]?.[backend] ?? null; }
  index(piece, spec, backend) {
    const l = this.ladder(spec, backend);
    if (!l) return -1;
    return this.rung.get(`${piece}:${backend}`) ?? (backend === 'gpu' ? l.length - 1 : 0);
  }
  /** The grid sizes Auto chooses for a piece ({ cpu, gpu }, each only where it has a ladder), under its own. */
  sizes(piece, spec, own = {}) {
    const out = {};
    for (const b of ['cpu', 'gpu']) {
      const l = this.ladder(spec, b);
      if (l && own[b] == null) out[b] = l[this.index(piece, spec, b)];
    }
    return out;
  }

  /** A CPU voice's load report while it plays on its grid (G): its busiest so far. */
  sample(piece, G, load) {
    if (!Number.isFinite(load)) return;
    let s = this.seen.get(piece);
    if (!s || s.G !== G) this.seen.set(piece, (s = { G, peak: 0, seconds: 0, fresh: false }));
    s.peak = Math.max(s.peak, load); s.fresh = true;
  }
  /** A GPU batch's load (wall time over the sound's time). */
  gpuSample(load) { if (Number.isFinite(load)) this.gpuMax = Math.max(this.gpuMax, load); }

  /** One rung down (overloaded): true if there was one. */
  down(piece, spec, backend) {
    const i = this.index(piece, spec, backend);
    if (i <= 0) return false;
    const k = `${piece}:${backend}`;
    this.rung.set(k, i - 1); this.cap.set(k, i - 1); this.seen.delete(piece);
    return true;
  }
  /**
   * One rung up if the CPU has room for it. v: { piece, spec, G, asleep, own (the piece's own sizes), share (of
   * its thread: 1 alone, 1/n shared, 0 in the audio thread) }; others: what the other CPU voices use, cap: what
   * the threads may use together. True if it went up (the caller rebuilds it).
   */
  up(v, others, cap) {
    const { piece, spec, G } = v, l = this.ladder(spec, 'cpu'), s = this.seen.get(piece);
    if (!l || v.own?.cpu != null || !v.asleep || !(v.share > 0) || !s || s.G !== G || s.seconds < UP.seconds) return false;
    const k = `${piece}:cpu`, i = this.index(piece, spec, 'cpu');
    if (i + 1 >= l.length || l[i] !== G || i + 1 > (this.cap.get(k) ?? Infinity)) return false;
    const next = s.peak * (l[i + 1] / G) ** 2;
    if (next > UP.share * v.share || others + next > cap) return false;
    this.rung.set(k, i + 1); this.seen.delete(piece);
    return true;
  }
  /** Once a second: count the seconds each CPU voice played on its grid; true when the GPU has been overloaded long enough. */
  second() {
    for (const s of this.seen.values()) { if (s.fresh) s.seconds++; s.fresh = false; }
    this.gpuStrikes = this.gpuMax > GPU_OVER.load ? this.gpuStrikes + 1 : 0;
    this.gpuMax = 0;
    if (this.gpuStrikes < GPU_OVER.seconds) return false;
    this.gpuStrikes = 0;
    return true;
  }
  /** Of the GPU voices ([{ piece, spec, G, own }]), the one to step down: the finest that has a rung below. */
  gpuToStep(vs) {
    let best = null;
    for (const v of vs) if (v.own?.gpu == null && this.index(v.piece, v.spec, 'gpu') > 0 && (!best || v.G > best.G)) best = v;
    return best;
  }
}
