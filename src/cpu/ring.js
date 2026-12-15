/**
 * The sound's ring between the mix worker (src/cpu/mix-worker.js), which writes the mix ahead of playback, and the
 * audio worklet (src/cpu/worklet.js), which plays it: shared memory, so neither waits on a message (docs/native.md,
 * step 11). The page makes it (makeRing) and gives it to both.
 *
 * Frames are counted from the first the worklet played. Frame k plays at audio time t0 + k / rate (the worklet sets
 * t0 when it first plays): the worklet's read count always moves on a block, whether or not the mix had written it,
 * so the mix's frames never drift from the audio clock; a mix that fell behind skips to where playback is.
 */
export const FRAMES = 16384;   // a power of two: the most the mix may be ahead
export const CTL = { read: 0, written: 1, unders: 2, started: 3 };

/** { sab, ctl (Int32Array: CTL), t0 (Float64Array [1]), left, right (Float32Array: FRAMES each) } over one buffer. */
export function ringOn(sab) {
  return {
    sab,
    ctl: new Int32Array(sab, 0, 4),
    t0: new Float64Array(sab, 16, 1),
    left: new Float32Array(sab, 32, FRAMES),
    right: new Float32Array(sab, 32 + 4 * FRAMES, FRAMES),
  };
}
export const makeRing = () => ringOn(new SharedArrayBuffer(32 + 8 * FRAMES));
/** Frames written and not yet played (negative: the mix is behind). */
export const lead = (ctl) => (Atomics.load(ctl, CTL.written) - Atomics.load(ctl, CTL.read)) | 0;
