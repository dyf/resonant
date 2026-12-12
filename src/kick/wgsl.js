/**
 * The two-head drums (kick, toms) on the GPU: the drum2 assembly (src/parts/drum2.js) compiled to WGSL, one
 * workgroup, and what the build tells the GPU host (runtime/src/gpu.cpp) of it: its parameter block's size, its
 * regions' sizes. The host lays each model out and drives it (runtime/src/gpu_voices.cpp).
 *
 * Bindings: 0 parameters (uniform), 1 state (read-write), 2 model floats, 3 model indices, 4 the tape (inside
 * mic, then the outside channel).
 */
import { emitWGSL, gpuLayout, wgslLayout, MMAX } from '../parts/assembly.js';
import { DRUM2, DRUM2_CAP } from '../parts/drum2.js';

export { MMAX };
export const KQ_WORDS = wgslLayout(DRUM2).words;
/** Where the batch's sample count sits in the parameter block (u32 word). */
export const KQ_N = wgslLayout(DRUM2).nWord;

/** WG threads (256 or 1024); each owns modes li, li + WG, ... and air mode li if there is one. */
export function genKickWGSL({ subgroups = false, WG = 256, kit = false } = {}) {
  if (!subgroups && !kit) WG = 256;   // the tree sum needs a slot per thread: keep it small alone
  return emitWGSL(DRUM2, { WG, subgroups });
}

/** What any kick or tom needs, in 4-byte words (a kit slot's regions), and how much of the state is read back. */
export const KICK_CAPACITY = (() => {
  const L = gpuLayout(DRUM2, { counts: DRUM2_CAP, arrays: {}, params: {} }, DRUM2_CAP);
  return { ...L.capacity, read: L.read };
})();

/** The two-head drum as a kind of modal kernel for the GPU host (runtime/src/gpu.cpp). */
export const DRUM2_KIND = {
  name: 'drum2', tapes: 2, words: KQ_WORDS, nWord: KQ_N, capacity: KICK_CAPACITY,
  wgsl: (o) => genKickWGSL(o),
};
