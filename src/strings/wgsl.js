/**
 * String instruments on the GPU: their assemblies (src/parts/strings.js) compiled to WGSL, one workgroup each, as
 * kinds of modal kernel for the GPU host (runtime/src/gpu.cpp), with what the build tells the host of each: its
 * parameter block's size, its regions' sizes. The host lays each model out and drives it, keeping each string's
 * fret (runtime/src/gpu_voices.cpp).
 */
import { emitWGSL, gpuLayout, wgslLayout } from '../parts/assembly.js';
import { BASS, GUITAR } from '../parts/strings.js';

function stringKind(a) {
  const cap = { M: a.maxModes, ...Object.fromEntries(a.parts.map((_, i) => [`e${i}`, 0])) }, L = wgslLayout(a);
  return {
    name: a.id, tapes: 1, words: L.words, nWord: L.nWord,
    capacity: (() => { const g = gpuLayout(a, { counts: cap, arrays: {}, params: {} }, cap); return { ...g.capacity, read: g.read }; })(),
    wgsl: ({ subgroups, WG, kit }) => emitWGSL(a, { subgroups, WG: !subgroups && !kit ? 256 : WG }),
  };
}

export const BASS_KIND = stringKind(BASS);
export const GUITAR_KIND = stringKind(GUITAR);
