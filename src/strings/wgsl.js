/**
 * String instruments on the GPU: their assemblies (src/parts/strings.js) compiled to WGSL, one workgroup each, as
 * kinds of modal kernel for the GPU host (runtime/src/gpu.cpp), with what the build tells the host of each: its
 * parameter block's size, its regions' sizes. The host lays each model out and drives it, keeping each string's
 * fret (runtime/src/gpu_voices.cpp).
 */
import { emitWGSL, gpuLayout, wgslLayout } from '../parts/assembly.js';
import { BASS, GUITAR } from '../parts/strings.js';
import { BASS_DEFAULTS, GUITAR_DEFAULTS } from './model.js';

/** The most a string kernel holds: its modes, the frets' shapes (256 modes a string) and the frets. */
export const stringCap = (a, reach) => ({ ...Object.fromEntries(a.counts.map((n) => [n, 0])), M: a.maxModes, ZS: 256 * reach, NF: 24 });

function stringKind(a, reach) {
  const cap = stringCap(a, reach), L = wgslLayout(a);
  return {
    name: a.id, tapes: 1, words: L.words, nWord: L.nWord,
    capacity: (() => { const g = gpuLayout(a, { counts: cap, arrays: {}, params: {} }, cap); return { ...g.capacity, read: g.read }; })(),
    wgsl: ({ subgroups, WG, kit }) => emitWGSL(a, { subgroups, WG: !subgroups && !kit ? 256 : WG }),
  };
}

export const BASS_KIND = stringKind(BASS, BASS_DEFAULTS.reach);
export const GUITAR_KIND = stringKind(GUITAR, GUITAR_DEFAULTS.reach);
