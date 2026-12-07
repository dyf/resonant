/**
 * The bass on the GPU: the bass assembly (src/parts/strings.js) compiled to WGSL, one workgroup, as a kind of
 * modal kernel for the GPU host (src/app/gpu.js). The host keeps each string's fret and writes its next tables
 * and plucking weights into the state (writeModal) before the batch whose events switch to them.
 */
import { emitWGSL, gpuLayout, gpuParams, gpuState, wgslLayout } from '../parts/assembly.js';
import { BASS, BASS_PARTS } from '../parts/strings.js';
import { bassAsm } from './engine.js';

export const BASS_CAP = { M: BASS.maxModes, e0: 0, e1: 0, e2: 0, e3: 0 };
const L = wgslLayout(BASS);
export const BASS_STATES = L.states;

export const bassLayout = (m) => {
  if (m.M > BASS.maxModes) throw new Error(`${m.M} modes: more than the bass kernel holds`);
  return gpuLayout(BASS, bassAsm(m), BASS_CAP);
};
export const bassRestState = (lay) => gpuState(lay);

/** The batch's parameters: the strings' current betas (the model keeps them), events [{ name, at, args }]. */
export function bassParams(m, lay, n, events = []) {
  const p = {};
  BASS_PARTS.forEach((s, i) => { p[`beta_${s}`] = m.betas[i]; });
  return gpuParams(lay, n, p, events);
}

export const BASS_KIND = {
  name: 'bass', tapes: 1, words: L.words, nWord: L.nWord,
  capacity: (() => { const g = gpuLayout(BASS, { counts: BASS_CAP, arrays: {}, params: {} }, BASS_CAP); return { ...g.capacity, read: g.read }; })(),
  wgsl: ({ subgroups, WG, kit }) => emitWGSL(BASS, { subgroups, WG: !subgroups && !kit ? 256 : WG }),
  layout: bassLayout,
  params: (K, n, events) => bassParams(K.model, K.lay, n, events),
};
