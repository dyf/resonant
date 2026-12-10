/**
 * String instruments on the GPU: their assemblies (src/parts/strings.js) compiled to WGSL, one workgroup each, as
 * kinds of modal kernel for the GPU host (src/core/gpu.js). The host keeps each string's fret and writes its next
 * tables and plucking weights into the state (writeModal) before the batch whose events switch to them.
 */
import { emitWGSL, gpuLayout, gpuParams, gpuState, wgslLayout } from '../parts/assembly.js';
import { BASS, GUITAR } from '../parts/strings.js';
import { stringAsm, assemblyFor } from './engine.js';

function stringKind(a) {
  const cap = { M: a.maxModes, ...Object.fromEntries(a.parts.map((_, i) => [`e${i}`, 0])) }, L = wgslLayout(a);
  const layout = (m) => {
    if (m.M > a.maxModes) throw new Error(`${m.M} modes: more than the ${a.id} kernel holds`);
    return gpuLayout(a, stringAsm(m), cap);
  };
  /** The batch's parameters: the strings' current betas (the model keeps them), events [{ name, at, args }]. */
  const params = (m, lay, n, events = []) => {
    const p = {};
    a.parts.forEach((s, i) => { p[`beta_${s}`] = m.betas[i]; });
    return gpuParams(lay, n, p, events);
  };
  return {
    name: a.id, tapes: 1, words: L.words, nWord: L.nWord, states: L.states,
    capacity: (() => { const g = gpuLayout(a, { counts: cap, arrays: {}, params: {} }, cap); return { ...g.capacity, read: g.read }; })(),
    wgsl: ({ subgroups, WG, kit }) => emitWGSL(a, { subgroups, WG: !subgroups && !kit ? 256 : WG }),
    layout, batch: params,
    params: (K, n, events) => params(K.model, K.lay, n, events),
  };
}

export const BASS_KIND = stringKind(BASS);
export const GUITAR_KIND = stringKind(GUITAR);
export const kindFor = (m) => ({ bass: BASS_KIND, guitar: GUITAR_KIND })[assemblyFor(m).id];
export const stringLayout = (m) => kindFor(m).layout(m);
export const stringRestState = (lay) => gpuState(lay);
// the bass's names for them
export const bassLayout = stringLayout, bassRestState = stringRestState;
