/**
 * The two-head drums (kick, toms) on the GPU: the drum2 assembly (src/parts/drum2.js) compiled to WGSL, one
 * workgroup, and what the app needs to drive it: the layout of a kickModel in its buffers, the parameter block
 * of a batch, fresh and carried-over states.
 *
 * Bindings: 0 parameters (uniform), 1 state (read-write), 2 model floats, 3 model indices, 4 the tape (inside
 * mic, then the outside channel).
 */
import { emitWGSL, gpuLayout, gpuParams, gpuState, wgslLayout, MMAX } from '../parts/assembly.js';
import { DRUM2, DRUM2_CAP, DRUM2_CARRY, drum2Model, drum2Params } from '../parts/drum2.js';

export { MMAX };
export const KQ_WORDS = wgslLayout(DRUM2).words;
/** Where the batch's sample count sits in the parameter block (u32 word). */
export const KQ_N = wgslLayout(DRUM2).nWord;
/** State scalars (f32 slots at the start of the state buffer). */
export const KS = wgslLayout(DRUM2).states;

/** WG threads (256 or 1024); each owns modes li, li + WG, ... and air mode li if there is one. */
export function genKickWGSL({ subgroups = false, WG = 256, kit = false } = {}) {
  if (!subgroups && !kit) WG = 256;   // the tree sum needs a slot per thread: keep it small alone
  return emitWGSL(DRUM2, { WG, subgroups });
}

/** Lay a kickModel out for the kernel (off: word offsets by array name, plus the app's older names). */
export function kickLayout(m) {
  const lim = drum2Model(m);
  const bad = Object.entries(lim.limits).filter(([, ok]) => !ok).map(([k]) => k);
  if (bad.length) throw new Error(`${m.M} modes, ${m.NC} air modes, ${m.val.length} couplings: more than the GPU kernel holds (${bad.join(', ')})`);
  const lay = gpuLayout(DRUM2, lim, DRUM2_CAP);
  Object.assign(lay.off, { ou: lay.off.u, oup: lay.off.up, okinN: lay.off.KINn, otopN: lay.off.TOPn });
  lay.kick = m;
  return lay;
}

/** What any kick or tom needs, in 4-byte words (a kit slot's regions), and how much of the state is read back. */
export const KICK_CAPACITY = (() => {
  const L = gpuLayout(DRUM2, { counts: DRUM2_CAP, arrays: {}, params: {} }, DRUM2_CAP);
  return { ...L.capacity, read: L.read };
})();

/** The parameter block for one batch of n samples (stroke at sample sAt, release at rAt: -1 for none). */
export function kickParams(m, lay, n, events = [], { beater, outside = { front: 1, top: 0 } } = {}) {
  return gpuParams(lay, n, drum2Params(m, beater, outside), events);
}
/** A batch's stroke and release, given as sample offsets (sAt, rAt), as the kernel's events. */
export function kickEvents({ sAt = -1, sV = 0, sHold = 0, rAt = -1, land = false } = {}) {
  const ev = [];
  if (sAt >= 0) ev.push({ name: 'stroke', at: sAt, args: { sV, sHold, land: land ? 1 : 0 } });
  if (rAt >= 0) ev.push({ name: 'release', at: rAt });
  return ev.sort((a, b) => a.at - b.at);
}

/** A fresh state: everything at rest, the beater on the pedal, r at its floor. */
export const kickRestState = (lay) => gpuState(lay);

/**
 * A state for a new model from the last one (by mode identity), as KickEngine.setModel keeps the motion:
 * same modes keep their displacement, the air modes theirs if there are as many, the scalars carry over.
 */
export function kickMoveState(oldM, oldLay, old, m, lay) {
  const s = gpuState(lay), o = lay.off, p = oldLay.off;
  for (const k of DRUM2_CARRY) s[KS[k]] = old[KS[k]];
  const at = new Map(oldM.ids.map((id, i) => [id, i]));
  m.ids.forEach((id, i) => {
    const j = at.get(id); if (j === undefined) return;
    s[o.u + i] = old[p.u + j]; s[o.up + i] = old[p.up + j];
  });
  if (oldM.NC === m.NC) for (let k = 0; k < m.NC; k++) { s[o.q + k] = old[p.q + k]; s[o.qp + k] = old[p.qp + k]; }
  // the close mic's last readings, through the new model's weights
  let a = 0, b = 0;
  for (let i = 0; i < m.M; i++) { const w = s[o.TOP + i]; a += w * s[o.u + i]; b += w * s[o.up + i]; }
  s[KS.wm1] = a; s[KS.wm2] = b;
  return s;
}

/** The two-head drum as a kind of modal kernel for the GPU host (src/core/gpu.js). */
export const DRUM2_KIND = {
  name: 'drum2', tapes: 2, words: KQ_WORDS, nWord: KQ_N, capacity: KICK_CAPACITY,
  wgsl: (o) => genKickWGSL(o), layout: kickLayout,
  params: (K, n, events, how) => kickParams(K.model, K.lay, n, events, how),   // how: { beater, outside }
};
