/**
 * The two-head drum (kick, toms) as an assembly: a batter head and a resonant head (modal parts), the air in the
 * shell between them, the room outside, a beater or stick on the batter, tension modulation on both heads, and
 * three mics (inside; close over the batter; far in front). kickModel (src/kick/model.js) gives its numbers.
 */
import { assemble } from './assembly.js';
import { volumeVelocity, room, shellAir, contact, closeMic, farMic, tensionModulation, CHUNK, NC_MAX, NCH_MAX, NNZ_MAX } from './components.js';
import { MMAX } from './assembly.js';

export const DRUM2 = assemble({
  id: 'drum2',
  parts: ['batter', 'reso'],
  components: [
    volumeVelocity(['batter', 'reso']),
    room(['batter', 'reso']),
    shellAir(),
    contact({ part: 'batter' }),
    closeMic({ part: 'batter' }),
    tensionModulation({ batter: 'betaB', reso: 'betaR' }),
    farMic({ near: 'batter', far: 'reso' }),
  ],
  outputs: ['inside', 'front'],
  out: 'let out_inside = pin; let out_front = front + gTop*top;',
});

export const DLEN_MAX = 256;
/** The largest model a GPU slot is laid out for. */
export const DRUM2_CAP = { M: MMAX, e0: MMAX, e1: MMAX, NC: NC_MAX, NCH: NCH_MAX, nnz: NNZ_MAX, DLEN: DLEN_MAX };

/**
 * A kickModel as the assembly's model: its arrays (the air coupling also by columns and in chunks, for the GPU),
 * counts, the parameters it fixes, the state it starts in (at rest, the beater on the pedal).
 */
export function drum2Model(m) {
  const { M, NC } = m, nnz = m.val.length;
  // the coupling by columns (mode i: which air modes push it, and how much)
  const colPtr = new Uint32Array(M + 1), rowT = new Uint32Array(nnz), valT = new Float32Array(nnz);
  for (let o = 0; o < nnz; o++) colPtr[m.col[o] + 1]++;
  for (let i = 0; i < M; i++) colPtr[i + 1] += colPtr[i];
  const fill = colPtr.slice(0, M);
  for (let k = 0; k < NC; k++) for (let o = m.rowPtr[k]; o < m.rowPtr[k + 1]; o++) { const j = fill[m.col[o]]++; rowT[j] = k; valT[j] = m.val[o]; }
  // each row in chunks of CHUNK entries (a subgroup sums one)
  const chStart = [], chLen = [], rowCh = new Uint32Array(NC + 1);
  for (let k = 0; k < NC; k++) {
    rowCh[k] = chStart.length;
    for (let o = m.rowPtr[k]; o < m.rowPtr[k + 1]; o += CHUNK) { chStart.push(o); chLen.push(Math.min(CHUNK, m.rowPtr[k + 1] - o)); }
  }
  rowCh[NC] = chStart.length;
  const DLEN = Math.max(1, m.front.delay), h = m.h, R = m.room;
  const zeros = (n) => new Float32Array(n);
  const TOP = m.TOP ?? zeros(M);
  return {
    counts: { M, e0: m.Mb, e1: M, NC, NCH: chStart.length, nnz, DLEN },
    arrays: {
      K1: m.K1, K2: m.K2, UD: m.UD, UDH: m.UDH, LAM: m.LAM, VOL: m.VOL, KIN: m.KIN, TOP, KINn: m.KIN, TOPn: TOP,
      u: zeros(M), up: zeros(M), CW: m.CW, B1: m.B1, B2: m.B2, CUDH: m.CUDH, OUT: m.OUT, val: m.val, valT,
      rowPtr: Uint32Array.from(m.rowPtr), col: Uint32Array.from(m.col), colPtr, rowT,
      chStart: Uint32Array.from(chStart), chLen: Uint32Array.from(chLen), rowCh,
      q: zeros(NC), qp: zeros(NC), z: zeros(NC), dbuf: zeros(DLEN),
    },
    params: { h, betaB: m.betaB * h * h, betaR: m.betaR * h * h, eps: 1e-12, Mm: R.Mm, Rm: R.Rm, Mf: R.Mf, Rf: R.Rf, Cf: R.Cf,
      mb: m.beaterMass ?? 0.06, gFront: m.front.gain, gTop: 0 },
    init: { r_batter: Math.sqrt(2e-12), r_reso: Math.sqrt(2e-12), zb: -0.02 },
    limits: { M: M <= MMAX, NC: NC <= NC_MAX, NCH: chStart.length <= NCH_MAX, nnz: nnz <= NNZ_MAX, DLEN: DLEN <= DLEN_MAX },
  };
}

/** The per-batch parameters: the beater's contact law, the outside mics' gains (front: 1 as the model says). */
export const drum2Params = (m, beater, outside = { front: 1, top: 0 }) =>
  ({ Kb: beater.K, pb: beater.p, lb: beater.lam, gFront: m.front.gain * outside.front, gTop: outside.top });

/** The states that carry over when a drum is retuned (the rest restart): all of them. */
export const DRUM2_CARRY = ['r_batter', 'r_reso', 'UMm', 'UMf0', 'UMf1', 'Qf0', 'Qf1', 'zb', 'vb', 'hold', 'dprev', 'UnPrev', 'UfPrev', 'wm1', 'wm2', 'Fc'];
