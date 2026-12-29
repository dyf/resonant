/**
 * The air between two plates that face each other, for instruments with `air` (the hi-hat).
 *
 * The layer is thin (millimetres) and as wide as the plates, so its pressure is the same all the way across and the air
 * moves along it. On the grid of the top plate's cells: the pressure in each cell (Pa over the room's), and the air's speed
 * through the faces between cells (m/s). Each step the pressure's slope drives the air, against its drag on the two walls
 * (12 viscosity / gap^2: in a narrow gap it hardly moves); then what flows in and how fast the gap closes squeeze each
 * cell's air. At the rim it goes out through a slit into the room's still air, losing the speed it had (a jet).
 *
 * The pressure pushes the plates apart: their thud as they shut, the spring that keeps a loosely shut pair rattling, the
 * drag on every shape that pumps it. And the air blown out at the rim is heard (runtime/src/ears.cpp).
 *
 * spec.air: gap (the field with the plates' distance at rest, in displacement units), unit (those units per millimetre), and
 * the parameters: cell (a cell's side, m), slit (the way out at the rim, m), force (a pascal's push on a plate, displacement
 * per step^2) and blow (the air that leaves by a metre a second through a cell's side a metre wide, as a displacement of
 * the whole plate a step).
 */
import { lit } from '../lang/geometry.js';
import { law, lawFn } from './laws.js';

export const AIR = {
  viscosity: 1.8e-5,   // Pa s
  density: 1.2,        // kg / m^3
  stiff: 1.42e5,       // Pa: density times the speed of sound squared
  least: 2e-5,         // m: no gap is taken narrower
  floor: -9e4,         // Pa: nor the pressure under a near vacuum
};

/** The air's laws for both kernels, with an instrument's own parameters. */
export function airLaws(S) {
  const n = (v) => lit(Number(v.toPrecision(9)));
  return {
    // the gap (m) at a cell: at rest, with the rod where it is, and how much further apart its plates have moved
    gap: lawFn('the gap', ['rest', 'rod', 'open'], `return max((rest + rod + open)*${n(1e-3 / S.unit)}, ${n(AIR.least)});`),
    // what stays the same through a batch: how much speed a pascal across a face gives in a step, between cells and out at
    // the rim; the jet's and the walls' drag; the air's spring; a step's flow and closing as a cell's
    batch: law('the air', { params: ['ah', S.cell, S.slit] }, `
  let aGo = $ah/(${n(AIR.density)}*$${S.cell}); let aRim = $ah/(${n(AIR.density)}*(0.5*$${S.cell} + $${S.slit})); let aJet = 0.5*$ah/(0.5*$${S.cell} + $${S.slit});
  let aDrag = $ah*${n(12 * AIR.viscosity / AIR.density)}; let aStiff = $ah*${n(AIR.stiff)}; let aCells = 1.0/$${S.cell}; let aRate = ${n(1e-3 / S.unit)}/$ah;`),
    // the air through a face between a cell (mk: 1 in the plate, the gap hk) and the next one (mn, hn), where the pressure
    // is dp higher: its speed, and the gap it goes through
    face: law('the air through a face', { args: ['mk', 'mn', 'hk', 'hn', 'dp', 'aGo', 'aRim', 'aJet', 'aDrag'], vars: ['speed', 'he'] }, `
  let both = mk*mn; var go = aRim; he = hn;
  if (mk > 0.0) { he = hk; } if (both > 0.0) { he = 0.5*(hk + hn); go = aGo; }
  speed = max(mk, mn)*(speed - dp*go)/(1.0 + aDrag/(he*he) + (1.0 - both)*aJet*abs(speed));`),
    // a cell's pressure, from what flows out of it and how fast it shuts
    press: law('the air\'s pressure', { args: ['p0', 'h', 'flow', 'shut', 'aStiff'] }, `
  let next = max(p0 - aStiff/h*(flow + shut), ${n(AIR.floor)});`),
  };
}

/** The C pieces (src/engine/c.js genC). */
export function cAir(spec, p) {
  if (!spec.air) return null;
  const S = spec.air, L = airLaws(S), q = (n) => `Q.${S[n]}`;
  // the top plate's part of a row (the plates stand side by side, H cells apart), in whole vectors
  const rows = (lo, hi, body) => `for (ix j = jA; j < jZ; j++) { ix lo = ${lo}, hi = ${hi}; if (hi <= lo) continue; KIT_PAD(lo, hi, H); KIT_ROW for (ix i = lo; i < hi; i++) { const ix k = j*G + i; ${body} } }`;
  const top = [`${p}LO[j]`, `${p}HI[j] > H ? ${p}HI[j] - H : 0u`];
  const gap = (at) => `${p}gapNow(F_${S.gap}[${at}], actZ, A[U + ${at}] - A[U + ${at} + H])`;
  const face = (v, flux, n) => `{ const float mn = ${p}M[${n}], hn = ${gap(n)}, dp = ${p}AP[${n}] - ${p}AP[k]; float speed = ${v}[k], he;
${L.face('c')}
        ${v}[k] = speed; ${flux}[k] = speed*he; }`;
  return {
    fns: L.gap('c', `${p}gapNow`),
    // AP: the pressure; AX, AY: the speed through each cell's right and lower face; FX, FY: the same times the gap there;
    // AF: the push on each cell of both plates; BL: what left at the rim; FL, FH: the rows' spans with their faces
    arrays: [...['AP', 'AX', 'AY', 'FX', 'FY', 'AF', 'BL'].map((n) => [`${p}${n}`, 'float', 'GM*GM']), [`${p}FL`, 'unsigned', 'GM'], [`${p}FH`, 'unsigned', 'GM']],
    reset: `
  for (ix i = 0; i < NN; i++) ${p}AP[i] = ${p}AX[i] = ${p}AY[i] = ${p}FX[i] = ${p}FY[i] = ${p}AF[i] = ${p}BL[i] = 0;
  for (ix j = 0; j < G; j++) {   /* a face belongs to the cell on its left, or above it */
    unsigned lo = (unsigned)G, hi = 0;
    for (ix r = j; r < j + 2u && r < G; r++) if (${p}HI[r] > ${p}LO[r]) { if (${p}LO[r] < lo) lo = ${p}LO[r]; if (${p}HI[r] - G/2u > hi) hi = (unsigned)(${p}HI[r] - G/2u); }
    ${p}FL[j] = hi ? lo - 1u : 0u; ${p}FH[j] = hi;
  }`,
    start: `
${L.batch('c')}`,
    // each step, from the plates as they are now: the air's speeds, then (they reach into the next band) its pressure
    pre: `
    { const ix H = G/2u;
      ${rows(`${p}FL[j]`, `${p}FH[j]`, `const float mk = ${p}M[k], hk = ${gap('k')};
        ${face(`${p}AX`, `${p}FX`, 'k + 1u')}
        ${face(`${p}AY`, `${p}FY`, 'k + G')}`)}
      SYNC();
      ${rows(...top, `const float shut = ((A[U + k] - A[V + k]) - (A[U + k + H] - A[V + k + H]) + actV)*aRate;
        const float flow = (${p}FX[k] - ${p}FX[k - 1u] + ${p}FY[k] - ${p}FY[k - G])*aCells, p0 = ${p}AP[k], h = ${gap('k')};
${L.press('c')}
        const float pr = ${p}M[k]*next;
        ${p}AP[k] = pr; ${p}AF[k] = ${q('force')}*pr; ${p}AF[k + H] = -${q('force')}*pr;`)}
      if (last) { ${rows(...top, `${p}BL[k] = ${q('blow')}*${p}M[k]*((1.0f - ${p}M[k + 1u])*${p}FX[k] - (1.0f - ${p}M[k - 1u])*${p}FX[k - 1u] + (1.0f - ${p}M[k + G])*${p}FY[k] - (1.0f - ${p}M[k - G])*${p}FY[k - G]);`)} }
    }`,
    flush: `
  for (ix i = NN*tid_/nt_; i < NN*(tid_ + 1u)/nt_; i++) { if (fabsf(${p}AP[i]) < 1e-20f) ${p}AP[i] = 0; if (fabsf(${p}AX[i]) < 1e-20f) ${p}AX[i] = 0; if (fabsf(${p}AY[i]) < 1e-20f) ${p}AY[i] = 0; }`,
  };
}
