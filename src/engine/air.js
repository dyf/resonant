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
export const AIR = {
  viscosity: 1.8e-5,   // Pa s
  density: 1.2,        // kg / m^3
  stiff: 1.42e5,       // Pa: density times the speed of sound squared
  least: 2e-5,         // m: no gap is taken narrower
  floor: -9e4,         // Pa: nor the pressure under a near vacuum
};

const f = (v) => `${Number(v.toPrecision(9))}${/[.e]/.test(`${Number(v.toPrecision(9))}`) ? '' : '.'}f`;

/** The C pieces (src/engine/c.js genC). */
export function cAir(spec, p) {
  if (!spec.air) return null;
  const S = spec.air, um = f(1e-3 / S.unit), q = (n) => `Q.${S[n]}`;
  // the top plate's part of a row (the plates stand side by side, H cells apart), in whole vectors
  const rows = (lo, hi, body) => `for (ix j = jA; j < jZ; j++) { ix lo = ${lo}, hi = ${hi}; if (hi <= lo) continue; KIT_PAD(lo, hi, H); KIT_ROW for (ix i = lo; i < hi; i++) { const ix k = j*G + i; ${body} } }`;
  const top = [`${p}LO[j]`, `${p}HI[j] > H ? ${p}HI[j] - H : 0u`];
  const gap = (at) => `fmaxf((F_${S.gap}[${at}] + actZ + A[U + ${at}] - A[U + ${at} + H])*${um}, ${f(AIR.least)})`;
  const face = (v, flux, n) => `{ const float mn = ${p}M[${n}], in = mk*mn, any = fmaxf(mk, mn), hn = ${gap(n)};
        const float he = in > 0 ? 0.5f*(hk + hn) : mk > 0 ? hk : hn, was = ${v}[k];
        const float now = any*(was - (${p}AP[${n}] - ${p}AP[k])*(in > 0 ? aGo : aRim))/(1.0f + aDrag/(he*he) + (1.0f - in)*aJet*fabsf(was));
        ${v}[k] = now; ${flux}[k] = now*he; }`;
  return {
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
  const float aGo = Q.ah/(${f(AIR.density)}*${q('cell')}), aRim = Q.ah/(${f(AIR.density)}*(0.5f*${q('cell')} + ${q('slit')})), aJet = 0.5f*Q.ah/(0.5f*${q('cell')} + ${q('slit')});
  const float aDrag = Q.ah*${f(12 * AIR.viscosity / AIR.density)}, aStiff = Q.ah*${f(AIR.stiff)}, aCells = 1.0f/${q('cell')}, aRate = ${um}/Q.ah;`,
    // each step, from the plates as they are now: the air's speeds, then (they reach into the next band) its pressure
    pre: `
    { const ix H = G/2u;
      ${rows(`${p}FL[j]`, `${p}FH[j]`, `const float mk = ${p}M[k], hk = ${gap('k')};
        ${face(`${p}AX`, `${p}FX`, 'k + 1u')}
        ${face(`${p}AY`, `${p}FY`, 'k + G')}`)}
      SYNC();
      ${rows(...top, `const float shut = ((A[U + k] - A[V + k]) - (A[U + k + H] - A[V + k + H]) + actV)*aRate;
        const float out = (${p}FX[k] - ${p}FX[k - 1u] + ${p}FY[k] - ${p}FY[k - G])*aCells;
        const float pr = ${p}M[k]*fmaxf(${p}AP[k] - aStiff/${gap('k')}*(out + shut), ${f(AIR.floor)});
        ${p}AP[k] = pr; ${p}AF[k] = ${q('force')}*pr; ${p}AF[k + H] = -${q('force')}*pr;`)}
      if (last) { ${rows(...top, `${p}BL[k] = ${q('blow')}*${p}M[k]*((1.0f - ${p}M[k + 1u])*${p}FX[k] - (1.0f - ${p}M[k - 1u])*${p}FX[k - 1u] + (1.0f - ${p}M[k + G])*${p}FY[k] - (1.0f - ${p}M[k - G])*${p}FY[k - G]);`)} }
    }`,
    flush: `
  for (ix i = NN*tid_/nt_; i < NN*(tid_ + 1u)/nt_; i++) { if (fabsf(${p}AP[i]) < 1e-20f) ${p}AP[i] = 0; if (fabsf(${p}AX[i]) < 1e-20f) ${p}AX[i] = 0; if (fabsf(${p}AY[i]) < 1e-20f) ${p}AY[i] = 0; }`,
  };
}
