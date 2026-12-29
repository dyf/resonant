/**
 * Plate coupling, provided by the engine to instruments that declare `coupling: { kind: 'stretch', strength }` (the
 * cymbals): bending the plate stretches it, which stores an energy V (a sum of squares: cStretch below).
 *
 * Time stepping uses a scalar auxiliary variable (SAV): with
 * r = sqrt(2 (V + EPS)) and g = (dV/dw) / r, each step solves
 *   D x + g (g . x) / 4 = b,    x = u' - u_,  D = diag(1 / ud)
 * in closed form (Sherman-Morrison) and advances r_{n+1/2} = r_{n-1/2} + g.x / 2.
 * The modified energy (kinetic + linear + r^2/2) can only fall, so the coupling
 * can never make the plate unstable, however hard it is hit. Two guards keep r
 * honest: it is never allowed below zero (that only removes energy; below zero the
 * coupling would push the wrong way and can lock the plate into a bent shape), and
 * it restarts from sqrt(2 (V + EPS)) whenever the strength changes, and it is pulled
 * down when it drifts above RELAX * sqrt(2 (V + EPS)) (a stored excess there acts like
 * spurious stiffening on a fading ring; pulling it down only removes energy). Steps must be short
 * (the grid's K = 5 per sample is; 1 per sample is not accurate).
 *
 * This file holds the C code, and the laws of r (SAV_*) for both kernels; the rest of the WGSL is in wgsl.js and
 * wgsl-common.js.
 */
import { law } from './laws.js';
export const VK_EPS = 1e-12;
/** Relaxation cap: r is pulled down to RELAX * sqrt(2 (V + EPS)) when it drifts above (only ever removes energy). */
export const RELAX = 2;

/** What r should be, from the sum of q^2 over the plate (q2) and how strong the coupling is. */
export const SAV_GOAL = law('the stretching\'s r', { args: ['q2', 'strength'] }, `
  let goal = sqrt(2.0*(0.5*strength*q2 + ${VK_EPS}));`);
/** r held under the cap; pull: what the slopes' push is taken times. */
export const SAV_CAP = law('the stretching\'s cap', { args: ['goal', 'strength'], vars: ['r'] }, `
  let pull = -strength/goal; r = min(r, ${RELAX.toFixed(1)}*goal);`);
/** After a step's sums, g . x (along) and g . D g (square): each cell gives back ud g corr (Sherman-Morrison), and r moves on (never below 0: that only removes energy). */
export const SAV_STEP = law('the stretching\'s step', { args: ['along', 'square'], vars: ['r', 'corr'] }, `
  let gy = along - r*square; let beta = gy/(4.0 + square);
  corr = r + beta;
  r = max(0.0, r + 0.5*(gy - beta*square));`);

/* --------------------------------- C ---------------------------------- */

/*
 * The C pieces run in a batch's parts (src/engine/c.js runPart: a part's bands of rows, SYNC() a barrier between
 * them). A sum across cells is kept per band, in the state (PART, PW floats a band), and added up in band order by
 * every part alike, so the bits never depend on how many parts ran. Per band: [0, NP) the sweep's sums of g (u' - u_),
 * [NP, 2 NP) its sums of ud g^2, [2 NP, 3 NP) the contact's (by chunk of pairs), then the first pass's own (PRE).
 * Every part keeps the coupling's words as a local copy (VK); part 0 stores them at the batch's end.
 */
/** Row loops over each row's inside span, padded to whole vectors (KIT_PAD; m the 0/1 mask, so the compiler can
 * vectorise, and the cells padded in stay 0): rows j0 .. j1. */
const rowsFrom = (p, j0, j1) => (body) => `for (ix j = ${j0}; j < ${j1}; j++) { ix lo = ${p}LO[j], hi = ${p}HI[j]; KIT_PAD(lo, hi, G); KIT_ROW for (ix i = lo; i < hi; i++) { const ix k = j*G + i; const float m = ${p}M[k]; (void)m; ${body} } }`;
/** The coupling's sums per band (NP of each), its words (NVK), their local copy. */
function bandSums(spec, p, NP, NVK, PRE_W) {
  const PW = 3 * NP + PRE_W;
  const zero = `{${Array(NP).fill('0').join(', ')}}`;
  return {
    PW, PRE: 3 * NP,
    band: rowsFrom(p, `${p}BAND[b]`, `${p}BAND[b + 1u]`),   // band b's rows
    mine: rowsFrom(p, 'jA', 'jZ'),                         // this part's
    local: `float VK[${NVK}]; for (int i = 0; i < ${NVK}; i++) VK[i] = ${p}vk[i];`,
    store: `for (int i = 0; i < ${NVK}; i++) ${p}vk[i] = VK[i];`,
    reload: `for (int i = 0; i < ${NVK}; i++) VK[i] = ${p}vk[i];`,
    bandStart: `float vkP1[${NP}] = ${zero}, vkP2[${NP}] = ${zero};`,
    bandEnd: `for (int pl = 0; pl < ${NP}; pl++) { ${p}PART[b*${PW}u + pl] = vkP1[pl]; ${p}PART[b*${PW}u + ${NP} + pl] = vkP2[pl]; }`,
    chunkStart: `float vkP1[${NP}] = ${zero};`,
    chunkEnd: `for (int pl = 0; pl < ${NP}; pl++) ${p}PART[c*${PW}u + ${2 * NP} + pl] = vkP1[pl];`,
    /** s1, s2: plate pl's sums over every band (and the contact's chunks), in order */
    sums: (pl) => `float s1 = 0, s2 = 0;
        for (unsigned b = 0; b < KIT_NB; b++) { s1 += ${p}PART[b*${PW}u + ${pl}]; s2 += ${p}PART[b*${PW}u + ${NP} + ${pl}]; }${spec.contact ? `
        for (unsigned c = 0; c < KIT_NB; c++) s1 += ${p}PART[c*${PW}u + ${2 * NP} + ${pl}];` : ''}`,
  };
}

/** C pieces for genC (names use the instrument prefix p), or null without a coupling. */
export const cCoupling = (spec, p) => (spec.coupling ? cStretch(spec, p) : null);

/**
 * Local stretching: each cell stores membrane strain energy from its own slope,
 *   V = gamma/2 * sum_c q_c^2,   q_c = (gx_c^2 + gy_c^2) / 2   (central differences),
 *   dV/dw = -gamma (Dx(q gx) + Dy(q gy)).
 * A sum of squares, so the SAV step is energy-stable. Central differences ignore the grid-scale
 * ripples (their slope reads zero), which keeps SAV's variable on track without
 * extra smoothing. V for g uses the previous step's state (any g keeps the energy
 * guarantee), so a GPU step needs only one workgroup-wide sum.
 * A plate with a free rim has a ring of cells outside it (src/engine/grid.js), whose slopes would reach past the ring,
 * where nothing moves: springs from the rim to thin air, on which the whole plate bounced. coupling.metal names a field
 * that is 0 on that ring: only the cells where it is not 0 stretch, and the forces on the plate add up to nothing.
 *
 * The WGSL (stretchCellWGSL in wgsl-common.js) works out the same push by another method. Here a pass over the rows leaves
 * every cell's q and slopes in arrays and a second takes their differences: whole vectors, each q made once. A GPU thread
 * has its cell's neighbours in registers for the bending already, so it makes the five q it needs from them, and
 * waits neither for a second pass nor for memory. test/runtime/gpu.test.js compares the two
 * ('cymbal-stretch', 'hihat-stretch').
 */
function cStretch(spec, p) {
  const Q = `Q.${spec.coupling.strength}`;
  const METAL = spec.coupling.metal, metal = (m) => (METAL ? `(F_${METAL}[k] > 0 ? 1.f : 0.f)` : m);
  // one SAV variable per plate: the hi-hat's two cymbals (spec.contact) each keep their own, like the GPU's workgroups
  const NP = spec.contact ? 2 : 1;
  // per-plate sums: a cell adds to plate 0 (top) or 1 by weight, and per-plate values are picked by select, never by
  // an index computed per cell, which would stop the compiler vectorising the row loops
  const add = (arr, x) => (NP === 1 ? `${arr}[0] += ${x};` : `{ const float w_ = F_top[k], x_ = ${x}; ${arr}[0] += w_*x_; ${arr}[1] += (1 - w_)*x_; }`);
  const pick = (arr) => (NP === 1 ? `${arr}[0]` : `(F_top[k] > 0.5f ? ${arr}[0] : ${arr}[1])`);
  // the first pass's sums in two sets, by the step's parity: added up at the next step (as V of the previous state),
  // while this step's are written
  const B = bandSums(spec, p, NP, 3 * NP, 2 * NP), { PW, PRE, band, mine } = B;
  const q2Sums = (set) => `for (int pl = 0; pl < ${NP}; pl++) { float a = 0; for (unsigned b = 0; b < KIT_NB; b++) a += ${p}PART[b*${PW}u + ${PRE}u + (${set})*${NP}u + pl]; VK[3*pl + 1] = a; }`;
  // the slope term a row beyond band b (r: that row; jr: the band's row next to it, whose span it is wanted over)
  const halo = (h, r, jr) => `ix lo_ = ${p}LO[${jr}], hi_ = ${p}HI[${jr}]; KIT_PAD(lo_, hi_, G); KIT_ROW for (ix i = lo_; i < hi_; i++) { const ix k = (${r})*G + i; const float gx = 0.5f*(Au[k+1] - Au[k-1]), gy = 0.5f*(Au[k+G] - Au[k-G]), q = ${metal(`${p}M[k]`)}*0.5f*(gx*gx + gy*gy); ${h}[i] = q*gy; }`;
  // band b's slopes, and its share of each plate's sum of q^2 (Q2)
  const sumsBand = `
        float Q2[${NP}] = {${Array(NP).fill('0').join(', ')}};
        ${band(`const float gx = 0.5f*(Au[k+1] - Au[k-1]), gy = 0.5f*(Au[k+G] - Au[k-G]), q = ${metal('m')}*0.5f*(gx*gx + gy*gy); ${add('Q2', 'q*q')} ${p}QX[k] = q*gx; ${p}QY[k] = q*gy;`)}`;
  // vkInit, and in a batch (part 0, alone: a call would reach runPart's restrict arrays behind its back): every band,
  // their shares added in order as the parts add theirs
  const vkInit = (cu) => `{
  const ix U = ${cu}*NN; const float *Au = A + U; float Q2t[${NP}] = {${Array(NP).fill('0').join(', ')}};
  for (unsigned b = 0; b < KIT_NB; b++) {${sumsBand}
    for (int pl = 0; pl < ${NP}; pl++) Q2t[pl] += Q2[pl];
  }
  for (int pl = 0; pl < ${NP}; pl++) { ${p}vk[3*pl + 1] = Q2t[pl]; const float q2 = Q2t[pl], strength = ${Q}; ${SAV_GOAL('c')} ${p}vk[3*pl] = goal; ${p}vk[3*pl + 2] = strength; }
}`;
  return {
    ...B,
    // per plate, vk: [0] SAV variable r, [1] sum q^2 of the latest state, [2] strength r was set for
    arrays: [...['QX', 'QY', 'GV', 'UD'].map((n) => [`${p}${n}`, 'float', 'GM*GM']), [`${p}vk`, 'float', `${3 * NP}`]],
    init: `for (int pl = 0; pl < ${NP}; pl++) { ${p}AT(${p}vk)[3*pl] = 1.4142136e-6f; ${p}AT(${p}vk)[3*pl + 1] = 0; ${p}AT(${p}vk)[3*pl + 2] = 0; }`,
    fns: (kernel) => kernel('vkInit', 'void', vkInit(`${p}cu`)),
    addr: `case 31: return ${p}AT(${p}vk);`,
    reset: `for (ix i = 0; i < NN; i++) { ${p}QX[i] = ${p}QY[i] = ${p}GV[i] = 0; ${p}UD[i] = 1; } for (int pl = 0; pl < ${NP}; pl++) { ${p}vk[3*pl] = 1.4142136e-6f; ${p}vk[3*pl + 1] = 0; }`,
    // no barrier: a part makes the slope term a row beyond its own edges itself (the same expression of the same cells
    // as the part next to it: the same bits), and the sums of q^2 are wanted only at the next step
    pre: `
    const int vkOn = ${Q} > 0;
    int restarted = 0;
    if (vkOn && VK[2] != ${Q}) { SYNC(); if (tid_ == 0u) ${vkInit('cu')} SYNC(); ${B.reload} restarted = 1; }
    if (vkOn) {
      if (s > 0u && !restarted) ${q2Sums('(s - 1u) & 1u')}   /* the last step's, every band's (after its barrier) */
      float c[${NP}];
      for (int pl = 0; pl < ${NP}; pl++) {
        const float q2 = VK[3*pl + 1], strength = ${Q}; float r = VK[3*pl];   /* (q2: the previous state's) */
${SAV_GOAL('c')}
${SAV_CAP('c')}
        c[pl] = pull; VK[3*pl] = r;
      }
      { const float *Au = A + U;
        for (unsigned b = bA; b < bZ; b++) {${sumsBand}
          for (int pl = 0; pl < ${NP}; pl++) ${p}PART[b*${PW}u + ${PRE}u + (s & 1u)*${NP}u + pl] = Q2[pl];
        }
        if (jZ > jA) {
          float hl[GM], hh[GM];   /* QY of the rows just outside this part's */
          const int edgeA = bA > 0u, edgeZ = bZ < KIT_NB;   /* (another part's rows beyond: not the grid's edge) */
          if (edgeA) { ${halo('hl', 'jA - 1u', 'jA')} }
          if (edgeZ) { ${halo('hh', 'jZ', 'jZ - 1u')} }
          for (ix j = jA; j < jZ; j++) {
            const float *up = edgeA && j == jA ? hl : ${p}QY + (j - 1u)*G, *dn = edgeZ && j + 1u == jZ ? hh : ${p}QY + (j + 1u)*G;
            ix lo = ${p}LO[j], hi = ${p}HI[j]; KIT_PAD(lo, hi, G);
            KIT_ROW for (ix i = lo; i < hi; i++) { const ix k = j*G + i; const float m = ${p}M[k]; ${p}GV[k] = m*${pick('c')}*(0.5f*(${p}QX[k+1] - ${p}QX[k-1]) + 0.5f*(dn[i] - up[i])); }
          }
        } }
    }`,
    // the batch's last step's sums of q^2, for the next batch (part 0, after the last barrier)
    finish: `if (${Q} > 0 && Q.steps > 0u) ${q2Sums('(Q.steps - 1u) & 1u')}`,
    // unconditional, so the sweep vectorises (with the crash off the sums go unused)
    sweep: `{ const float gk = ${p}GV[k]; ${p}UD[k] = ud; ${add('vkP1', 'gk*(un - pv)')} ${add('vkP2', 'ud*gk*gk')} }`,
    // after the sweep (and the contact, and a barrier)
    post: `
    if (vkOn) {
      float f[${NP}];
      for (int pl = 0; pl < ${NP}; pl++) {
        ${B.sums('pl')}
        const float along = s1, square = s2; float r = VK[3*pl], corr;
${SAV_STEP('c')}
        f[pl] = corr; VK[3*pl] = r;
      }
      ${mine(`A[V + k] -= ${p}UD[k]*${p}GV[k]*${pick('f')};`)}
    }`,
  };
}
