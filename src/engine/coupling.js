/**
 * Von Karman plate coupling, provided by the engine to instruments that declare
 * `coupling: { airyModes, strength }` (the cymbal).
 *
 * Bending w stretches the plate. The in-plane stress that results is described by
 * the Airy stress function F, with  Laplacian^2 F = -[w, w]  where
 *   [a, b] = a_xx b_yy + a_yy b_xx - 2 a_xy b_xy      (Monge-Ampere bracket),
 * and the stored energy of that stress is a sum of squares:
 *   V = gamma/2 * sum_n g_n^2,    g_n = <psi_n, [w, w]> / sqrt(mu_n)
 * over the lowest in-plane stress modes (psi_n, mu_n: modes of the clamped
 * biharmonic; 8 are enough for the crash, prototype round C2). Its force is
 *   -dV/dw = -2 Adj(S, w),  S = sum_n gamma g_n psi_n / sqrt(mu_n),
 *   Adj(S, w) = Dyy(S Dxx w) + Dxx(S Dyy w) - 2 Dxy(S Dxy w).
 *
 * The coupling sees the displacement through a 3x3 binomial smoothing, folded
 * into the derivative stencils (Cxx = d2x * smooth, ...; all 5x5 and symmetric).
 * Without it, grid-scale ripples far above 20 kHz turn so fast per step that the
 * SAV variable below cannot follow them and the crash never builds up.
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
 * This file holds the JS helpers (stress modes, energy) and the C code; the WGSL
 * version is in wgsl.js.
 */
import { solveModes, spmv } from '../modal/modes.js';

export const VK_EPS = 1e-12;
/** Relaxation cap: r is pulled down to RELAX * sqrt(2 (V + EPS)) when it drifts above (only ever removes energy). */
export const RELAX = 2;

/** CSR product A' A (A square, symmetric pattern not assumed). */
function gram(A) {
  const n = A.n, cols = Array.from({ length: n }, () => new Map());
  for (let r = 0; r < n; r++) for (let s = A.ptr[r]; s < A.ptr[r + 1]; s++) {
    const i = A.col[s], a = A.val[s];
    for (let t = A.ptr[r]; t < A.ptr[r + 1]; t++) { const j = A.col[t]; cols[i].set(j, (cols[i].get(j) ?? 0) + a * A.val[t]); }
  }
  const ptr = new Int32Array(n + 1), col = [], val = [];
  for (let i = 0; i < n; i++) { for (const [j, v] of cols[i]) { col.push(j); val.push(v); } ptr[i + 1] = col.length; }
  return { n, ptr, col: Int32Array.from(col), val: Float64Array.from(val) };
}

/**
 * The lowest in-plane stress modes, scaled by 1/sqrt(mu): Float32Array(na * NI).
 * L is the probed Laplacian over inside cells. Never splits a degenerate pair, so
 * the coupling does not depend on how a solver happens to rotate one.
 */
export function airyModes(L, grid, want, kind = 'vk') {
  if (kind === 'stretch') return { kind, na: 0, NI: grid.ix.length };
  const B0 = gram(L);
  const all = solveModes(B0, L, grid);
  let na = Math.min(want, all.count);
  while (na < all.count && all.lambda[na] - all.lambda[na - 1] < 1e-6 * all.lambda[na]) na++;
  const NI = all.NI, out = new Float32Array(na * NI);
  for (let n = 0; n < na; n++) {
    const s = 1 / Math.sqrt(all.lambda[n]);
    for (let c = 0; c < NI; c++) out[n * NI + c] = all.phi[n * NI + c] * s;
  }
  return { na, NI, psi: out };
}

/**
 * The smoothed second differences (d2 along x or y, or d/dx d/dy, times the 3x3 binomial smoothing) as
 * [weight, dx, dy] terms, nonzero weights only, and the scale that multiplies their sum. The JS, C and WGSL
 * versions below all come from this one table, in this order.
 */
const STENCIL = (() => {
  const X = [1, 0, -2, 0, 1], W = [1, 2, 1], D = [-1, -2, 0, 2, 1], xx = [], yy = [], xy = [];
  for (let j = -1; j <= 1; j++) for (let i = -2; i <= 2; i++) xx.push([X[i + 2] * W[j + 1], i, j]);
  for (let j = -2; j <= 2; j++) for (let i = -1; i <= 1; i++) yy.push([W[i + 1] * X[j + 2], i, j]);
  for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) xy.push([D[i + 2] * D[j + 2], i, j]);
  const nz = (l) => l.filter(([w]) => w);
  return { xx: { terms: nz(xx), scale: 1 / 16 }, yy: { terms: nz(yy), scale: 1 / 16 }, xy: { terms: nz(xy), scale: 1 / 64 } };
})();

/** Smoothed second differences at grid cell k (zero outside): [Cxx u, Cyy u, Cxy u], 5x5 stencils. */
export function d2s(u, k, G) {
  const at = (w) => { const { terms, scale } = STENCIL[w]; let s = 0; for (const [c, dx, dy] of terms) s += c * u[k + dx + dy * G]; return s * scale; };
  return [at('xx'), at('yy'), at('xy')];
}

/** Coupling energy V of grid displacement u. */
export function couplingEnergy(airy, grid, u0, gamma) {
  if (!(gamma > 0) || !airy) return 0;
  if (airy.kind === 'stretch') {
    const { G, ix } = grid; let s = 0;
    for (const k of ix) { const gx = 0.5 * (u0[k + 1] - u0[k - 1]), gy = 0.5 * (u0[k + G] - u0[k - G]), q = 0.5 * (gx * gx + gy * gy); s += q * q; }
    return 0.5 * gamma * s;
  }
  const { G, ix } = grid, g = new Float64Array(airy.na), u = u0;
  ix.forEach((k, c) => {
    const [xx, yy, xy] = d2s(u, k, G), N = 2 * (xx * yy - xy * xy);
    for (let n = 0; n < airy.na; n++) g[n] += airy.psi[n * airy.NI + c] * N;
  });
  let V = 0; for (const v of g) V += v * v;
  return 0.5 * gamma * V;
}

/** Linear energy of a grid state (kinetic + stiffness), per step; B is the probed stiffness, k its weight. */
export function linearEnergy(B, k, grid, u, up) {
  const { ix } = grid, NI = ix.length, a = new Float64Array(NI), v = new Float64Array(NI);
  for (let c = 0; c < NI; c++) { a[c] = u[ix[c]]; v[c] = u[ix[c]] - up[ix[c]]; }
  const Ba = spmv(B, a);
  let E = 0; for (let c = 0; c < NI; c++) E += 0.5 * v[c] * v[c] + 0.5 * k * a[c] * Ba[c];
  return E;
}

/* --------------------------------- C ---------------------------------- */

/** C expressions for the smoothed second differences of array a at index k (G = row length). */
export function cStencils(a) {
  const t = (dx, dy) => `${a}[k${dy ? (dy > 0 ? '+' : '-') + (Math.abs(dy) === 1 ? 'G' : '2*G') : ''}${dx ? (dx > 0 ? '+' : '-') + Math.abs(dx) : ''}]`;
  const one = (w) => `${STENCIL[w].scale}f*(${STENCIL[w].terms.map(([c, dx, dy]) => `${c}*${t(dx, dy)}`).join(' + ').replace(/\+ -/g, '- ')})`;
  return { xx: one('xx'), yy: one('yy'), xy: one('xy') };
}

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
/** The pieces every coupling kind shares: its sums per band (NP of each), its words (NVK), their local copy. */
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

/**
 * C pieces for genC (names use the instrument prefix p). Grid-indexed arrays:
 * PSI (stress modes / sqrt(mu)), P1..P3 (S times smoothed second differences), NV, GV (g), UD.
 */
export function cCoupling(spec, p) {
  if (!spec.coupling) return null;
  if (spec.coupling.kind === 'stretch') return cStretch(spec, p);
  const NA = spec.coupling.airyModes + 2, Q = `Q.${spec.coupling.strength}`;
  const B = bandSums(spec, p, 1, 3, NA), { PW, PRE, band, mine } = B;
  const su = cStencils('Au'), sp = (a) => cStencils(a);
  const P1 = sp(`${p}P1`), P2 = sp(`${p}P2`), P3 = sp(`${p}P3`);
  const stressCell = `const float xx = ${su.xx}, yy = ${su.yy}, xy = ${su.xy}; nv[k] = m*2*(xx*yy - xy*xy); ${p}P1[k] = m*xx; ${p}P2[k] = m*yy; ${p}P3[k] = m*xy;`;
  // band b's in-plane stress, and its share of each g[n] (to: where each share goes)
  const stressBand = (to) => `
        ${band(stressCell)}
        for (ix n = 0; n < na; n++) { const float *ps = ${p}PSI + n*NN; float a = 0; ${band('a += ps[k]*nv[k];')} ${to}; }`;
  // r = sqrt(2 (V + EPS)) for the current displacement, after a reset or a handover: vkInit, and in a batch (part 0,
  // alone) where a call would reach runPart's restrict arrays behind its back. Every band, its shares added in order
  // as the parts add theirs.
  const vkInit = (cu) => `{
  const ix U = ${cu}*NN, na = (unsigned)${p}vk[1];
  float g[${NA}] = {0};
  const float *Au = A + U; float *nv = ${p}NV;
  for (unsigned b = 0; b < KIT_NB; b++) {${stressBand('g[n] += a')}
  }
  float V = 0; for (ix n = 0; n < na; n++) V += g[n]*g[n];
  V *= 0.5f*${Q};
  ${p}vk[0] = sqrtf(2*(V + ${VK_EPS}f)); ${p}vk[2] = ${Q};
}`;
  return {
    ...B,
    // the state's arrays (genC puts them in the instrument's struct); vk: [0] SAV variable r at the half step,
    // [1] number of stress modes, [2] strength r was set for
    arrays: [[`${p}PSI`, 'float', `${NA}*GM*GM`], ...['NV', 'P1', 'P2', 'P3', 'GV', 'UD'].map((n) => [`${p}${n}`, 'float', 'GM*GM']), [`${p}vk`, 'float', '3']],
    init: `${p}AT(${p}vk)[0] = 1.4142136e-6f; ${p}AT(${p}vk)[1] = 0; ${p}AT(${p}vk)[2] = 0;`,
    fns: (kernel) => kernel('vkInit', 'void', vkInit(`${p}cu`)),
    addr: `case 30: return ${p}AT(${p}PSI); case 31: return ${p}AT(${p}vk);`,
    reset: `for (ix i = 0; i < NN; i++) { ${p}NV[i] = ${p}P1[i] = ${p}P2[i] = ${p}P3[i] = ${p}GV[i] = 0; ${p}UD[i] = 1; } ${p}vk[0] = 1.4142136e-6f;`,
    // before the sweep: in-plane stress from the displacement, then g on every cell
    pre: `
    const int vkOn = ${Q} > 0 && VK[1] > 0;
    /* a new strength (the wash control moved) changes V: restart r from it, or SAV loses track (part 0, alone) */
    if (vkOn && VK[2] != ${Q}) { SYNC(); if (tid_ == 0u) ${vkInit('cu')} SYNC(); ${B.reload} }
    if (vkOn) {
      const unsigned na = (unsigned)VK[1];
      { const float *Au = A + U; float *nv = ${p}NV;
        for (unsigned b = bA; b < bZ; b++) {${stressBand(`${p}PART[b*${PW}u + ${PRE}u + n] = a`)}
        } }
      SYNC();   /* g sums every band */
      float g[${NA}];
      for (ix n = 0; n < na; n++) { float a = 0; for (unsigned b = 0; b < KIT_NB; b++) a += ${p}PART[b*${PW}u + ${PRE}u + n]; g[n] = a; }
      float V = 0; for (ix n = 0; n < na; n++) V += g[n]*g[n];
      V *= 0.5f*${Q};
      const float tgt = sqrtf(2*(V + ${VK_EPS}f)), two_r = 2/tgt;
      if (VK[0] > ${RELAX.toFixed(1)}f*tgt) VK[0] = ${RELAX.toFixed(1)}f*tgt;   /* relaxation: r may not run far above sqrt(2V) */
      for (ix n = 0; n < na; n++) g[n] *= ${Q};
      ${mine(`float S = 0; for (ix n = 0; n < na; n++) S += g[n]*${p}PSI[n*NN + k]; ${p}P1[k] *= S; ${p}P2[k] *= S; ${p}P3[k] *= S;`)}
      SYNC();   /* GV's stencils reach two rows into the next bands */
      ${mine(`${p}GV[k] = m*two_r*(${P1.yy} + ${P2.xx} - 2*${P3.xy});`)}
    }`,
    // inside the sweep, after the instrument's update (un, ud, pv = previous displacement)
    // unconditional, so the sweep vectorises (with the coupling off the sums go unused)
    sweep: `{ const float gk = ${p}GV[k]; ${p}UD[k] = ud; vkP1[0] += gk*(un - pv); vkP2[0] += ud*gk*gk; }`,
    // after the sweep (and a barrier): the Sherman-Morrison correction and the SAV update
    post: `
    if (vkOn) {
      ${B.sums(0)}
      const float r = VK[0], gy = s1 - r*s2, beta = gy/(4 + s2), f = r + beta;
      ${mine(`A[V + k] -= ${p}UD[k]*${p}GV[k]*f;`)}
      VK[0] = fmaxf(0, r + 0.5f*(gy - beta*s2));   /* r >= 0: clamping only removes energy */
    }`,
  };
}

/* -------------------------------- WGSL -------------------------------- */

/** WGSL expression for a smoothed second difference of an array at index k (offset base b). */
function wStencil(arr, which, b = '') {
  const t = (dx, dy) => {
    let o = '';
    if (dy) o += `${dy > 0 ? '+' : '-'}${Math.abs(dy)}u*G`;
    if (dx) o += `${dx > 0 ? '+' : '-'}${Math.abs(dx)}u`;
    return `${arr}[${b}k${o}]`;
  };
  const body = STENCIL[which].terms.map(([w, dx, dy]) => `${w.toFixed(1)}*${t(dx, dy)}`).join(' + ').replace(/\+ -/g, '- ');
  return `${STENCIL[which].scale}*(${body})`;
}

/** WGSL helper functions for the coupling kernel (A: workgroup displacement, cp: storage scratch). */
export function wgslCouplingFns() {
  return ['xx', 'yy', 'xy'].map((w) => `fn s${w}(k: u32) -> f32 { return ${wStencil('A', w)}; }`).join('\n') + '\n' +
    ['xx', 'yy', 'xy'].map((w) => `fn c${w}(b: u32, k: u32) -> f32 { return ${wStencil('cp', w, 'b+')}; }`).join('\n');
}

/* ------------------------- local stretching (prototype) ------------------------- */

/**
 * Local stretching: each cell stores membrane strain energy from its own slope,
 *   V = gamma/2 * sum_c q_c^2,   q_c = (gx_c^2 + gy_c^2) / 2   (central differences),
 *   dV/dw = -gamma (Dx(q gx) + Dy(q gy)).
 * Still a sum of squares, so the same SAV step is energy-stable; but no in-plane
 * stress modes and no stress fields. Central differences ignore the grid-scale
 * ripples (their slope reads zero), which keeps SAV's variable on track without
 * extra smoothing. V for g uses the previous step's state (any g keeps the energy
 * guarantee), so a GPU step needs only one workgroup-wide sum.
 * A plate with a free rim has a ring of cells outside it (src/engine/grid.js), whose slopes would reach past the ring,
 * where nothing moves: springs from the rim to thin air, on which the whole plate bounced. coupling.metal names a field
 * that is 0 on that ring: only the cells where it is not 0 stretch, and the forces on the plate add up to nothing.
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
  // vkInit, and in a batch (part 0, alone; see cCoupling): every band, their shares added in order
  const vkInit = (cu) => `{
  const ix U = ${cu}*NN; const float *Au = A + U; float Q2t[${NP}] = {${Array(NP).fill('0').join(', ')}};
  for (unsigned b = 0; b < KIT_NB; b++) {${sumsBand}
    for (int pl = 0; pl < ${NP}; pl++) Q2t[pl] += Q2[pl];
  }
  for (int pl = 0; pl < ${NP}; pl++) { ${p}vk[3*pl + 1] = Q2t[pl]; ${p}vk[3*pl] = sqrtf(2*(0.5f*${Q}*Q2t[pl] + ${VK_EPS}f)); ${p}vk[3*pl + 2] = ${Q}; }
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
        const float tgt = sqrtf(2*(0.5f*${Q}*VK[3*pl + 1] + ${VK_EPS}f));   /* V of the previous state */
        c[pl] = -${Q}/tgt;
        if (VK[3*pl] > ${RELAX.toFixed(1)}f*tgt) VK[3*pl] = ${RELAX.toFixed(1)}f*tgt;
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
        const float r = VK[3*pl], gy = s1 - r*s2, beta = gy/(4 + s2);
        f[pl] = r + beta;
        VK[3*pl] = fmaxf(0, r + 0.5f*(gy - beta*s2));
      }
      ${mine(`A[V + k] -= ${p}UD[k]*${p}GV[k]*${pick('f')};`)}
    }`,
  };
}
