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

/** Smoothed second differences at grid cell k (zero outside): [Cxx u, Cyy u, Cxy u], 5x5 stencils. */
export function d2s(u, k, G) {
  const a = (dx, dy) => u[k + dx + dy * G];
  let xx = 0, yy = 0, xy = 0;
  const X = [1, 0, -2, 0, 1], W = [1, 2, 1], D = [-1, -2, 0, 2, 1];
  for (let j = -1; j <= 1; j++) for (let i = -2; i <= 2; i++) { const w = X[i + 2] * W[j + 1]; if (w) xx += w * a(i, j); }
  for (let j = -2; j <= 2; j++) for (let i = -1; i <= 1; i++) { const w = W[i + 1] * X[j + 2]; if (w) yy += w * a(i, j); }
  for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) { const w = D[i + 2] * D[j + 2]; if (w) xy += w * a(i, j); }
  return [xx / 16, yy / 16, xy / 64];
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

/**
 * C pieces for genC (names use the instrument prefix p). Grid-indexed arrays:
 * PSI (stress modes), P1..P3 (S times second differences), GV (g), UD.
 */
/** C expressions for the smoothed second differences of array a at index k (G = row length). */
export function cStencils(a) {
  const t = (dx, dy) => `${a}[k${dy ? (dy > 0 ? '+' : '-') + (Math.abs(dy) === 1 ? 'G' : '2*G') : ''}${dx ? (dx > 0 ? '+' : '-') + Math.abs(dx) : ''}]`;
  const X = [1, 0, -2, 0, 1], W = [1, 2, 1], D = [-1, -2, 0, 2, 1], terms = (list) => list.filter(([w]) => w).map(([w, dx, dy]) => `${w}*${t(dx, dy)}`).join(' + ').replace(/\+ -/g, '- ');
  const xx = [], yy = [], xy = [];
  for (let j = -1; j <= 1; j++) for (let i = -2; i <= 2; i++) xx.push([X[i + 2] * W[j + 1], i, j]);
  for (let j = -2; j <= 2; j++) for (let i = -1; i <= 1; i++) yy.push([W[i + 1] * X[j + 2], i, j]);
  for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) xy.push([D[i + 2] * D[j + 2], i, j]);
  return { xx: `0.0625f*(${terms(xx)})`, yy: `0.0625f*(${terms(yy)})`, xy: `0.015625f*(${terms(xy)})` };
}

/**
 * C pieces for genC (names use the instrument prefix p). Grid-indexed arrays:
 * PSI (stress modes / sqrt(mu)), P1..P3 (S times smoothed second differences), NV, GV (g), UD.
 */
export function cCoupling(spec, p) {
  if (!spec.coupling) return null;
  if (spec.coupling.kind === 'stretch') return cStretch(spec, p);
  const NA = spec.coupling.airyModes + 2, Q = `Q.${spec.coupling.strength}`;
  // row sweeps over each row's inside span; m is the 0/1 mask, so the compiler can vectorise
  const rows = (body) => `for (unsigned j = 2; j < G - 2; j++) { const unsigned lo = ${p}LO[j], hi = ${p}HI[j]; for (unsigned i = lo; i < hi; i++) { const unsigned k = j*G + i; const float m = ${p}M[k]; ${body} } }`;
  const su = cStencils('Au'), sp = (a) => cStencils(a);
  const P1 = sp(`${p}P1`), P2 = sp(`${p}P2`), P3 = sp(`${p}P3`);
  const stress = `
      const float *Au = A + U; float *nv = ${p}NV;
      ${rows(`const float xx = ${su.xx}, yy = ${su.yy}, xy = ${su.xy}; nv[k] = m*2*(xx*yy - xy*xy); ${p}P1[k] = m*xx; ${p}P2[k] = m*yy; ${p}P3[k] = m*xy;`)}
      for (unsigned n = 0; n < na; n++) { const float *ps = ${p}PSI + n*NN; float a = 0; ${rows('a += ps[k]*nv[k]; (void)m;')} g[n] = a; }
      float V = 0; for (unsigned n = 0; n < na; n++) V += g[n]*g[n];
      V *= 0.5f*${Q};`;
  return {
    decl: `
static float ${p}PSI[${NA}*GM*GM], ${p}NV[GM*GM], ${p}P1[GM*GM], ${p}P2[GM*GM], ${p}P3[GM*GM], ${p}GV[GM*GM], ${p}UD[GM*GM];
static float ${p}vk[3] = { 1.4142136e-6f, 0, 0 };   /* [0] SAV variable r at the half step, [1] number of stress modes, [2] strength r was set for */
EXPORT void ${p}vkInit(void) {   /* r = sqrt(2 (V + EPS)) for the current displacement, after a reset or a handover */
  const unsigned U = ${p}cu*NN, na = (unsigned)${p}vk[1];
  float g[${NA}];
  ${stress}
  ${p}vk[0] = sqrtf(2*(V + ${VK_EPS}f)); ${p}vk[2] = ${Q};
}`,
    addr: `case 30: return ${p}PSI; case 31: return ${p}vk;`,
    reset: `for (unsigned i = 0; i < NN; i++) { ${p}NV[i] = ${p}P1[i] = ${p}P2[i] = ${p}P3[i] = ${p}GV[i] = 0; ${p}UD[i] = 1; } ${p}vk[0] = 1.4142136e-6f;`,
    // before the sweep: in-plane stress from the displacement, then g on every cell
    pre: `
    float vkP1 = 0, vkP2 = 0;
    const int vkOn = ${Q} > 0 && ${p}vk[1] > 0;
    /* a new strength (the wash control moved) changes V: restart r from it, or SAV loses track */
    if (vkOn && ${p}vk[2] != ${Q}) ${p}vkInit();
    if (vkOn) {
      const unsigned na = (unsigned)${p}vk[1];
      float g[${NA}];
      ${stress}
      const float tgt = sqrtf(2*(V + ${VK_EPS}f)), two_r = 2/tgt;
      if (${p}vk[0] > ${RELAX.toFixed(1)}f*tgt) ${p}vk[0] = ${RELAX.toFixed(1)}f*tgt;   /* relaxation: r may not run far above sqrt(2V) */
      for (unsigned n = 0; n < na; n++) g[n] *= ${Q};
      ${rows(`float S = 0; for (unsigned n = 0; n < na; n++) S += g[n]*${p}PSI[n*NN + k]; ${p}P1[k] *= S; ${p}P2[k] *= S; ${p}P3[k] *= S; (void)m;`)}
      ${rows(`${p}GV[k] = m*two_r*(${P1.yy} + ${P2.xx} - 2*${P3.xy});`)}
    }`,
    // inside the sweep, after the instrument's update (un, ud, pv = previous displacement)
    // unconditional, so the sweep vectorises (with the coupling off the sums go unused)
    sweep: `{ const float gk = ${p}GV[k]; ${p}UD[k] = ud; vkP1 += gk*(un - pv); vkP2 += ud*gk*gk; }`,
    // after the sweep: the Sherman-Morrison correction and the SAV update
    post: `
    if (vkOn) {
      const float r = ${p}vk[0], gy = vkP1 - r*vkP2, beta = gy/(4 + vkP2), f = r + beta;
      ${rows(`A[V + k] -= ${p}UD[k]*${p}GV[k]*f; (void)m;`)}
      ${p}vk[0] = fmaxf(0, r + 0.5f*(gy - beta*vkP2));   /* r >= 0: clamping only removes energy */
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
  const X = [1, 0, -2, 0, 1], W = [1, 2, 1], D = [-1, -2, 0, 2, 1], list = [];
  if (which === 'xx') for (let j = -1; j <= 1; j++) for (let i = -2; i <= 2; i++) list.push([X[i + 2] * W[j + 1], i, j]);
  if (which === 'yy') for (let j = -2; j <= 2; j++) for (let i = -1; i <= 1; i++) list.push([W[i + 1] * X[j + 2], i, j]);
  if (which === 'xy') for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) list.push([D[i + 2] * D[j + 2], i, j]);
  const body = list.filter(([w]) => w).map(([w, dx, dy]) => `${w.toFixed(1)}*${t(dx, dy)}`).join(' + ').replace(/\+ -/g, '- ');
  return `${which === 'xy' ? '0.015625' : '0.0625'}*(${body})`;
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
 */
function cStretch(spec, p) {
  const Q = `Q.${spec.coupling.strength}`;
  // one SAV variable per plate: the hi-hat's two cymbals (spec.contact) each keep their own, like the GPU's workgroups
  const NP = spec.contact ? 2 : 1;
  // per-plate sums: a cell adds to plate 0 (top) or 1 by weight, and per-plate values are picked by select, never by
  // an index computed per cell, which would stop the compiler vectorising the row loops
  const add = (arr, x) => (NP === 1 ? `${arr}[0] += ${x};` : `{ const float w_ = F_top[k], x_ = ${x}; ${arr}[0] += w_*x_; ${arr}[1] += (1 - w_)*x_; }`);
  const pick = (arr) => (NP === 1 ? `${arr}[0]` : `(F_top[k] > 0.5f ? ${arr}[0] : ${arr}[1])`);
  const rows = (body) => `for (unsigned j = 2; j < G - 2; j++) { const unsigned lo = ${p}LO[j], hi = ${p}HI[j]; for (unsigned i = lo; i < hi; i++) { const unsigned k = j*G + i; const float m = ${p}M[k]; ${body} } }`;
  const sums = `
      const float *Au = A + U; float Q2[${NP}] = {0};
      ${rows(`const float gx = 0.5f*(Au[k+1] - Au[k-1]), gy = 0.5f*(Au[k+G] - Au[k-G]), q = m*0.5f*(gx*gx + gy*gy); ${add('Q2', 'q*q')} ${p}QX[k] = q*gx; ${p}QY[k] = q*gy;`)}`;
  return {
    decl: `
static float ${p}QX[GM*GM], ${p}QY[GM*GM], ${p}GV[GM*GM], ${p}UD[GM*GM];
/* per plate: [0] SAV variable r, [1] sum q^2 of the latest state, [2] strength r was set for */
static float ${p}vk[${3 * NP}] = { ${Array.from({ length: NP }, () => '1.4142136e-6f, 0, 0').join(', ')} };
EXPORT void ${p}vkInit(void) {
  const unsigned U = ${p}cu*NN;
  ${sums}
  for (int pl = 0; pl < ${NP}; pl++) { ${p}vk[3*pl + 1] = Q2[pl]; ${p}vk[3*pl] = sqrtf(2*(0.5f*${Q}*Q2[pl] + ${VK_EPS}f)); ${p}vk[3*pl + 2] = ${Q}; }
}`,
    addr: `case 31: return ${p}vk;`,
    reset: `for (unsigned i = 0; i < NN; i++) { ${p}QX[i] = ${p}QY[i] = ${p}GV[i] = 0; ${p}UD[i] = 1; } for (int pl = 0; pl < ${NP}; pl++) { ${p}vk[3*pl] = 1.4142136e-6f; ${p}vk[3*pl + 1] = 0; }`,
    pre: `
    float vkP1[${NP}] = {0}, vkP2[${NP}] = {0};
    const int vkOn = ${Q} > 0;
    if (vkOn && ${p}vk[2] != ${Q}) ${p}vkInit();
    if (vkOn) {
      float c[${NP}];
      for (int pl = 0; pl < ${NP}; pl++) {
        const float tgt = sqrtf(2*(0.5f*${Q}*${p}vk[3*pl + 1] + ${VK_EPS}f));   /* V of the previous state */
        c[pl] = -${Q}/tgt;
        if (${p}vk[3*pl] > ${RELAX.toFixed(1)}f*tgt) ${p}vk[3*pl] = ${RELAX.toFixed(1)}f*tgt;
      }
      ${sums}
      for (int pl = 0; pl < ${NP}; pl++) ${p}vk[3*pl + 1] = Q2[pl];
      ${rows(`${p}GV[k] = m*${pick('c')}*(0.5f*(${p}QX[k+1] - ${p}QX[k-1]) + 0.5f*(${p}QY[k+G] - ${p}QY[k-G]));`)}
    }`,
    // unconditional, so the sweep vectorises (with the crash off the sums go unused)
    sweep: `{ const float gk = ${p}GV[k]; ${p}UD[k] = ud; ${add('vkP1', 'gk*(un - pv)')} ${add('vkP2', 'ud*gk*gk')} }`,
    post: `
    if (vkOn) {
      float f[${NP}];
      for (int pl = 0; pl < ${NP}; pl++) {
        const float r = ${p}vk[3*pl], gy = vkP1[pl] - r*vkP2[pl], beta = gy/(4 + vkP2[pl]);
        f[pl] = r + beta;
        ${p}vk[3*pl] = fmaxf(0, r + 0.5f*(gy - beta*vkP2[pl]));
      }
      ${rows(`A[V + k] -= ${p}UD[k]*${p}GV[k]*${pick('f')}; (void)m;`)}
    }`,
  };
}
