/**
 * Mode shapes of an instrument's linear part, derived from the instrument's own
 * update rule rather than a second copy of its maths:
 *
 *   probeOperators  runs single explicit steps of the compiled CPU engine on
 *                   spaced unit impulses and reads off the stiffness operator B
 *                   and the loss operator L as sparse matrices over the inside cells.
 *   solveModes      splits B by the grid's mirror symmetries into small blocks,
 *                   diagonalises each, and returns orthonormal mode shapes sorted
 *                   by eigenvalue (plain JS so it can run in a Web Worker).
 *
 * Sparse matrices are CSR over inside-cell indices: { n, ptr, col, val }.
 */
import { eigh } from './eigh.js';
import { makeExcitation } from '../engine/params.js';
import { STENCIL_RADIUS } from '../lang/lang.js';

const SPACING = 2 * STENCIL_RADIUS + 1;   // impulses this far apart never see each other's responses

/**
 * One explicit step from (u = probe, u_prev = 0) with the given parameters gives
 *   u_next = 2 probe + sign * Op probe,
 * so each probe pattern reveals one column of Op per impulse.
 * Probes come from spec.modal.operators: { name: { params, sign } }.
 */
export function probeOperators(core, spec, grid) {
  const { G, NN, ix } = grid, NI = ix.length;
  const at = new Int32Array(NN).fill(-1);
  ix.forEach((k, n) => { at[k] = n; });
  core.setup(grid);
  const out = {};
  for (const [name, op] of Object.entries(spec.modal.operators)) {
    const P = Object.fromEntries(spec.params.map((p) => [p, 0]));
    Object.assign(P, op.params);
    const cols = Array.from({ length: NI }, () => []);
    for (let a = 0; a < SPACING; a++) for (let b = 0; b < SPACING; b++) {
      core.reset();
      const u = core.state().u;
      let any = false;
      for (const k of ix) if ((k % G) % SPACING === a && ((k / G) | 0) % SPACING === b) { u[k] = 1; any = true; }
      if (!any) continue;
      core.run(1, P, makeExcitation(), 1, 48000);
      const r = core.state().u;
      for (const k of ix) {
        const i = k % G, j = (k / G) | 0;
        const si = i + nearestOffset(i, a), sj = j + nearestOffset(j, b), src = sj * G + si;
        if (si < 0 || sj < 0 || si >= G || sj >= G || at[src] < 0) continue;
        const v = op.sign * (r[k] - (k === src ? 2 : 0));
        if (v !== 0) cols[at[src]].push(at[k], v);
      }
    }
    out[name] = toCSR(cols, NI);
  }
  core.reset();
  return out;
}

/** Offset in [-R, R] from coordinate i to the nearest coordinate congruent to a (mod SPACING). */
function nearestOffset(i, a) {
  let d = (((a - i) % SPACING) + SPACING) % SPACING;
  if (d > STENCIL_RADIUS) d -= SPACING;
  return d;
}

/** Columns -> CSR of the symmetrised matrix (the operators are symmetric up to float rounding). */
function toCSR(cols, n) {
  const rows = Array.from({ length: n }, () => new Map());
  cols.forEach((c, j) => { for (let t = 0; t < c.length; t += 2) rows[c[t]].set(j, c[t + 1]); });
  const ptr = new Int32Array(n + 1), col = [], val = [];
  for (let i = 0; i < n; i++) {
    for (const [j, v] of rows[i]) {
      if (j < i && rows[j].has(i)) continue;                  // handled with the mirror entry
      const w = rows[j].has(i) ? 0.5 * (v + rows[j].get(i)) : v;
      col.push(j); val.push(w);
    }
    ptr[i + 1] = col.length;
  }
  // expand the upper triangle into a full symmetric CSR
  const full = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) for (let t = ptr[i]; t < ptr[i + 1]; t++) {
    const j = col[t], v = val[t];
    full[i].push(j, v); if (j !== i) full[j].push(i, v);
  }
  const P = new Int32Array(n + 1), C = [], V = [];
  for (let i = 0; i < n; i++) { for (let t = 0; t < full[i].length; t += 2) { C.push(full[i][t]); V.push(full[i][t + 1]); } P[i + 1] = C.length; }
  return { n, ptr: P, col: Int32Array.from(C), val: Float64Array.from(V) };
}

/** y = M x for a CSR matrix. */
export function spmv(M, x, y = new Float64Array(M.n)) {
  for (let i = 0; i < M.n; i++) { let s = 0; for (let t = M.ptr[i]; t < M.ptr[i + 1]; t++) s += M.val[t] * x[M.col[t]]; y[i] = s; }
  return y;
}

/* ------------------------------ symmetry ------------------------------ */

/**
 * Cell permutations for the grid's mirror symmetries: x (left-right), y (up-down)
 * and t (transpose), each kept only if it maps inside cells to inside cells and
 * commutes with B.
 */
function symmetries(G, ix, B) {
  const NI = ix.length, at = new Map();
  ix.forEach((k, n) => at.set(k, n));
  const maps = {
    x: (i, j) => [G - 1 - i, j],
    y: (i, j) => [i, G - 1 - j],
    t: (i, j) => [j, i],
  };
  const found = {};
  for (const [name, f] of Object.entries(maps)) {
    const perm = new Int32Array(NI);
    let ok = true;
    for (let n = 0; n < NI && ok; n++) {
      const k = ix[n], [i, j] = f(k % G, (k / G) | 0), m = at.get(j * G + i);
      if (m === undefined) ok = false; else perm[n] = m;
    }
    if (ok && commutes(B, perm)) found[name] = perm;
  }
  return found;
}

function commutes(B, perm) {
  let scale = 0;
  for (const v of B.val) scale = Math.max(scale, Math.abs(v));
  for (let i = 0; i < B.n; i++) {
    const pi = perm[i], row = new Map();
    for (let t = B.ptr[pi]; t < B.ptr[pi + 1]; t++) row.set(B.col[t], B.val[t]);
    for (let t = B.ptr[i]; t < B.ptr[i + 1]; t++) {
      const w = row.get(perm[B.col[t]]) ?? 0;
      if (Math.abs(w - B.val[t]) > 1e-6 * scale) return false;
    }
  }
  return true;
}

/**
 * Symmetry-adapted blocks. Each block is a list of orthonormal basis vectors,
 * each a sparse {idx: Int32Array, w: Float64Array} over inside cells, plus an
 * optional `partner` permutation that maps the block's eigenvectors onto a
 * second block with the same eigenvalues (the 2-D representation of the square
 * group, solved once).
 */
function blocks(NI, sym) {
  // group generated by the x and y mirrors (whichever exist), with 1-D characters
  const gens = ['x', 'y'].filter((g) => sym[g]);
  const sectors = [];
  for (let c = 0; c < 1 << gens.length; c++) {
    const chi = gens.map((_, b) => ((c >> b) & 1 ? -1 : 1));
    sectors.push({ chi, vecs: orbitVectors(NI, gens.map((g) => sym[g]), chi) });
  }
  if (!(sym.t && gens.length === 2)) return sectors.map((s) => ({ basis: s.vecs }));
  // the transpose swaps the x and y mirrors: it splits the (+,+) and (-,-) sectors
  // by its own parity, and maps (+,-) onto (-,+)
  const out = [];
  for (const s of sectors) {
    const [cx, cy] = s.chi;
    if (cx === cy) out.push(...splitByParity(s.vecs, sym.t));
    else if (cx === 1) out.push({ basis: s.vecs, partner: sym.t });
  }
  return out;
}

/** One normalised vector per orbit: sum over group elements of chi(g) e_{g(cell)} (zero vectors dropped). */
function orbitVectors(NI, perms, chi) {
  const seen = new Uint8Array(NI), vecs = [];
  for (let n = 0; n < NI; n++) {
    if (seen[n]) continue;
    const acc = new Map();
    for (let g = 0; g < 1 << perms.length; g++) {
      let m = n, sgn = 1;
      perms.forEach((p, b) => { if ((g >> b) & 1) { m = p[m]; sgn *= chi[b]; } });
      seen[m] = 1;
      acc.set(m, (acc.get(m) ?? 0) + sgn);
    }
    const ent = [...acc].filter(([, w]) => w !== 0);
    if (!ent.length) continue;
    const norm = Math.hypot(...ent.map(([, w]) => w));
    vecs.push({ idx: Int32Array.from(ent.map(([m]) => m)), w: Float64Array.from(ent.map(([, w]) => w / norm)) });
  }
  return vecs;
}

/** Split a sector's basis (closed under the permutation, up to sign) into +1 and -1 parity blocks. */
function splitByParity(vecs, perm) {
  const cellOwner = new Map();
  vecs.forEach((v, a) => { for (const m of v.idx) cellOwner.set(m, a); });
  const image = (v) => {                       // perm(v) is +/- another basis vector: return [index, sign]
    const img = new Map();
    for (let t = 0; t < v.idx.length; t++) img.set(perm[v.idx[t]], v.w[t]);
    const b = cellOwner.get(perm[v.idx[0]]), u = vecs[b];
    let dot = 0;
    for (let t = 0; t < u.idx.length; t++) dot += (img.get(u.idx[t]) ?? 0) * u.w[t];
    if (Math.abs(Math.abs(dot) - 1) > 1e-9) throw new Error('symmetry split failed');
    return [b, Math.sign(dot)];
  };
  const plus = [], minus = [], done = new Uint8Array(vecs.length);
  vecs.forEach((v, a) => {
    if (done[a]) return;
    const [b, s] = image(v);
    done[a] = done[b] = 1;
    if (b === a) { (s > 0 ? plus : minus).push(v); return; }
    const u = vecs[b];
    const mix = (sg) => {
      const m = new Map();
      for (let t = 0; t < v.idx.length; t++) m.set(v.idx[t], (m.get(v.idx[t]) ?? 0) + v.w[t] / Math.SQRT2);
      for (let t = 0; t < u.idx.length; t++) m.set(u.idx[t], (m.get(u.idx[t]) ?? 0) + (sg * s * u.w[t]) / Math.SQRT2);
      const ent = [...m].filter(([, w]) => Math.abs(w) > 1e-12);
      return { idx: Int32Array.from(ent.map(([k]) => k)), w: Float64Array.from(ent.map(([, w]) => w)) };
    };
    plus.push(mix(1)); minus.push(mix(-1));
  });
  return [{ basis: plus }, { basis: minus }].filter((b) => b.basis.length);
}

/* ------------------------------- solve -------------------------------- */

/**
 * Orthonormal mode shapes of B (and their loss weights under L), lowest first.
 *   lambdaMax  drop modes above this eigenvalue (they can never be audible)
 * Returns { count, NI, lambda: Float64Array, ell: Float64Array, phi: Float32Array(count*NI), symmetry }
 * where ell_i = -phi_i' L phi_i.
 */
export function solveModes(B, L, grid, { lambdaMax = Infinity } = {}) {
  const NI = B.n, sym = symmetries(grid.G, grid.ix, B);
  const modes = [];
  for (const blk of blocks(NI, sym)) {
    const V = blk.basis, n = V.length;
    const owner = new Int32Array(NI).fill(-1), coef = new Float64Array(NI);
    V.forEach((v, a) => { for (let t = 0; t < v.idx.length; t++) { owner[v.idx[t]] = a; coef[v.idx[t]] = v.w[t]; } });
    const H = new Float64Array(n * n);
    V.forEach((v, a) => {                      // column a of V' B V
      for (let t = 0; t < v.idx.length; t++) {
        const j = v.idx[t], w = v.w[t];
        // row j of B, scattered into the block basis (B is symmetric, so column j == row j)
        for (let s = B.ptr[j]; s < B.ptr[j + 1]; s++) { const i = B.col[s], b = owner[i]; if (b >= 0) H[b * n + a] += coef[i] * B.val[s] * w; }
      }
    });
    const { values, vectors } = eigh(H, n);
    for (let r = 0; r < n; r++) {
      if (values[r] > lambdaMax) break;
      const phi = new Float64Array(NI);
      for (let a = 0; a < n; a++) { const z = vectors[r * n + a]; if (z === 0) continue; const v = V[a]; for (let t = 0; t < v.idx.length; t++) phi[v.idx[t]] += z * v.w[t]; }
      modes.push({ lambda: values[r], phi });
      if (blk.partner) { const q = new Float64Array(NI); for (let i = 0; i < NI; i++) q[blk.partner[i]] = phi[i]; modes.push({ lambda: values[r], phi: q }); }
    }
  }
  modes.sort((a, b) => a.lambda - b.lambda);
  const count = modes.length, lambda = new Float64Array(count), ell = new Float64Array(count), phi = new Float32Array(count * NI);
  const tmp = new Float64Array(NI);
  modes.forEach((m, r) => {
    lambda[r] = m.lambda; phi.set(m.phi, r * NI);
    spmv(L, m.phi, tmp); let s = 0; for (let i = 0; i < NI; i++) s += m.phi[i] * tmp[i]; ell[r] = -s;
  });
  return { count, NI, lambda, ell, phi, symmetry: Object.keys(sym).join('') || 'none' };
}
