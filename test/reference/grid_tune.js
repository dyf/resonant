/**
 * Every grid plays the plate's tones: the stiffness factor for each grid size (GridTune, in runtime/src/cymbal_spec.cpp and hihat_spec.cpp).
 *
 * A plate's tones on a grid depend on how its outline and fields fall on the cells: the hi-hat's centre clamp is
 * 1.4 cells across on a 40² grid, so its lowest tones there were 4 semitones under the 88² grid's (the one it was
 * tuned on), the 56²'s 1.5. Scaling the stiffness per cell as (R / R_TUNED)^2 keeps the
 * plate only where the cells resolve it. So for each size this probes the grid's own stiffness operator (one explicit
 * step of the compiled kernel on spaced impulses: probeOperator), takes its lowest tones, and finds the factor on
 * the stiffness per step (mu) that puts them where the tuned grid has them: the median, over the lowest N, of the
 * tuned grid's tone over this grid's. The controls read the factor by R (runtime/src/plate_spec.hpp).
 *
 * The coarser grids play with the bending corrected (runtime/src/plate_step.hpp): `corrected` measures them so, within 1.3% of the plain
 * bending's. The cymbals' factors are its; the hi-hat's are the plain one's.
 *
 *   node test/reference/grid_tune.js        (about 3 minutes; it prints the factors to put there. The tuned grids' own is 1)
 *   node test/reference/grid_tune.js corrected [hihat|cymbal]
 */
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { eigh } from '../engine.js';
import { GRIDS, buildGrid, cppCore, Excitation } from '../grids.js';

export const N_TONES = 16;
export const SIZES = { hihat: [72, 80, 88, 96, 104, 112, 120, 128], cymbal: [36, 40, 44, 48, 52, 56, 60, 64] };
// the stiffness alone (the others 0, but those something is divided by), so little of it that the CPU's bending is the plain one
const LITTLE = 1 / 1024;
const B_PROBE = { cymbal: { params: { mu2: LITTLE, stm: 1 }, sign: -1 }, hihat: { params: { mu2: LITTLE, stm: 1, ax: 1, al: 1 }, sign: -1 } };
const STENCIL_RADIUS = 2, CORRECTED_RADIUS = 4;   // how far a cell's step reaches (resonant/grid.hpp; with the bending corrected)

/**
 * One explicit step from (u = probe, u_prev = 0) with the given parameters gives
 *   u_next = 2 probe + sign * Op probe,
 * so each probe pattern reveals one column of Op per impulse.
 * op: { params, sign }: the parameters (those not named are 0) that leave only the operator wanted.
 */
export function probeOperator(core, spec, grid, op, radius = STENCIL_RADIUS) {
  const { G, NN, ix } = grid, NI = ix.length, SPACING = 2 * radius + 1;   // impulses this far apart never see each other's responses
  const at = new Int32Array(NN).fill(-1);
  ix.forEach((k, n) => { at[k] = n; });
  core.setup(grid);
  const P = { ...Object.fromEntries(spec.params.map((p) => [p, 0])), ...op.params };
  const cols = Array.from({ length: NI }, () => []), still = new Excitation();
  for (let a = 0; a < SPACING; a++) for (let b = 0; b < SPACING; b++) {
    core.reset();
    const u = core.state().u;
    let any = false;
    for (const k of ix) if ((k % G) % SPACING === a && ((k / G) | 0) % SPACING === b) { u[k] = 1; any = true; }
    if (!any) continue;
    core.run(1, P, still, 1, 48000);
    const r = core.state().u;
    for (const k of ix) {
      const i = k % G, j = (k / G) | 0;
      const si = i + nearestOffset(i, a, radius), sj = j + nearestOffset(j, b, radius), src = sj * G + si;
      if (si < 0 || sj < 0 || si >= G || sj >= G || at[src] < 0) continue;
      const v = op.sign * (r[k] - (k === src ? 2 : 0));
      if (v !== 0) cols[at[src]].push(at[k], v);
    }
  }
  core.reset();
  still.free();
  return toCSR(cols, NI);
}

/** Offset in [-R, R] from coordinate i to the nearest coordinate congruent to a (mod the spacing). */
function nearestOffset(i, a, radius) {
  const spacing = 2 * radius + 1;
  let d = (((a - i) % spacing) + spacing) % spacing;
  if (d > radius) d -= spacing;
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

/** The lowest n tones of an instrument's plate on a G² grid, as sqrt(lambda) (R / R_tuned)^2: proportional to Hz. mu: with the bending
 * corrected, for a step so long. */
export function tones(spec, G, n = N_TONES, mu = 0) {
  const ref = spec.grid.gpu, R = (G * ref.R) / ref.G, grid = buildGrid(spec, G, R, defaultsFor(INSTRUMENTS[spec.id]));
  const probe = cppCore(spec);
  const { params, sign } = B_PROBE[spec.id];
  const op = mu ? probeOperator(probe, spec, grid, { params: { ...params, mu2: mu * mu }, sign }, CORRECTED_RADIUS) : probeOperator(probe, spec, grid, { params, sign });
  probe.close();
  // the felts give: a plate is taken free, without its three lowest tones (moving and tilting as a whole: none at all).
  // Of the hi-hat's two cymbals, the top one alone
  const loose = 3, held = spec.plate ? Array.from(grid.ix, (k) => grid.fields.top[k] < 0.5) : null;
  const keep = []; for (let i = 0; i < op.n; i++) if (!held?.[i]) keep.push(i);
  const at = new Int32Array(op.n).fill(-1); keep.forEach((i, m) => { at[i] = m; });
  const m = keep.length, A = new Float64Array(m * m);
  for (const i of keep) for (let t = op.ptr[i]; t < op.ptr[i + 1]; t++) {
    const j = at[op.col[t]]; if (j >= 0) A[at[i] * m + j] = op.val[t];
  }
  for (let v = 0; v < A.length; v++) if (!Number.isFinite(A[v])) throw new Error(`${spec.id} ${G}: the probe gave ${A[v]}`);
  const { values } = eigh(A, m);
  // (a long step hears a tone of w a step at 2 asin(w / 2): the correction makes up for that too)
  const tone = (l) => (mu ? 2 * Math.asin(Math.min(1, Math.sqrt(Math.max(l, 0)) / 2)) / mu : Math.sqrt(Math.max(l, 0) / LITTLE));
  return Array.from(values.slice(loose, loose + n), (l) => tone(l) * (R / ref.R) ** 2);
}
const median = (r) => { r.sort((a, b) => a - b); return 0.5 * (r[(r.length - 1) >> 1] + r[r.length >> 1]); };

/** The factor on mu for each size with the bending corrected, at one step a sample (where that is short enough). */
export function correctedFactors(spec, sizes = SIZES[spec.id]) {
  const T = spec.grid.fine, ref = spec.grid.gpu, Rt = (T * ref.R) / ref.G, ui = defaultsFor(INSTRUMENTS[spec.id]), K = spec.steps(ui, 48000, Rt);
  const whole = Math.sqrt(spec.setParams(ui, 48000, K, Rt).mu2) * K, want = tones(spec, T);
  return sizes.filter((G) => G < T).map((G) => {
    const plain = whole * (G / T) ** 2, k = Math.ceil((plain * 1.05) / 0.65);
    let f = 1.05;
    for (let n = 0; n < 3; n++) f *= median(tones(spec, G, N_TONES, (plain * f) / k).map((x, i) => want[i] / (x * f)));
    console.log(`${spec.id} ${G}, ${k} a sample: ${f.toFixed(4)}`);
    return Number(f.toFixed(4));
  });
}

/** The factor on mu for each size: { G: factor }. */
export function factors(spec, sizes = SIZES[spec.id]) {
  const T = spec.grid.fine, want = tones(spec, T), out = {};
  for (const G of sizes) {
    const f = G === T ? want : tones(spec, G);
    out[G] = Number(median(f.map((x, i) => want[i] / x)).toFixed(4));
    console.log(`${spec.id} ${G}: ${out[G]}`);
  }
  return out;
}

if (process.argv[1]?.endsWith('grid_tune.js')) {
  const [what, only] = process.argv.slice(2);
  if (what === 'corrected') for (const id of only ? [only] : Object.keys(SIZES)) console.log(`${id}: {${correctedFactors(GRIDS[id]).join(', ')}, 1}`);
  else for (const id of Object.keys(SIZES)) console.log(`${id}: {${Object.values(factors(GRIDS[id])).join(', ')}}`);
}
