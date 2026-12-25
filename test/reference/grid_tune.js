/**
 * Every grid plays the plate's tones: the stiffness factor for each grid size (src/instruments/grid-tune.json).
 *
 * A plate's tones on a grid depend on how its outline and fields fall on the cells: the hi-hat's centre clamp is
 * 1.4 cells across on a 40² grid, so its lowest tones there were 4 semitones under the 88² grid's (the one it was
 * tuned on), the 56²'s 1.5. Scaling the stiffness per cell as (R / R_TUNED)^2 (docs/native.md, step 15) keeps the
 * plate only where the cells resolve it. So for each size this probes the grid's own stiffness operator (one explicit
 * step of the compiled kernel on spaced impulses, src/modal/modes.js), takes its lowest tones, and finds the factor on
 * the stiffness per step (mu) that puts them where the tuned grid has them: the median, over the lowest N, of the
 * tuned grid's tone over this grid's. The controls read the factor by R (tuneSource, src/instruments/tune.js).
 *
 *   node test/reference/grid_tune.js        (about 3 minutes; the tuned grids' own factor is 1)
 */
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { probeOperators } from '../../src/modal/modes.js';
import { eigh } from '../../src/modal/eigh.js';
import { cppCore } from '../engine.js';
import { ROOT } from '../unit/helpers.js';

export const N_TONES = 16;
export const SIZES = { hihat: [24, 28, 32, 36, 40, 42, 44, 48, 52, 56, 60, 64, 72, 80, 88], cymbal: [36, 40, 44, 48, 52, 56, 60, 64] };
// the cymbal's stiffness alone; the hi-hat's contact off (no stiffness), its squeeze film's
// narrowest gap kept above 0 (it divides by it)
const B_PROBE = { cymbal: { params: { mu2: 1, stm: 1 }, sign: -1 }, hihat: { params: { mu2: 1, sm: 1 }, sign: -1 } };
// no stiffer than this: the most that lets the page's CPU hi-hat (42²) run at 3 steps a sample at its own thickness
// (0.68 * 4.7 (R / R_tuned)^2 factor / 0.2375: src/instruments/hihat.js steps), for tones some 70 cents low; a fourth
// step would cost it a third more
const AT_MOST = { hihat: { 42: 0.978 } };
/** The grid an instrument was tuned on (spec.grid.tuned; else the GPU's). */
export const tunedG = (spec) => spec.grid.tuned ?? spec.grid.gpu.G;

/** The lowest n tones of an instrument's plate on a G² grid, as sqrt(lambda) (R / R_tuned)^2: proportional to Hz. */
export function tones(spec, G, n = N_TONES) {
  const ref = spec.grid.gpu, R = (G * ref.R) / ref.G, grid = buildGrid(spec, G, R, defaultsFor(spec));
  const B = B_PROBE[spec.id];
  const probe = cppCore(spec);
  const { B: op } = probeOperators(probe, { ...spec, modal: { operators: { B } } }, grid);
  probe.close();
  // the cells the hi-hat's clamp holds at 0 are not the plate's: their rows and columns go. The cymbal's felts give:
  // its plate is taken free, without its three lowest tones (moving and tilting as a whole: none at all)
  const loose = spec.id === 'cymbal' ? 3 : 0;
  const held = !loose && spec.fields.includes('clamp') ? Array.from(grid.ix, (k) => grid.fields.clamp[k] > 0.5) : null;
  const keep = []; for (let i = 0; i < op.n; i++) if (!held?.[i]) keep.push(i);
  const at = new Int32Array(op.n).fill(-1); keep.forEach((i, m) => { at[i] = m; });
  const m = keep.length, A = new Float64Array(m * m);
  for (const i of keep) for (let t = op.ptr[i]; t < op.ptr[i + 1]; t++) {
    const j = at[op.col[t]]; if (j >= 0) A[at[i] * m + j] = op.val[t];
  }
  for (let v = 0; v < A.length; v++) if (!Number.isFinite(A[v])) throw new Error(`${spec.id} ${G}: the probe gave ${A[v]}`);
  const { values } = eigh(A, m);
  return Array.from(values.slice(loose, loose + n), (l) => Math.sqrt(Math.max(l, 0)) * (R / ref.R) ** 2);
}

/** The factor on mu for each size: { G: factor }. */
export function factors(spec, sizes = SIZES[spec.id]) {
  const T = tunedG(spec), want = tones(spec, T), out = {};
  for (const G of sizes) {
    const f = G === T ? want : tones(spec, G);
    const r = f.map((x, i) => want[i] / x).sort((a, b) => a - b);
    out[G] = Math.min(Number((0.5 * (r[(r.length - 1) >> 1] + r[r.length >> 1])).toFixed(4)), AT_MOST[spec.id]?.[G] ?? Infinity);
    console.log(`${spec.id} ${G}: ${out[G]}`);
  }
  return out;
}

if (process.argv[1]?.endsWith('grid_tune.js')) {
  const rows = Object.keys(SIZES).map((id) => {
    const mu = factors(INSTRUMENTS[id]);
    return `  ${id}: { ref: ${tunedG(INSTRUMENTS[id])}, mu: { ${Object.entries(mu).map(([G, f]) => `${G}: ${f}`).join(', ')} } },`;
  });
  writeFileSync(join(ROOT, 'src', 'instruments', 'grid-tune.js'), `/* Made by test/reference/grid_tune.js: for each grid size, the factor on the stiffness per step (mu) that puts
   the plate's lowest ${N_TONES} tones where the tuned grid (ref) has them (the median of their ratios). */
export const GRID_TUNE = {
${rows.join('\n')}
};
`);
}
