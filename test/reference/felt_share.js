/**
 * How much of a cymbal's tones its felts feel, by octave and grid: the share of each tone's motion that is under them, which is what
 * they take of it, and that over the fine grid's. The ride's on 48 cells at one long step a sample are why feltShare is there
 * (runtime/src/cymbal_spec.cpp).
 *
 *   node test/reference/felt_share.js [ride|crash]        (about a minute)
 */
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { PIECES } from '../../src/core/kit.js';
import { eigh } from '../engine.js';
import { GRIDS, buildGrid, cppCore } from '../grids.js';
import { probeOperator } from './grid_tune.js';

const spec = GRIDS.cymbal, LITTLE = 1 / 1024, OCTAVES = [500, 1000, 2000, 4000, 8000];
const ui = { ...defaultsFor(INSTRUMENTS.cymbal), ...PIECES[process.argv[2] ?? 'ride'].preset };

function shares(G, K, corrected) {
  const R = (G * spec.grid.gpu.R) / spec.grid.gpu.G, mu2 = spec.setParams(ui, 48000, K, R).mu2, by = corrected ? mu2 : LITTLE;
  const grid = buildGrid(spec, G, R, ui), core = cppCore(spec), { n, ptr, col, val } = probeOperator(core, spec, grid, { params: { mu2: by, stm: 1 }, sign: -1 }, corrected ? 4 : 2);
  core.close();
  const A = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let t = ptr[i]; t < ptr[i + 1]; t++) A[i * n + col[t]] = (val[t] * mu2) / by;
  const { values, vectors } = eigh(A, n), sum = OCTAVES.map(() => 0), count = OCTAVES.map(() => 0);
  for (let m = 0; m < n; m++) {
    const hz = (2 * Math.asin(Math.sqrt(Math.min(4, Math.max(0, values[m]))) / 2) * 48000 * K) / (2 * Math.PI);
    const o = OCTAVES.findIndex((f) => hz >= f / Math.SQRT2 && hz < f * Math.SQRT2);
    if (o < 0) continue;
    for (let i = 0; i < n; i++) sum[o] += grid.fields.felt[grid.ix[i]] * vectors[m * n + i] ** 2;
    count[o]++;
  }
  return sum.map((s, o) => s / count[o]);
}

const at = (G) => (G * spec.grid.gpu.R) / spec.grid.gpu.G, T = spec.grid.fine, fine = shares(T, spec.steps(ui, 48000, at(T)), false);
console.log(`octaves ${OCTAVES.join(', ')} Hz; ${T} cells: ${fine.map((x) => x.toFixed(4)).join(' ')}`);
for (const G of [44, 48, 52]) {
  const K = spec.cpuSteps(ui, 48000, at(G));
  console.log(`${G} cells, ${K} a sample: ${shares(G, K, true).map((x, o) => (x / fine[o]).toFixed(2)).join(' ')} times that`);
}
