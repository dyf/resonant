/**
 * Each grid instrument's default parameters at 48 kHz, 4 steps a sample, for runtime/bench/bench.cpp: dist/runtime/bench-params.txt, a line per instrument,
 * "id G R p0 p1 ...".
 *
 *   node runtime/bench/params.js
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { GRIDS } from '../../test/grids.js';

const out = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime');
mkdirSync(out, { recursive: true });
const lines = Object.values(GRIDS).map((spec) => {
  const { G, R } = spec.grid.cpu;
  return [spec.id, G, R, ...spec.list(spec.setParams({}, 48000, 4, R))].join(' ');
});
writeFileSync(join(out, 'bench-params.txt'), lines.join('\n') + '\n');
console.log(lines.length, 'instruments');
