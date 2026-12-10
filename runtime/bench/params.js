/**
 * Each grid instrument's default parameters at 48 kHz, 4 steps a sample, for runtime/bench/bench.cpp (the
 * settings formulas are JavaScript until module 9): dist/runtime/bench-params.txt, a line per instrument,
 * "id G R p0 p1 ...".
 *
 *   node runtime/bench/params.js
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { defaultsFor } from '../../src/instruments/controls.js';

const out = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime');
mkdirSync(out, { recursive: true });
const lines = Object.values(INSTRUMENTS).map((spec) => {
  const ui = defaultsFor(spec), { G, R } = spec.grid.cpu, P = spec.setParams(ui, 48000, 4, R);
  return [spec.id, G, R, ...spec.params.map((n) => P[n])].join(' ');
});
writeFileSync(join(out, 'bench-params.txt'), lines.join('\n') + '\n');
console.log(lines.length, 'instruments');
