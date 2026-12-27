import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { cppCore } from '../engine.js';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
/** A grid core: the engine's (test/engine.js). */
export const cpuCore = (spec) => cppCore(spec);
/** The same, set up on a grid. */
export function coreOn(spec, grid) { const core = cpuCore(spec); core.setup(grid); return core; }
export const goldens = () => readdirSync(join(ROOT, 'test', 'golden')).filter((f) => f.endsWith('.json'))
  .map((f) => JSON.parse(readFileSync(join(ROOT, 'test', 'golden', f), 'utf8')));
export const maxAbs = (a) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
export const rms = (a, i0, n) => Math.sqrt(a.slice(i0, i0 + n).reduce((s, v) => s + v * v, 0) / n);
