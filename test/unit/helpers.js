import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { cppCore } from '../engine.js';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
let instance;
/** The WebAssembly engine from the last build (npm test builds first). */
export function wasmInstance() {
  instance ??= new WebAssembly.Instance(new WebAssembly.Module(readFileSync(join(ROOT, 'dist', 'kit.wasm'))));
  return instance;
}
/** A grid core: the engine's (test/engine.js). */
export const cpuCore = (spec) => cppCore(spec);
/** A CPU core set up on a grid, with the plate coupling's stress modes loaded when the instrument has one. */
export async function coupledCore(spec, grid) {
  const core = cpuCore(spec); core.setup(grid);
  if (spec.coupling) {
    const { probeOperators } = await import('../../src/modal/modes.js');
    const { airyModes } = await import('../../src/engine/coupling.js');
    const L = spec.coupling.kind === 'stretch' ? null : probeOperators(cpuCore(spec), spec, grid).L;
    core.setAiry(airyModes(L, grid, spec.coupling.airyModes, spec.coupling.kind));
  }
  return core;
}
export const goldens = () => readdirSync(join(ROOT, 'test', 'golden')).filter((f) => f.endsWith('.json'))
  .map((f) => JSON.parse(readFileSync(join(ROOT, 'test', 'golden', f), 'utf8')));
export const maxAbs = (a) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
export const rms = (a, i0, n) => Math.sqrt(a.slice(i0, i0 + n).reduce((s, v) => s + v * v, 0) / n);
