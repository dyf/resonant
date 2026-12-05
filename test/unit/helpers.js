import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CpuCore } from '../../src/cpu/core.js';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
let instance;
/** The WebAssembly engine from the last build (npm test builds first). */
export function wasmInstance() {
  instance ??= new WebAssembly.Instance(new WebAssembly.Module(readFileSync(join(ROOT, 'dist', 'kit.wasm'))));
  return instance;
}
export const cpuCore = (spec) => new CpuCore(wasmInstance(), spec);
export const goldens = () => readdirSync(join(ROOT, 'test', 'golden')).filter((f) => f.endsWith('.json'))
  .map((f) => JSON.parse(readFileSync(join(ROOT, 'test', 'golden', f), 'utf8')));
export const maxAbs = (a) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
export const rms = (a, i0, n) => Math.sqrt(a.slice(i0, i0 + n).reduce((s, v) => s + v * v, 0) / n);
