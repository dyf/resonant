/**
 * The engine's GPU in Node, for test/runtime's GPU tests: Dawn for Node (the webgpu package) as navigator.gpu,
 * which emdawnwebgpu uses, set before the engine's module loads (import this before ../engine.js).
 * gpuSkip says why the tests can't run (no webgpu package, no adapter, a runtime built without its GPU).
 */
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
let why = existsSync(MOD) ? null : 'needs the runtime built by Emscripten: npm run runtime';
let api = null;
if (!why) {
  try {
    const mod = await import('webgpu');
    Object.assign(globalThis, mod.globals);
    api = mod.create([]);
  } catch { why = 'needs Dawn for Node: npm install webgpu'; }
}
if (!why && !(await api.requestAdapter())) why = 'no GPU adapter';
if (!why) Object.defineProperty(globalThis, 'navigator', { value: { gpu: api }, configurable: true });   // emdawnwebgpu's WebGPU
const { rt } = await import('../engine.js');
if (!why && !rt._rs_gpu_open) why = 'the runtime was built without its GPU (RESONANT_NO_GPU)';
export const gpuSkip = why ?? false;

const tick = () => new Promise((r) => setTimeout(r, 1));
export async function until(f, what, ms = 30000) {
  const t0 = Date.now();
  while (!f()) { if (Date.now() - t0 > ms) throw new Error(`timed out waiting for ${what}`); await tick(); }
}
/** Copy floats or bytes into the module's heap for one call. */
export function withHeap(arrays, f) {
  const ptrs = arrays.map((a) => { const u8 = new Uint8Array(a.buffer, a.byteOffset, a.byteLength), p = rt._malloc(Math.max(4, u8.length)); rt.HEAPU8.set(u8, p); return p; });
  try { return f(...ptrs); } finally { ptrs.forEach((p) => rt._free(p)); }
}

let opened = false;
/** The engine's GPU host, opened once: its name. */
export async function openGpu() {
  if (!opened) {
    rt._rs_gpu_open();
    await until(() => rt._rs_gpu_ready() !== 0, 'the GPU host to open');
    if (rt._rs_gpu_ready() !== 1) throw new Error(`the GPU host didn't open: ${rt.UTF8ToString(rt._rs_gpu_info())}`);
    opened = true;
  }
  return rt.UTF8ToString(rt._rs_gpu_info());
}
/** Wait for every batch to be read back; no device errors. */
export async function settle() {
  await until(() => rt._rs_gpu_reading() === 0, 'the GPU\'s batches');
  const errs = Array.from({ length: rt._rs_gpu_errors() }, (_, i) => rt.UTF8ToString(rt._rs_gpu_error(i)));
  if (errs.length) throw new Error(`device errors: ${errs.join('; ')}`);
}
/** A voice's batches read back since last asked: [{ s: samples, st: state }]. */
export function takeBatches(h) {
  const out = [];
  while (rt._rs_gpu_batches(h)) {
    const n = rt._malloc(4), get = (f) => { const p = f(h, n); return Float32Array.from(new Float32Array(rt.HEAPU8.buffer, p, rt.HEAPU32[n >> 2])); };
    out.push({ s: get(rt._rs_gpu_samples), st: get(rt._rs_gpu_state) });
    rt._free(n); rt._rs_gpu_pop(h);
  }
  return out;
}
