/**
 * The C++ runtime's WebGPU under Emscripten (emdawnwebgpu, docs/native.md module 10) on Node's Dawn (the webgpu
 * package as navigator.gpu): the probe (runtime/tools/gpu_probe.cpp) finds an adapter. Skipped without the probe's
 * build, the package or a GPU. In a child process: Dawn's instance keeps Node running, so the child exits itself.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { join, dirname } from 'node:path';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const probe = join(root, 'dist', 'runtime', 'gpu_probe.mjs');

const CHILD = `
let mod; try { mod = await import('webgpu'); } catch { console.log('SKIP no webgpu package'); process.exit(0); }
Object.assign(globalThis, mod.globals);
const gpu = mod.create([]);
if (!(await gpu.requestAdapter())) { console.log('SKIP no adapter'); process.exit(0); }
Object.defineProperty(globalThis, 'navigator', { value: { gpu }, configurable: true });
setTimeout(() => { console.log('TIMEOUT'); process.exit(3); }, 20000);
const m = await import(${JSON.stringify(pathToFileURL(probe).href)});
await m.default({ print: (s) => console.log(s), printErr: (s) => console.log(s), onExit: (c) => process.exit(c) });
`;

test('the runtime finds a WebGPU adapter under Emscripten (emdawnwebgpu on Dawn for Node)', (t) => {
  if (!existsSync(probe)) return t.skip('no dist/runtime/gpu_probe.mjs: npm run runtime (with the GPU)');
  let out;
  try {
    out = execFileSync(process.execPath, ['--input-type=module', '-e', CHILD], { cwd: root, encoding: 'utf8', timeout: 60000 });
  } catch (e) { assert.fail(`probe failed (${e.status}): ${e.stdout}${e.stderr}`); }
  if (out.startsWith('SKIP')) return t.skip(out.trim());
  assert.match(out, /^adapter: .+/m);
  t.diagnostic(out.trim().split('\n').join(' | '));
});
