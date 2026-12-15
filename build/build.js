/**
 * Build: generate C for every instrument (dist/kit.c, with kit.h: the kernels and the DSP's per-sample C), build the
 * engine around it (the C++ runtime by Emscripten: build/runtime.js), bundle the app, the audio worklet and the workers with
 * esbuild, and inline everything (the engine's threads' module, engine.wasm, and the page's, inside its bundle)
 * into single-file pages:
 *   dist/resonant.html      production
 *   dist/resonant-dev.html  with the benchmark (open with #bench)
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';
import { INSTRUMENTS } from '../src/instruments/index.js';
import { genCProgram } from '../src/engine/c.js';
import { writeKitData, wgslTemplates } from './kit-data.js';
import { header } from './kit-header.js';
import { jsSource } from '../src/lang/geometry.js';
import { jsSource as controlSource } from '../src/lang/control.js';
import { kick } from '../src/instruments/kick.js';
import { tom } from '../src/instruments/tom.js';
import { buildRuntime } from './runtime.js';

// every instrument's geometry as JavaScript, precompiled: the bundles then carry no language compiler (geometry.js)
const GEOMETRY = JSON.stringify(Object.fromEntries([...Object.values(INSTRUMENTS), kick, tom].map((s) => [s.id, jsSource(s)])));
// and their controls as physics (src/lang/control.js)
// the GPU kernels as templates (src/engine/wgsl-template.js): the page expands them, as the C++ host does
const WGSL = JSON.stringify(wgslTemplates());
const CONTROL = JSON.stringify(Object.fromEntries(Object.values(INSTRUMENTS).map((s) => [s.id, controlSource(s)])));

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const dist = join(root, 'dist');
export const CPU_GRID_MAX = 128;

/** Write the engine's C (every instrument's kernels, the modal and assembly engines, the DSP) to outDir/kit.c. */
export function writeKitC(outDir = dist) {
  mkdirSync(outDir, { recursive: true });
  const cfgs = {};
  for (const s of Object.values(INSTRUMENTS)) cfgs[s.id] = { G: s.grid.cpu.G, GMAX: CPU_GRID_MAX };
  const c = join(outDir, 'kit.c');
  writeFileSync(c, genCProgram(INSTRUMENTS, cfgs) + '\n' + readFileSync(join(root, 'src', 'dsp', 'dsp.c'), 'utf8'));
  writeFileSync(join(outDir, 'kit.h'), header(readFileSync(c, 'utf8')));   // its functions, for the C++ runtime
  return { c };
}

async function bundle(entry, dev) {
  const r = await esbuild.build({
    entryPoints: [join(root, entry)], bundle: true, format: 'iife', write: false, target: 'es2022',
    // the page's module (Emscripten's JavaScript) also runs in Node, behind checks the browser never passes
    external: ['module', 'node:*', 'fs', 'path', 'url', 'crypto', 'worker_threads'], logOverride: { 'empty-import-meta': 'silent' },
    define: { __DEV__: String(dev), 'globalThis.__RESONANT_GEOMETRY__': GEOMETRY, 'globalThis.__RESONANT_GEOMETRY_BUILT__': 'true',
      'globalThis.__RESONANT_CONTROL__': CONTROL, 'globalThis.__RESONANT_CONTROL_BUILT__': 'true',
      'globalThis.__RESONANT_WGSL__': WGSL, 'globalThis.__RESONANT_WGSL_BUILT__': 'true' }, minifySyntax: !dev, legalComments: 'none',
  });
  return r.outputFiles[0].text.replaceAll('</script', '<\\/script');
}

export async function build() {
  writeKitC();
  writeKitData(dist);   // the instruments as data, for the C++ runtime (build/kit-data.js)
  await buildRuntime(['wasm']);   // dist/runtime/engine.wasm, engine-page.mjs (and the tests' module)
  const wasm = readFileSync(join(dist, 'runtime', 'engine.wasm'));
  const template = readFileSync(join(root, 'src/app/ui.html'), 'utf8');
  const worklet = await bundle('src/cpu/worklet.js', false);
  const worker = await bundle('src/modal/worker.js', false);
  const mixWorker = await bundle('src/cpu/mix-worker.js', false);
  // the threaded mix module (Emscripten's ES module, the WebAssembly inside): its pthreads load this text too. The mix
  // worker imports it from a blob: URL, so its pthreads' workers start from that URL (import.meta.url) rather than
  // engine-mix.mjs beside it (an ES module build has no mainScriptUrlOrBlob)
  const PTHREAD_URL = 'new URL("engine-mix.mjs",import.meta.url)';
  const mixSrc = readFileSync(join(dist, 'runtime', 'engine-mix.mjs'), 'utf8');
  if (!mixSrc.includes(PTHREAD_URL)) throw new Error(`engine-mix.mjs: no ${PTHREAD_URL} (another Emscripten?)`);
  const mixEngine = mixSrc.replaceAll(PTHREAD_URL, 'import.meta.url').replaceAll('</script', '<\\/script');
  for (const dev of [false, true]) {
    const app = await bundle('src/app/main.js', dev);
    const page = template
      .replace('{{WORKLET}}', () => worklet)
      .replace('{{MODES_WORKER}}', () => worker)
      .replace('{{MIX_WORKER}}', () => mixWorker)
      .replace('{{MIX_ENGINE}}', () => mixEngine)
      .replace('{{WASM}}', () => wasm.toString('base64'))
      .replace('{{APP}}', () => app);
    const out = join(dist, dev ? 'resonant-dev.html' : 'resonant.html');
    writeFileSync(out, page);
    console.log(`built ${out} (${(page.length / 1024).toFixed(0)} KB)`);
  }
  // beside the pages: the service worker that makes them cross-origin isolated on a host without the headers
  writeFileSync(join(dist, 'coi-sw.js'), readFileSync(join(root, 'src/app/coi-sw.js')));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await build();
