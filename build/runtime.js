/**
 * Build the C++ runtime (runtime/, docs/native.md step 3) both ways, with CMake and Ninja:
 *
 *   Emscripten   build-wasm    dist/runtime/runtime_test.mjs (the differential tests' module, test/runtime)
 *   native       build-native  libresonant (for now a compile check: the native drivers come in steps 6-8)
 *
 * With the GPU (module 10): Dawn natively and the emdawnwebgpu port, fetched once by build/dawn.js into .deps/
 * (RESONANT_NO_GPU=1 builds without). Needs cmake and ninja on PATH, and either emcmake on PATH or $EMSDK (the emsdk folder). Natively the compiler is
 * $NATIVE_CC / $NATIVE_CXX, else llvm-mingw's on Windows (as build/native.js), else clang. Run `npm run build` first
 * (the runtime reads dist/kit_specs.inc).
 *
 * The kernels (dist/kit.c) are compiled by each build's own clang (runtime/CMakeLists.txt): under -ffast-math
 * another LLVM may order a sum differently, so the fixtures (test/fixtures) are recorded from this build.
 *
 *   node build/runtime.js [wasm|native]     (both by default)
 *   node build/runtime.js address|thread    the native renderer with clang's sanitizers, in build-address or
 *                                           build-thread, without the GPU (test/sanitize.py runs it)
 */
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { fetchDawnNative, fetchEmdawn } from './dawn.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const run = (cmd, args, env = process.env) => execFileSync(cmd, args, { cwd: root, stdio: 'inherit', env });

function emEnv() {
  const em = process.env.EMSDK;
  if (!em) return process.env;   // emcmake on PATH
  const env = { ...process.env, PATH: `${join(em, 'upstream', 'emscripten')}${process.platform === 'win32' ? ';' : ':'}${process.env.PATH}` };
  const py = join(em, 'python');
  if (!env.EMSDK_PYTHON && existsSync(py)) {   // emsdk's own Python (Windows): its launchers want one
    const v = readdirSync(py)[0];
    if (v) env.EMSDK_PYTHON = join(py, v, process.platform === 'win32' ? 'python.exe' : 'bin/python3');
  }
  return env;
}

const slash = (p) => p.split('\\').join('/');

// the Python module (docs/native.md, step 7) is built with the project's .venv (uv sync: it has nanobind), if there is one
function pythonArgs() {
  const py = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python';
  return existsSync(py) ? [`-DPython_EXECUTABLE=${slash(resolve(py))}`] : [];
}
function compilers() {
  const win = process.platform === 'win32';
  return [`-DCMAKE_C_COMPILER=${process.env.NATIVE_CC ?? (win ? 'x86_64-w64-mingw32-clang' : 'clang')}`,
    `-DCMAKE_CXX_COMPILER=${process.env.NATIVE_CXX ?? (win ? 'x86_64-w64-mingw32-clang++' : 'clang++')}`];
}

export async function buildRuntime(which = ['wasm', 'native']) {
  const gpu = !process.env.RESONANT_NO_GPU;
  if (which.includes('wasm')) {
    const env = emEnv();
    const port = `-DEMDAWN_PORT=${gpu ? slash(await fetchEmdawn()) : ''}`;
    // (-UKIT_OBJECT: a build folder from before step 9 cached the wasi-sdk object's path)
    run(process.platform === 'win32' ? 'emcmake.exe' : 'emcmake', ['cmake', '-S', 'runtime', '-B', 'build-wasm', '-G', 'Ninja', '-UKIT_OBJECT', port], env);
    run('cmake', ['--build', 'build-wasm'], env);
  }
  if (which.includes('native')) {
    const dawn = gpu ? await fetchDawnNative() : null;
    run('cmake', ['-S', 'runtime', '-B', 'build-native', '-G', 'Ninja', ...compilers(),
      `-DDAWN_DIR=${dawn ? slash(dawn.dir) : ''}`, ...pythonArgs()]);
    run('cmake', ['--build', 'build-native']);
  }
  for (const [kind, checks] of [['address', 'address,undefined'], ['thread', 'thread']]) if (which.includes(kind)) {
    run('cmake', ['-S', 'runtime', '-B', `build-${kind}`, '-G', 'Ninja', ...compilers(), `-DSANITIZE=${checks}`]);
    run('cmake', ['--build', `build-${kind}`, '--target', 'resonant-render', 'crew_test']);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await buildRuntime(process.argv.length > 2 ? process.argv.slice(2) : undefined);
