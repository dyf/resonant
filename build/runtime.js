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
 * In the WebAssembly build the kernels (dist/kit.c) are compiled as the page's are (build/build.js: WASI clang, the
 * same flags) and linked in as an object: Emscripten's clang is another LLVM, and under -ffast-math two versions
 * may order a sum differently. With the page's object the runtime and the page run the very same kernels.
 *
 *   node build/runtime.js [wasm|native]     (both by default)
 */
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { WASM_CFLAGS, wasiClang } from './wasm.js';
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
export async function buildRuntime(which = ['wasm', 'native']) {
  const gpu = !process.env.RESONANT_NO_GPU;
  if (which.includes('wasm')) {
    const env = emEnv(), obj = join(root, 'dist', 'kit-wasm.o');
    const port = `-DEMDAWN_PORT=${gpu ? slash(await fetchEmdawn()) : ''}`;
    run(wasiClang(), [...WASM_CFLAGS, '-c', '-o', obj, join(root, 'dist', 'kit.c')]);
    run(process.platform === 'win32' ? 'emcmake.exe' : 'emcmake', ['cmake', '-S', 'runtime', '-B', 'build-wasm', '-G', 'Ninja', `-DKIT_OBJECT=${slash(obj)}`, port], env);
    run('cmake', ['--build', 'build-wasm'], env);
  }
  if (which.includes('native')) {
    const win = process.platform === 'win32';
    const cc = process.env.NATIVE_CC ?? (win ? 'x86_64-w64-mingw32-clang' : 'clang');
    const cxx = process.env.NATIVE_CXX ?? (win ? 'x86_64-w64-mingw32-clang++' : 'clang++');
    const dawn = gpu ? await fetchDawnNative() : null;
    run('cmake', ['-S', 'runtime', '-B', 'build-native', '-G', 'Ninja', `-DCMAKE_C_COMPILER=${cc}`, `-DCMAKE_CXX_COMPILER=${cxx}`,
      `-DDAWN_DIR=${dawn ? slash(dawn.dir) : ''}`, ...pythonArgs()]);
    run('cmake', ['--build', 'build-native']);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await buildRuntime(process.argv.length > 2 ? process.argv.slice(2) : undefined);
