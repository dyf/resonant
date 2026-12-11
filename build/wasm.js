/** How the kernels are compiled to WebAssembly (by build/runtime.js, into the engine; test/unit/codegen.test.js checks generated C the same way). */
import { join } from 'node:path';

/** wasi-sdk's clang: $WASI_SDK_PATH's, else the first on PATH (another clang, llvm-mingw's say, may lack the wasm target). */
export const wasiClang = () => (process.env.WASI_SDK_PATH ? join(process.env.WASI_SDK_PATH, 'bin', 'clang') : 'clang');

/** The flags (the C++ runtime's WebAssembly builds use the same for the kernels). */
export const WASM_CFLAGS = ['--target=wasm32', '-O3', '-msimd128', '-mbulk-memory', '-ffast-math', '-nostdlib', '-Wall', '-Werror'];