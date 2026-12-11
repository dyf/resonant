/**
 * The native build of the engine's kernels (docs/native.md, step 2): the same C as the engine's WebAssembly (writeKitC: dist/kit.c),
 * compiled for this machine into a shared library, with a header.
 *
 *   dist/native/kit.dll (Windows), libkit.so (Linux), libkit.dylib (macOS)
 *   dist/native/kit.h   the exported functions; a voice's state and the DSP's blocks are opaque (void *)
 *
 * The compiler: $NATIVE_CC, else x86_64-w64-mingw32-clang on Windows (llvm-mingw: clang with a C runtime, no
 * Visual Studio needed), else clang. ($NATIVE_ARCH overrides the -march, default x86-64-v3: AVX2 and FMA.)
 *
 *   node build/native.js
 */
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { writeKitC } from './build.js';
import { header } from './kit-header.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
export const NATIVE = join(root, 'dist', 'native');
export const LIB = join(NATIVE, process.platform === 'win32' ? 'kit.dll' : process.platform === 'darwin' ? 'libkit.dylib' : 'libkit.so');

const cc = () => process.env.NATIVE_CC ?? (process.platform === 'win32' ? 'x86_64-w64-mingw32-clang' : 'clang');
const arch = () => process.env.NATIVE_ARCH ? [`-march=${process.env.NATIVE_ARCH}`]
  : process.arch === 'arm64' ? ['-mcpu=native'] : ['-march=x86-64-v3'];

export function buildNative() {
  mkdirSync(NATIVE, { recursive: true });
  const { c } = writeKitC(join(root, 'dist'));
  execFileSync(cc(), ['-O3', ...arch(), '-ffast-math', '-fPIC', '-shared', '-Wall', '-Werror', '-o', LIB, c], { stdio: 'inherit' });
  const h = join(NATIVE, 'kit.h');
  writeFileSync(h, header(readFileSync(c, 'utf8')));
  execFileSync(cc(), ['-fsyntax-only', '-Wall', '-Werror', '-x', 'c', h], { stdio: 'inherit' });   // it stands on its own
  return LIB;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(`built ${buildNative()}`);
