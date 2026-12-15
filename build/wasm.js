/** A clang that targets WebAssembly, for test/unit/codegen.test.js (the engine's build compiles the kernels itself:
 * runtime/CMakeLists.txt). Emscripten's own: $EMSDK's, else the first clang on PATH. */
import { join } from 'node:path';

export const wasmClang = () => (process.env.EMSDK ? join(process.env.EMSDK, 'upstream', 'bin', 'clang') : 'clang');
