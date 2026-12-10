/**
 * Dawn, the WebGPU the C++ runtime's GPU host runs on (docs/native.md, module 10), fetched once into .deps/ (in
 * this checkout: nothing installed for the machine or the user), pinned and checked by hash:
 *
 *   native (Windows x64)  mmozeiko/build-dawn's webgpu_dawn.dll with its import library and webgpu.h: the C API,
 *                         so llvm-mingw links it (google/dawn's own Windows release is a static MSVC library,
 *                         whose C++ inside the MinGW toolchain cannot link)
 *   Emscripten            google/dawn's emdawnwebgpu package (an Emscripten port: --use-port), WebGPU on the
 *                         page's navigator.gpu, or Node's (the webgpu package) in the tests
 *
 *   node build/dawn.js        fetch what this machine can use; prints the folders
 *
 * build/runtime.js passes them to CMake (DAWN_DIR, EMDAWN_PORT).
 */
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync, renameSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
export const DEPS = join(root, '.deps');

export const DAWN = {
  native: {
    'win32-x64': {
      url: 'https://github.com/mmozeiko/build-dawn/releases/download/2026-12-06/dawn-x64-2026-12-06.zip',
      sha256: '4372c8a9cc1f3a871c72b3d2d6a4d1a5a09cfcea9b11b642861615feaa786be9',
      dir: 'dawn-x64-2026-12-06', inner: 'dawn-x64',
    },
  },
  emscripten: {
    url: 'https://github.com/google/dawn/releases/download/v20261209.214942/emdawnwebgpu_pkg-v20261209.214942.zip',
    sha256: 'b150acdd770b5376c4a552818518701c0713385119dc3fdd1b9a52669ac6ecec',
    dir: 'emdawnwebgpu-v20261209.214942', inner: 'emdawnwebgpu_pkg',
  },
};

async function download(url, sha256) {
  const r = await fetch(url, { redirect: 'follow' });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const buf = Buffer.from(await r.arrayBuffer());
  const got = createHash('sha256').update(buf).digest('hex');
  if (got !== sha256) throw new Error(`${url}: sha256 ${got}, pinned ${sha256}`);
  return buf;
}

/** Unzip with Python's zipfile through uv (the same everywhere; no unzip needed). */
function unzip(zip, to) {
  execFileSync('uv', ['run', '--no-project', 'python', '-I', '-m', 'zipfile', '-e', zip, to], { stdio: 'inherit' });
}

async function fetchOne(p) {
  const dest = join(DEPS, p.dir), done = join(dest, '.ok');
  if (existsSync(done)) return join(dest, p.inner);
  rmSync(dest, { recursive: true, force: true });
  const tmp = `${dest}.part`;
  rmSync(tmp, { recursive: true, force: true });
  mkdirSync(tmp, { recursive: true });
  const zip = join(tmp, 'pkg.zip');
  console.log(`fetching ${p.url}`);
  writeFileSync(zip, await download(p.url, p.sha256));
  unzip(zip, tmp);
  rmSync(zip);
  renameSync(tmp, dest);
  writeFileSync(done, p.url);
  return join(dest, p.inner);
}

/** The native Dawn for this machine: { dir, include, lib, dll }, or null where there is none pinned. */
export async function fetchDawnNative() {
  const p = DAWN.native[`${process.platform}-${process.arch}`];
  if (!p) return null;
  const dir = await fetchOne(p);
  // the build leaves out the generated dawn/dawn_version.h that webgpu.h includes: written from its commit.txt
  const ver = join(dir, 'include', 'dawn', 'dawn_version.h');
  if (!existsSync(ver)) {
    const commit = readFileSync(join(dir, 'commit.txt'), 'utf8').trim();
    mkdirSync(dirname(ver), { recursive: true });
    writeFileSync(ver, `/* written by build/dawn.js: Dawn ${commit} (mmozeiko/build-dawn leaves it out) */
#ifndef INCLUDE_DAWN_DAWN_VERSION_H_
#define INCLUDE_DAWN_DAWN_VERSION_H_
#include <stdint.h>
#define DAWN_MAKE_VERSION(major, minor) ((UINT64_C(major) << UINT64_C(40)) | UINT64_C(minor))
#define DAWN_MAJOR_VERSION 1
#define DAWN_MINOR_VERSION 0
#define DAWN_VERSION DAWN_MAKE_VERSION(DAWN_MAJOR_VERSION, DAWN_MINOR_VERSION)
#endif
`);
  }
  // and webgpu.h where everyone includes it from (<webgpu/webgpu.h>, as emdawnwebgpu has it)
  const wh = join(dir, 'include', 'webgpu', 'webgpu.h');
  if (!existsSync(wh)) { mkdirSync(dirname(wh), { recursive: true }); copyFileSync(join(dir, 'webgpu.h'), wh); }
  return { dir, include: join(dir, 'include'), lib: join(dir, 'webgpu_dawn.lib'), dll: join(dir, 'webgpu_dawn.dll') };
}

/** The emdawnwebgpu port file (for --use-port). */
export async function fetchEmdawn() {
  const dir = await fetchOne(DAWN.emscripten);
  return join(dir, 'emdawnwebgpu.port.py');
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const n = await fetchDawnNative(), e = await fetchEmdawn();
  console.log(`native: ${n ? n.dir : 'none pinned for this machine'}\nemscripten port: ${e}`);
}
