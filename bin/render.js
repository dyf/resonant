#!/usr/bin/env node
/**
 * Render a score to a WAV file, headless (docs/headless.md):
 *
 *   node bin/render.js score.json -o out.wav [--backend cpu|gpu] [--stems dir] [--rate 48000]
 *                                             [--seconds s] [--seed n] [--pcm16]
 *
 * Runs the engine the page runs (dist/runtime/engine-page.mjs, runtime/engine/page.cpp: npm run runtime).
 * --backend gpu (or a piece's own backend: gpu) needs Dawn's WebGPU for Node (npm install webgpu).
 */
import { existsSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { wavBytes } from '../src/core/wav.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const MOD = join(ROOT, 'dist', 'runtime', 'engine-page.mjs');
const { values: o, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    out: { type: 'string', short: 'o' }, backend: { type: 'string' }, stems: { type: 'string' },
    rate: { type: 'string' }, seconds: { type: 'string' }, seed: { type: 'string' }, pcm16: { type: 'boolean' },
    help: { type: 'boolean', short: 'h' },
  },
});
if (o.help || positionals.length !== 1) {
  console.log('usage: node bin/render.js score.json -o out.wav [--backend cpu|gpu] [--stems dir] [--rate 48000] [--seconds s] [--seed n] [--pcm16]');
  process.exit(o.help ? 0 : 1);
}
const fail = (why) => { console.error(why); process.exit(1); };

const score = JSON.parse(readFileSync(positionals[0], 'utf8'));
if (o.backend) score.backend = o.backend;
if (o.seconds) score.seconds = +o.seconds;
const rate = +(o.rate ?? score.rate ?? 48000), seed = +(o.seed ?? score.seed ?? 1);
const wantsGpu = score.backend === 'gpu' || Object.values(score.kit ?? {}).some((k) => k.backend === 'gpu');
if (!existsSync(MOD)) fail('no built engine: run npm run runtime first');

// the GPU: Dawn as navigator.gpu, which the engine's WebGPU (emdawnwebgpu) asks for, set before the engine loads
if (wantsGpu) {
  let mod;
  try { mod = await import('webgpu'); } catch { fail('--backend gpu needs Dawn for Node: npm install webgpu'); }
  Object.assign(globalThis, mod.globals);
  Object.defineProperty(globalThis, 'navigator', { value: { gpu: mod.create([]) }, configurable: true });
}
const rt = await (await import(pathToFileURL(MOD).href)).default();
const str = (s, fn) => { const p = rt.stringToNewUTF8(s); try { return fn(p); } finally { rt._free(p); } };
const tick = () => new Promise((r) => setTimeout(r, 1));
const page = rt._pg_new(rate, seed, 1);
/** A step's answer (1 more, 0 done); -1 is the score's error. */
const check = (r) => { if (r < 0) fail(rt.UTF8ToString(rt._pg_error())); return r; };

if (wantsGpu) {
  rt._pg_gpu_open(page);
  while (rt._pg_gpu_state(page) === 0) await tick();
  if (rt._pg_gpu_state(page) !== 1) fail(`no usable GPU: ${rt.UTF8ToString(rt._pg_gpu_name(page))}`);
  console.error(`GPU: ${rt.UTF8ToString(rt._pg_gpu_name(page))}${rt._pg_gpu_software(page) ? ' (software)' : ''}`);
}

const t0 = performance.now();
const r = str(JSON.stringify(score), (s) => rt._pg_off_new(page, s, rate, seed, o.stems ? 1 : 0));
if (!r) fail(rt.UTF8ToString(rt._pg_error()));
while (check(rt._pg_off_advance(r))) {
  while (rt._pg_gpu_reading(page) > 0) {
    await tick();
    if (rt._pg_gpu_reading(page) === 0 && !check(rt._pg_off_again(r))) break;
  }
  check(rt._pg_off_mix(r));
}
check(rt._pg_off_finish(r));
const err = rt.UTF8ToString(rt._pg_gpu_error(page));
if (err) fail(`the GPU: ${err}`);

const n = rt._pg_off_length(r), copy = (p) => new Float32Array(rt.HEAPU8.buffer, p, n).slice();
const secs = n / rate, wall = (performance.now() - t0) / 1000;
const out = o.out ?? positionals[0].replace(/\.json$/i, '') + '.wav';
writeFileSync(out, wavBytes([copy(rt._pg_off_left(r)), copy(rt._pg_off_right(r))], rate, { pcm16: o.pcm16 }));
console.error(`${out}: ${secs.toFixed(2)} s rendered in ${wall.toFixed(2)} s (${(secs / wall).toFixed(1)}x real time)`);
if (o.stems) {
  mkdirSync(o.stems, { recursive: true });
  const names = [];
  for (let i = 0; i < rt._pg_off_stems(r); i++) {
    const p = rt.UTF8ToString(rt._pg_off_stem_name(r, i));
    names.push(p);
    writeFileSync(join(o.stems, `${p}.wav`), wavBytes([copy(rt._pg_off_stem(r, i))], rate, { pcm16: o.pcm16 }));
  }
  console.error(`stems in ${o.stems}: ${names.join(', ')}`);
}
const unders = rt._pg_off_unders(r);
if (unders) console.error(`warning: ${unders} GPU batches came late`);
rt._pg_off_free(r);
process.exit(0);
