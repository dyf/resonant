#!/usr/bin/env node
/**
 * Render a score to a WAV file, headless (docs/headless.md):
 *
 *   node bin/render.js score.json -o out.wav [--backend cpu|gpu] [--stems dir] [--rate 48000]
 *                                             [--seconds s] [--seed n] [--pcm16] [--threads n]
 *
 * Runs the engine the page runs (dist/runtime/engine-page.mjs, runtime/engine/page.cpp: npm run runtime).
 * --backend gpu (or a piece's own backend: gpu) needs Dawn's WebGPU for Node (npm install webgpu).
 * --threads n (0: one per core): the CPU's voices side by side in worker threads, the same samples.
 */
import { existsSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { availableParallelism } from 'node:os';
import { Worker } from 'node:worker_threads';
import { wavBytes } from '../src/core/wav.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const MOD = join(ROOT, 'dist', 'runtime', 'engine-page.mjs');
const { values: o, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    out: { type: 'string', short: 'o' }, backend: { type: 'string' }, stems: { type: 'string' },
    rate: { type: 'string' }, seconds: { type: 'string' }, seed: { type: 'string' }, pcm16: { type: 'boolean' }, threads: { type: 'string' },
    help: { type: 'boolean', short: 'h' },
  },
});
if (o.help || positionals.length !== 1) {
  console.log('usage: node bin/render.js score.json -o out.wav [--backend cpu|gpu] [--stems dir] [--rate 48000] [--seconds s] [--seed n] [--pcm16] [--threads n]');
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
const threads = o.threads === undefined ? 1 : +o.threads || availableParallelism();
if (!(threads >= 1)) fail('--threads: a number, 1 or more (0: one per core)');
if (threads > 1 && wantsGpu) fail('--threads: the CPU\'s voices only (with --backend gpu, leave it out)');
const r = threads > 1 ? await split(threads) : str(JSON.stringify(score), (s) => rt._pg_off_new(page, s, rate, seed, o.stems ? 1 : 0));
if (threads === 1) {
  if (!r) fail(rt.UTF8ToString(rt._pg_error()));
  while (check(rt._pg_off_advance(r))) {
    while (rt._pg_gpu_reading(page) > 0) {
      await tick();
      if (rt._pg_gpu_reading(page) === 0 && !check(rt._pg_off_again(r))) break;
    }
    check(rt._pg_off_mix(r));
  }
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

/**
 * The score with its voices side by side in worker threads (src/cpu/offline-worker.js), mixed here: the same
 * samples as on one thread. The session runs twice: first without a sound, for every voice's messages and the
 * sample each was sent at; the voices then simulate whole, split among the threads, while the second run mixes
 * what they send as it comes. Gives the second run, mixed (pg_off_finish next).
 */
async function split(n) {
  const json = JSON.stringify(score);
  const make = () => {
    const x = str(json, (s) => rt._pg_off_split(s, rate, seed, o.stems ? 1 : 0));
    if (!x) fail(rt.UTF8ToString(rt._pg_error()));
    return x;
  };
  // the voices' messages, by voice, in the order they went
  const a = make(), voices = new Map();
  const take = (x, keep) => {
    const k = rt._pg_off_away_count(x);
    for (let i = 0; keep && i < k; i++) {
      const id = rt.UTF8ToString(rt._pg_off_away_id(x, i)), p = rt._pg_off_away_ptr(x, i);
      if (!voices.has(id)) voices.set(id, []);
      voices.get(id).push({ at: rt._pg_off_away_at(x, i), b: rt.HEAPU8.slice(p, p + rt._pg_off_away_len(x, i)) });
    }
    rt._pg_off_away_clear(x);
  };
  take(a, true);
  while (check(rt._pg_off_advance(a))) { take(a, true); check(rt._pg_off_skip(a)); }
  take(a, true);
  const total = rt._pg_off_total(a), end = Math.ceil(total / 128) * 128;
  rt._pg_off_free(a);

  // split among the threads, round about; each sends its samples as it goes, a step at a time
  const list = [...voices].map(([id, msgs]) => ({ id, msgs }));
  const k = Math.max(1, Math.min(n, list.length));
  const module = new WebAssembly.Module(readFileSync(join(ROOT, 'dist', 'runtime', 'engine.wasm')));
  const pending = new Map(), upto = new Array(k).fill(0);
  let wake = null, error = null;
  const workers = [];
  for (let w = 0; w < k; w++) {
    const worker = new Worker(join(ROOT, 'src', 'cpu', 'offline-worker.js'), { workerData: { module, rate } });
    worker.on('message', (d) => {
      if (d.t === 'samples') { if (!pending.has(d.id)) pending.set(d.id, []); pending.get(d.id).push(d.s); }
      else if (d.t === 'upto') upto[w] = d.n;
      else if (d.t === 'err') error = d.m;
      wake?.();
    });
    worker.on('error', (e) => { error = String(e?.stack || e); wake?.(); });
    worker.postMessage({ t: 'voices', voices: list.filter((_, i) => i % k === w), end, step: 16384 });
    workers.push(worker);
  }
  const ready = (m) => new Promise((res) => {
    const check = () => {
      if (error) fail(`a voice thread: ${error}`);
      if (Math.min(...upto) >= m) { wake = null; res(); } else wake = check;
    };
    check();
  });
  let buf = 0, cap = 0;
  const feed = (x) => {
    for (const [id, q] of pending) {
      while (q.length) {
        const s = q[0];
        if (s.length > cap) { if (buf) rt._free(buf); cap = s.length; buf = rt._malloc(cap * 4); }
        rt.HEAPF32.set(s, buf / 4);
        if (!str(id, (p) => rt._pg_off_feed(x, p, Buffer.byteLength(id), buf, s.length))) break;   // not set up yet
        q.shift();
      }
    }
  };

  // the second run, mixed as the samples come
  const b = make();
  while (check(rt._pg_off_advance(b))) {
    rt._pg_off_away_clear(b);
    await ready(Math.min(end, rt._pg_off_sample(b) + 1024));
    feed(b);
    check(rt._pg_off_mix(b));
  }
  if (buf) rt._free(buf);
  for (const w of workers) w.terminate();
  console.error(`${list.length} voices on ${k} threads`);
  return b;
}
