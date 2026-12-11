/**
 * The offline renderer with GPU voices: src/core/offline.js (the JavaScript's voices on src/core/gpu.js) against the
 * C++ (runtime/src/gpu_voices.cpp on runtime/src/gpu.cpp, under Emscripten on emdawnwebgpu), both on Node's Dawn
 * and the same GPU (docs/native.md, module 10). Same kernels, same batches, same events in them: the mix and every
 * stem must match bit for bit. Grid voices (the modes beside them, the hand-over both ways, the hi-hat's schedule,
 * settings mid-score, a rebuild), the two-head drums (strokes, a buried stroke, a retuning that keeps the motion)
 * and the strings (notes, legato, slides, bends, chords, the strings' age mid-score).
 * Skipped without the webgpu package, without a GPU, or without the runtime's GPU build (npm run runtime).
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const MOD = join(ROOT, 'dist', 'runtime', 'runtime_test.mjs');
let why = existsSync(MOD) ? null : 'needs the runtime built by Emscripten: npm run runtime';
let api = null, GpuEngine = null, JsOffline = null, rt = null;
if (!why) {
  try {
    const mod = await import('webgpu');
    Object.assign(globalThis, mod.globals);
    api = mod.create([]);
    ({ GpuEngine } = await import('../../src/core/gpu.js'));
    ({ Offline: JsOffline } = await import('../../src/core/offline.js'));
  } catch { why = 'needs Dawn for Node: npm install webgpu'; }
}
if (!why && !(await api.requestAdapter())) why = 'no GPU adapter';
if (!why) {
  Object.defineProperty(globalThis, 'navigator', { value: { gpu: api }, configurable: true });   // emdawnwebgpu's WebGPU
  rt = await (await import('file://' + MOD.replace(/\\/g, '/'))).default();
  if (!rt._rs_goff_new) why = 'the runtime was built without its GPU (RESONANT_NO_GPU)';
}
const skip = why ?? false;

const tick = () => new Promise((r) => setTimeout(r, 1));
async function until(f, what, ms = 30000) {
  const t0 = Date.now();
  while (!f()) { if (Date.now() - t0 > ms) throw new Error(`timed out waiting for ${what}`); await tick(); }
}

let gpu = null;
async function open() {
  if (gpu) return gpu;
  gpu = await GpuEngine.create(api);
  rt._rs_gpu_open();
  await until(() => rt._rs_gpu_ready() !== 0, 'the C++ host to open');
  assert.equal(rt._rs_gpu_ready(), 1, rt.UTF8ToString(rt._rs_gpu_info()));
  return gpu;
}

async function js(score, rate, seed) {
  const r = await JsOffline.create({ wasm: readFileSync(join(ROOT, 'dist', 'kit.wasm')), meta: JSON.parse(readFileSync(join(ROOT, 'dist', 'wasm-meta.json'), 'utf8')), rate, gpu: await open(), seed });
  try { return await r.render(score, { stems: true }); } finally { r.close(); }
}
async function native(score, rate, seed) {
  await open();
  const sp = rt.stringToNewUTF8(JSON.stringify(score));
  let h;
  // the C++ over the wire, as the page's will be (test_gpu.py renders it beside the mix)
  try { h = rt._rs_goff_new(sp, rate, seed, 1, 1); } finally { rt._free(sp); }
  while (rt._rs_goff_advance(h)) {
    while (rt._rs_gpu_reading() > 0) {
      await until(() => rt._rs_gpu_reading() === 0, 'the C++ host\'s batches');
      if (!rt._rs_goff_again(h)) break;
    }
    rt._rs_goff_mix(h);
  }
  const o = rt._rs_goff_finish(h);
  try {
    const n = rt._rs_rendered_length(o), f32 = (p) => new Float32Array(rt.HEAPU8.buffer, p, n).slice();
    const stems = {};
    for (let i = 0; i < rt._rs_rendered_stems(o); i++) stems[rt.UTF8ToString(rt._rs_rendered_stem_name(o, i))] = f32(rt._rs_rendered_stem(o, i));
    return { left: f32(rt._rs_rendered_left(o)), right: f32(rt._rs_rendered_right(o)), stems, unders: rt._rs_rendered_unders(o) };
  } finally { rt._rs_rendered_free(o); }
}
function firstDiff(a, b) {
  if (a.length !== b.length) return Math.min(a.length, b.length);
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return i;
  return -1;
}
const peak = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
async function same(name, score, { rate = 48000, seed = score.seed ?? 1 } = {}) {
  score = { backend: 'gpu', ...score };
  const a = await js(score, rate, seed), b = await native(score, rate, seed);
  assert.equal(rt._rs_gpu_errors(), 0, `${name}: the C++ host's device errors`);
  // the renderers wait for every batch, so a ring running dry is a voice's own clock gone wrong
  assert.deepEqual([a.unders, b.unders], [0, 0], `${name}: GPU voices falling behind (the JavaScript's, the C++'s)`);
  assert.deepEqual(Object.keys(b.stems).sort(), Object.keys(a.stems).sort(), `${name}: stems`);
  for (const [p, x] of Object.entries(a.stems)) {
    const i = firstDiff(x, b.stems[p]);
    assert.equal(i, -1, `${name}: stem ${p} differs from sample ${i} (${x[i]} against ${b.stems[p][i]})`);
    assert.ok(peak(x) > 0, `${name}: stem ${p} is silent`);
  }
  for (const ch of ['left', 'right']) {
    const i = firstDiff(a[ch], b[ch]);
    assert.equal(i, -1, `${name}: ${ch} differs from sample ${i} (${a[ch][i]} against ${b[ch][i]})`);
  }
  return a;
}
const hit = (t, piece, vel = 1, more = {}) => ({ t, piece, gesture: 'strike', vel, ...more });

for (const piece of ['drum', 'snare', 'crash', 'ride', 'hihat', 'kick', 'tom1']) {
  test(`GPU voices match: ${piece} alone`, { skip, timeout: 300000 }, async () => {
    await same(piece, { seconds: 1, seed: 2, kit: { [piece]: {} }, events: [hit(0.01, piece), hit(0.3, piece, 0.6)] });
  });
}

test('GPU voices match: strokes and notes after a rest (the voices asleep)', { skip, timeout: 300000 }, async () => {
  await same('rest', {
    seconds: 2.2, seed: 3, kit: { tom1: {}, bass: {}, drum: {}, ride: {} },
    events: [hit(1.5, 'tom1'), hit(1.6, 'drum'), { t: 1.7, piece: 'bass', gesture: 'note', on: true, pitch: 33, vel: 0.9 }, hit(1.8, 'ride', 0.8)],
  });
});

test('GPU voices match: the strings', { skip, timeout: 300000 }, async () => {
  await same('strings', {
    seconds: 1.4, seed: 7, kit: { bass: {}, guitar: {} },
    events: [
      { t: 0, piece: 'bass', gesture: 'note', on: true, pitch: 40, vel: 0.9 },
      { t: 0.2, piece: 'bass', gesture: 'note', on: true, pitch: 43, vel: 0.8 },   // legato on the same string
      { t: 0.35, piece: 'bass', gesture: 'note', on: false, pitch: 43 },           // back to the one held under it
      { t: 0.4, piece: 'bass', gesture: 'bend', semis: 1, vib: 0.3 },
      { t: 0.5, piece: 'bass', gesture: 'note', on: true, pitch: 45, slide: true },
      { t: 0.7, piece: 'bass', gesture: 'note', on: false, pitch: 40 }, { t: 0.7, piece: 'bass', gesture: 'note', on: false, pitch: 45 },
      { t: 0.05, piece: 'guitar', gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9 },
      { t: 0.45, piece: 'guitar', gesture: 'chord', on: true, frets: [null, 3, 2, 0, 1, 0], up: true, vel: 0.6 },
      { t: 0.6, piece: 'guitar', set: { age: 0.2 } },
      { t: 0.8, piece: 'guitar', gesture: 'chord', on: false },
      { t: 0.9, piece: 'guitar', gesture: 'note', on: true, pitch: 64, vel: 0.7 },
    ],
  });
});

test('GPU voices match: the kit with gestures and settings mid-score', { skip, timeout: 900000 }, async () => {
  await same('drums', {
    seconds: 1.6, seed: 11, master: { volume: 0.5, room: 0.3 },
    kit: { snare: { tension: 0.3, mic: [0.1, -0.2] }, hihat: { pedal: 0.2 }, drum: { shape: 'star' }, ride: { hard: 0.2 }, kick: { kmic: 'front' }, tom1: {} },
    events: [
      hit(0, 'snare', 0.9), hit(0.02, 'drum', 1, { u: [0.1, 0.05] }), hit(0.03, 'ride', 0.7, { where: [0.5, 0.2] }), hit(0.04, 'kick'), hit(0.3, 'tom1', 0.9),
      { t: 0.1, piece: 'hihat', gesture: 'strike', vel: 0.8 },
      { t: 0.2, piece: 'hihat', gesture: 'pedal', value: 0.9, follow: true },
      { t: 0.25, piece: 'hihat', gesture: 'strike', u: [0.3, 0], vel: 0.6 },
      { t: 0.3, piece: 'hihat', gesture: 'foot', down: true },
      { t: 0.45, piece: 'hihat', gesture: 'foot', down: false },
      { t: 0.35, piece: 'snare', set: { tension: 0.8, damp: 0.4, hard: 0.1 } }, hit(0.4, 'snare'),
      { t: 0.5, piece: 'ride', gesture: 'press', on: true, u: [0.4, 0.1], rub: 0.5 },
      { t: 0.7, piece: 'ride', gesture: 'press', on: false },
      { t: 0.55, piece: 'drum', set: { shape: 'heart' } }, hit(0.6, 'drum', 0.8),   // a rebuild
      { t: 0.5, piece: 'kick', gesture: 'press', on: true, u: [0.1, 0] }, { t: 0.6, piece: 'kick', gesture: 'press', on: false },
      { t: 0.65, piece: 'tom1', set: { size: 12 } }, hit(0.7, 'tom1', 0.8),   // a retuning: the motion carried over
      { t: 0.65, piece: 'snare', set: { mic: [-0.3, 0.3] } }, hit(0.7, 'snare', 0.5),
      { t: 0.95, piece: 'drum', gesture: 'press', on: true, u: [0, 0] }, { t: 1.1, piece: 'drum', gesture: 'press', on: false },
      { t: 1.2, piece: 'snare', set: { tension: 0.5 } }, hit(1.25, 'snare'), hit(1.3, 'hihat', 0.9),
    ],
  });
});
