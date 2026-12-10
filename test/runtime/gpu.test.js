/**
 * The C++ GPU host (runtime/src/gpu.cpp, under Emscripten on emdawnwebgpu) against src/core/gpu.js, both on Node's
 * Dawn (the webgpu package) and the same GPU (docs/native.md, module 10). Same WGSL, same device, same inputs: every
 * batch's samples and state read back must match bit for bit —
 *   each grid instrument alone (a stroke, then ringing); the whole kit with the kick's modal kernel in one dispatch;
 *   a voice released mid-way (the kit rebuilt, the others' state carried across); a step-length change (retime);
 *   a state written in (the hand-over from the modes).
 * Skipped without the webgpu package, without a GPU, or without the runtime's GPU build (npm run runtime).
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { defaultsFor } from '../../src/instruments/controls.js';
import { kick } from '../../src/instruments/kick.js';
import { buildGrid } from '../../src/engine/grid.js';
import { layout, makeExcitation, packParams, addHit } from '../../src/engine/params.js';
import { kickLayout, kickRestState, kickEvents } from '../../src/kick/wgsl.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
let why = existsSync(MOD) ? null : 'needs the runtime built by Emscripten: npm run runtime';
let api = null, GpuEngine = null, rt = null;
if (!why) {
  try {
    const mod = await import('webgpu');
    Object.assign(globalThis, mod.globals);
    api = mod.create([]);
    ({ GpuEngine } = await import('../../src/core/gpu.js'));
  } catch { why = "needs Dawn for Node: npm install webgpu"; }
}
if (!why && !(await api.requestAdapter())) why = 'no GPU adapter';
if (!why) {
  Object.defineProperty(globalThis, 'navigator', { value: { gpu: api }, configurable: true });   // emdawnwebgpu's WebGPU
  rt = await (await import('file://' + MOD.replace(/\\/g, '/'))).default();
  if (!rt._rs_gpu_open) why = 'the runtime was built without its GPU (RESONANT_NO_GPU)';
}
const skip = why ?? false;

const tick = () => new Promise((r) => setTimeout(r, 1));
async function until(f, what, ms = 30000) {
  const t0 = Date.now();
  while (!f()) { if (Date.now() - t0 > ms) throw new Error(`timed out waiting for ${what}`); await tick(); }
}
const specIndex = (id) => { for (let s = 0; s < rt._rs_spec_count(); s++) if (rt.UTF8ToString(rt._rs_spec_id(s)) === id) return s; return -1; };
const bits = (a) => new Uint32Array(Float32Array.from(a).buffer);
function same(a, b, what) {
  assert.equal(a.length, b.length, `${what}: length`);
  const x = bits(a), y = bits(b);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) assert.fail(`${what}: word ${i} of ${x.length}: ${a[i]} (JavaScript) vs ${b[i]} (C++)`);
}
/** Copy floats or bytes into the module's heap for one call. */
function withHeap(arrays, f) {
  const ptrs = arrays.map((a) => { const u8 = new Uint8Array(a.buffer, a.byteOffset, a.byteLength), p = rt._malloc(Math.max(4, u8.length)); rt.HEAPU8.set(u8, p); return p; });
  try { return f(...ptrs); } finally { ptrs.forEach((p) => rt._free(p)); }
}

let js = null;
/** Both hosts, opened once. */
async function open() {
  if (js) return js;
  js = await GpuEngine.create(api);
  rt._rs_gpu_open();
  await until(() => rt._rs_gpu_ready() !== 0, 'the C++ host to open');
  assert.equal(rt._rs_gpu_ready(), 1, rt.UTF8ToString(rt._rs_gpu_info()));
  const [, WG, sg] = rt.UTF8ToString(rt._rs_gpu_info()).split('|');
  assert.equal(+WG, js.WG, 'threads per workgroup');
  assert.equal(sg === '1', js.subgroups, 'subgroups');
  return js;
}

/** A grid voice on both hosts: { j: the JS kernel, h: the C++ handle, spec, grid, ex (one per host), P, K, fs, lay }. */
async function gridVoice(spec, G) {
  const ui = defaultsFor(spec), fs = 48000;
  const R = (spec.grid.gpu.R * G) / spec.grid.gpu.G, grid = buildGrid(spec, G, R, { shape: 'round' });
  const j = await js.addVoice(spec, grid);
  const sh = rt.stringToNewUTF8('round'), h = rt._rs_gpu_add_voice(specIndex(spec.id), G, R, sh);
  rt._free(sh);
  if (spec.coupling?.kind === 'stretch') { js.setAiry(null, j); rt._rs_gpu_set_airy(h); }
  const K = spec.steps(ui, fs, R), P = spec.setParams(ui, fs, K, R);
  const exs = [makeExcitation(), makeExcitation()];
  for (const ex of exs) {
    ex.mk = grid.ix[grid.ix.length >> 1]; ex.frad = 0.05 * R;
    addHit(ex, { x: G / 2 + 1.3, y: G / 2 - 2.1, w: 0.06 * R, amp: spec.hit.amp, durS: 24 }, 3);
  }
  return { j, h, spec, grid, exs, P, K, fs, lay: layout(spec), out: [[], []] };
}
/** One batch of k samples for a grid voice on both hosts (inside a frame each, or a frame of its own). */
function batchGrid(v, k) {
  const ok = js.dispatch(v.j, k, { ex: v.exs[0], P: v.P, K: v.K, fs: v.fs }, {
    samples: (s) => v.out[0].push({ s }), vis: (x) => { v.out[0].at(-1).st = [...x.u, ...x.prev, ...x.e]; },
  });
  const block = new ArrayBuffer(v.lay.size);
  packParams(v.spec, v.lay, v.exs[1], v.P, v.K, k, v.fs, new Float32Array(block), new Uint32Array(block));
  const okc = withHeap([new Uint8Array(block)], (p) => rt._rs_gpu_dispatch(v.h, k, p, block.byteLength, v.fs));
  assert.equal(!!okc, ok, `${v.spec.id}: both hosts take the batch, or neither`);
}
/** A modal kick on both hosts. */
async function kickVoice() {
  const fs = 48000, m = kick.build({ ...defaultsFor(kick), tension: 0.3 }, fs);
  const j = await js.addModalVoice('kick');
  const lay = js.loadModal(j, m, kickRestState(kickLayout(m)));
  const n = rt.stringToNewUTF8('kick'), kd = rt.stringToNewUTF8('drum2'), h = rt._rs_gpu_add_modal(n, kd);
  rt._free(n); rt._free(kd);
  const st = kickRestState(kickLayout(m));
  withHeap([lay.floats, lay.indices, st], (f, i, s) => rt._rs_gpu_load_modal(h, f, lay.floats.length, i, lay.indices.length, s, st.length));
  return { j, h, m, fs, name: 'kick', out: [[], []] };
}
function batchKick(v, k, events) {
  const ok = js.dispatchModal(v.j, k, events, { beater: kick.beater(0.6) }, {
    samples: (s) => v.out[0].push({ s }), vis: (x) => { v.out[0].at(-1).st = [...x]; },
  });
  if (!ok) return;
  const block = new Uint8Array(v.j.block.buffer ?? v.j.block);
  withHeap([block], (p) => rt._rs_gpu_dispatch(v.h, k, p, block.byteLength, v.fs));
}
/** Wait for both hosts, then collect the C++ batches. */
async function settle(voices) {
  await js.settle();
  await until(() => rt._rs_gpu_reading() === 0, 'the C++ host\'s batches');
  for (const v of voices) {
    while (rt._rs_gpu_batches(v.h)) {
      const n = rt._malloc(4), get = (f) => { const p = f(v.h, n); return Float32Array.from(new Float32Array(rt.HEAPU8.buffer, p, rt.HEAPU32[n >> 2])); };
      v.out[1].push({ s: get(rt._rs_gpu_samples), st: get(rt._rs_gpu_state) });
      rt._free(n); rt._rs_gpu_pop(v.h);
    }
  }
  const errs = Array.from({ length: rt._rs_gpu_errors() }, (_, i) => rt.UTF8ToString(rt._rs_gpu_error(i)));
  assert.deepEqual(errs, [], 'the C++ host\'s device errors');
}
function compare(v, from = 0) {
  assert.equal(v.out[1].length, v.out[0].length, `${v.name ?? v.spec.id}: batches delivered`);
  for (let b = from; b < v.out[0].length; b++) {
    same(v.out[0][b].s, v.out[1][b].s, `${v.name ?? v.spec.id} batch ${b}: samples`);
    same(v.out[0][b].st, v.out[1][b].st, `${v.name ?? v.spec.id} batch ${b}: state`);
  }
  return v.out[0].length;
}
// the JavaScript rebuilds its kit asynchronously (and takes no batch meanwhile); the C++ at once
const release = async (v) => { js.release(v.j); rt._rs_gpu_release(v.h); await js.kit.building; };

for (const spec of Object.values(INSTRUMENTS)) {
  test(`GPU hosts match: ${spec.id} alone`, { skip }, async () => {
    await open();
    assert.equal(rt._rs_gpu_max_grid(specIndex(spec.id)), js.maxGrid(spec), 'the largest grid');
    const v = await gridVoice(spec, Math.min(spec.grid.gpu.G, js.maxGrid(spec)));
    try {
      for (let b = 0; b < 6; b++) { batchGrid(v, 384); await settle([v]); }
      compare(v);
      // something to hear: the stroke rings
      assert.ok(v.out[0].some((x) => x.s.some((y) => y !== 0)), `${spec.id}: silent`);
    } finally { await release(v); }
  });
}

test('GPU hosts match: the whole kit in one dispatch, a voice released, a step change, a state written in', { skip }, async () => {
  await open();
  const grid = [];
  for (const spec of Object.values(INSTRUMENTS)) grid.push(await gridVoice(spec, Math.min(spec.grid.gpu.G, js.maxGrid(spec))));
  const kv = await kickVoice(), all = [...grid, kv];
  const frame = (k, events) => { js.beginFrame(); rt._rs_gpu_begin(); for (const v of grid) batchGrid(v, k); batchKick(kv, k, events); js.endFrame(); rt._rs_gpu_end(); };
  try {
    frame(256, kickEvents({ sAt: 10, sV: kick.speed(1) }));
    for (let i = 0; i < 3; i++) { await settle(all); frame(256, []); }
    await settle(all);
    for (const v of all) compare(v);
    // the snare goes: the kit is rebuilt, the others keep ringing from where they were
    const snare = grid.find((v) => v.spec.id === 'snare');
    await release(snare); grid.splice(grid.indexOf(snare), 1); all.splice(all.indexOf(snare), 1);
    for (let i = 0; i < 3; i++) { frame(256, []); await settle(all); }
    for (const v of all) compare(v);
    // a step-length change on the drum, then a state written into the cymbal
    const drum = grid.find((v) => v.spec.id === 'drum'), cym = grid.find((v) => v.spec.id === 'cymbal');
    js.retime(1.25, drum.j); rt._rs_gpu_retime(drum.h, 1.25);
    const NN = cym.grid.NN, cur = new Float32Array(NN), prev = new Float32Array(NN);
    for (const c of cym.grid.ix) { cur[c] = 1e-4 * Math.sin(c * 0.37); prev[c] = 0.9 * cur[c]; }
    js.writeState({ cur, prev, r: 0.01, vk: -1 }, cym.j);
    withHeap([cur, prev], (c, p) => rt._rs_gpu_write_state(cym.h, c, p, 0, 0.01, -1));
    for (let i = 0; i < 3; i++) { frame(256, []); await settle(all); }
    for (const v of all) compare(v);
  } finally { for (const v of all) await release(v); }
});
