/**
 * The offline renderer with GPU voices against the same score on CPU voices, both on the engine
 * (runtime/src/gpu_voices.cpp on Node's Dawn, and runtime/src/offline.cpp) (docs/native.md, module 10; this was the
 * browser harness's test_offline, and the voice-level half of its GPU tests). Every grid piece alone, after a rest, and
 * the kit with gestures and settings mid-score: no GPU voice falls behind, every stem sounds where the
 * CPU's does and as loud. The drum is linear, and must also follow the CPU
 * sample by sample, within a tolerance; the cymbals and the hi-hat are nonlinear (contact, the
 * crash), so their samples part ways as they ring, and only where and how loud they sound is compared (as for the
 * kit's score, whose rebuilds land on each backend's own batch). The grid
 * pieces are given one grid on both backends. The other pieces have no GPU engine: in a score for the GPU they play on
 * the CPU, the very same samples.
 * Skipped without the webgpu package, without a GPU, or without the runtime's GPU build (npm run runtime).
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { gpuSkip, openGpu, until } from './gpu-helpers.js';
import { rt } from '../engine.js';

const skip = gpuSkip;
const RATE = 48000;

function read(o) {
  try {
    const err = rt.UTF8ToString(rt._rs_rendered_error(o));
    if (err) throw new Error(err);
    const n = rt._rs_rendered_length(o), f32 = (p) => new Float32Array(rt.HEAPU8.buffer, p, n).slice(), stems = {};
    for (let i = 0; i < rt._rs_rendered_stems(o); i++) stems[rt.UTF8ToString(rt._rs_rendered_stem_name(o, i))] = f32(rt._rs_rendered_stem(o, i));
    return { left: f32(rt._rs_rendered_left(o)), right: f32(rt._rs_rendered_right(o)), stems, unders: rt._rs_rendered_unders(o) };
  } finally { rt._rs_rendered_free(o); }
}
/** The score on GPU voices, its messages over the wire (as the page's are). */
async function onGpu(score, seed) {
  await openGpu();
  const sp = rt.stringToNewUTF8(JSON.stringify({ ...score, backend: 'gpu' }));
  let h;
  try { h = rt._rs_goff_new(sp, RATE, seed, 1, 1); } finally { rt._free(sp); }
  while (rt._rs_goff_advance(h)) {
    while (rt._rs_gpu_reading() > 0) {
      await until(() => rt._rs_gpu_reading() === 0, 'the GPU\'s batches');
      if (!rt._rs_goff_again(h)) break;
    }
    rt._rs_goff_mix(h);
  }
  const r = read(rt._rs_goff_finish(h));
  assert.equal(rt._rs_gpu_errors(), 0, 'device errors');
  return r;
}
function onCpu(score, seed) {
  const sp = rt.stringToNewUTF8(JSON.stringify({ ...score, backend: 'cpu' }));
  try { return read(rt._rs_offline_render(sp, RATE, seed, 1, 0)); } finally { rt._free(sp); }
}

const peakOf = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
const rmsOf = (x) => Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length);
const onset = (x) => { const p = peakOf(x); return x.findIndex((v) => Math.abs(v) > 0.05 * p); };
/** The linear piece's largest difference may be at most this much of its peak. */
const FOLLOWS = { drum: 1e-4 };
const GRIDS = ['drum', 'crash', 'ride', 'hihat'];

async function compare(name, score, { seed = score.seed ?? 1, follow = true } = {}) {
  const g = await onGpu(score, seed), c = onCpu(score, seed);
  // the renderers wait for every batch, so a ring running dry is a voice's own clock gone wrong
  assert.equal(g.unders, 0, `${name}: GPU voices fell behind`);
  assert.deepEqual(Object.keys(g.stems).sort(), Object.keys(c.stems).sort(), `${name}: stems`);
  for (const [p, x] of Object.entries(c.stems)) {
    const y = g.stems[p], what = `${name}: ${p}`;
    assert.ok(peakOf(x) > 0 && peakOf(y) > 0, `${what}: silent`);
    if (!GRIDS.includes(p)) { assert.ok(y.every((v, i) => v === x[i]), `${what}: on the CPU in both, but not the same samples`); continue; }
    assert.ok(Math.abs(onset(y) - onset(x)) <= 0.002 * RATE, `${what}: starts at sample ${onset(y)} on the GPU, ${onset(x)} on the CPU`);
    const ratio = rmsOf(y) / rmsOf(x);
    assert.ok(ratio > 0.85 && ratio < 1.15, `${what}: the GPU's RMS is ${ratio.toFixed(3)} of the CPU's`);
    if (follow && FOLLOWS[p]) {
      const d = y.reduce((m, v, i) => Math.max(m, Math.abs(v - x[i])), 0);
      assert.ok(d <= FOLLOWS[p] * peakOf(x), `${what}: the largest difference is ${(d / peakOf(x)).toExponential(2)} of the peak`);
    }
  }
}
const hit = (t, piece, vel = 1, more = {}) => ({ t, piece, gesture: 'strike', vel, ...more });
const GRID = { gridSize: { cpu: 48, gpu: 48 } }, HATS = { gridSize: { cpu: 72, gpu: 72 } };   // (two cymbals: at least 72)
const settingsFor = (p) => (p === 'hihat' ? HATS : GRID);

for (const piece of GRIDS) {
  test(`GPU voices sound as the CPU's: ${piece} alone`, { skip, timeout: 300000 }, async () => {
    await compare(piece, { seconds: 1, seed: 2, kit: { [piece]: settingsFor(piece) }, events: [hit(0.01, piece), hit(0.3, piece, 0.6)] });
  });
}

test('GPU voices sound as the CPU\'s: strokes after a rest (the voices asleep)', { skip, timeout: 300000 }, async () => {
  await compare('rest', {
    seconds: 2.2, seed: 3, kit: { drum: GRID, ride: GRID },
    events: [hit(1.6, 'drum'), hit(1.8, 'ride', 0.8)],
  });
});

test('GPU voices sound as the CPU\'s: physical values given by name', { skip, timeout: 600000 }, async () => {
  const plate = { stiff: 1.2, bell: 0.3, rim: 0.4, uneven: 0.25, spot: 0.1, ring: 8, speed: 7, high: 2 };
  await compare('cymbals by name', {
    seconds: 1, seed: 4,
    kit: { crash: { ...GRID, physics: plate }, ride: { ...GRID, physics: { ...plate, felt: 0.003 } }, hihat: { ...HATS, physics: { ...plate, tilt: 2, clamp: 0.14, late: 0.3 } } },
    events: [hit(0.01, 'crash'), hit(0.01, 'ride'), hit(0.01, 'hihat'), hit(0.4, 'hihat', 0.5)],
  });
});

// the ride crashed and held by the finger
test('GPU voices sound as the CPU\'s: a finger on a ringing ride', { skip, timeout: 900000 }, async () => {
  await compare('finger', {
    seconds: 1.6, seed: 5, kit: { ride: GRID },
    events: [
      hit(0.02, 'ride', 0.8),
      { t: 0.5, piece: 'ride', gesture: 'press', on: true, u: [0.3, 0.2] }, { t: 0.7, piece: 'ride', gesture: 'press', on: false },
      hit(1.0, 'ride', 0.7),
    ],
  });
});

test('GPU voices sound as the CPU\'s: the kit with gestures and settings mid-score', { skip, timeout: 900000 }, async () => {
  await compare('drums', {
    seconds: 1.6, seed: 11, master: { volume: 0.5, room: 0.3 },
    kit: { snare: { tension: 0.3 }, hihat: { ...HATS, pedal: 0.2 }, drum: { ...GRID, shape: 'star', mic: [0.1, -0.2] }, ride: { ...GRID, hard: 0.2 }, kick: { kmic: 'front' }, tom1: {}, bass: {}, guitar: {} },
    events: [
      hit(0, 'snare', 0.9), hit(0.02, 'drum', 1, { u: [0.1, 0.05] }), hit(0.03, 'ride', 0.7, { where: [0.5, 0.2] }), hit(0.04, 'kick'), hit(0.3, 'tom1', 0.9),
      { t: 0.05, piece: 'bass', gesture: 'note', on: true, pitch: 40, vel: 0.9 }, { t: 0.8, piece: 'bass', gesture: 'note', on: false, pitch: 40 },
      { t: 0.1, piece: 'guitar', gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9 },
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
      { t: 0.65, piece: 'drum', set: { mic: [-0.3, 0.3] } }, hit(0.7, 'snare', 0.5),
      { t: 0.95, piece: 'drum', gesture: 'press', on: true, u: [0, 0] }, { t: 1.1, piece: 'drum', gesture: 'press', on: false },
      { t: 1.2, piece: 'snare', set: { tension: 0.5 } }, hit(1.25, 'snare'), hit(1.3, 'hihat', 0.9),
    ],
  }, { follow: false });   // rebuilds land on each backend's own batch: where and how loud only
});
