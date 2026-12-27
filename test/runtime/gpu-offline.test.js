/**
 * The offline renderer with GPU voices against the same score on CPU voices, both on the engine
 * (runtime/src/gpu_voices.cpp on Node's Dawn, and runtime/src/voices.cpp) (docs/native.md, module 10; this was the
 * browser harness's test_offline, and the voice-level half of its GPU tests). Every piece alone, after a rest, the
 * strings, and the kit with gestures and settings mid-score: no GPU voice falls behind, every stem sounds where the
 * CPU's does and as loud. The linear pieces (the drum, the two-head drums, the strings) must also follow the CPU
 * sample by sample, within a tolerance; the cymbals and the hi-hat are nonlinear (contact, the
 * crash), so their samples part ways as they ring, and only where and how loud they sound is compared (as for the\n * kit's score, whose rebuilds and retunings land on each backend's own batch). The grid
 * pieces are given one grid on both backends.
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
/** A linear piece's largest difference may be at most this much of its peak. */
const FOLLOWS = { drum: 1e-4, kick: 1e-2, tom1: 1e-2, floor: 3e-2, guitar: 2e-2, bass: 0.15 };

async function compare(name, score, { seed = score.seed ?? 1, follow = true } = {}) {
  const g = await onGpu(score, seed), c = onCpu(score, seed);
  // the renderers wait for every batch, so a ring running dry is a voice's own clock gone wrong
  assert.equal(g.unders, 0, `${name}: GPU voices fell behind`);
  assert.deepEqual(Object.keys(g.stems).sort(), Object.keys(c.stems).sort(), `${name}: stems`);
  for (const [p, x] of Object.entries(c.stems)) {
    const y = g.stems[p], what = `${name}: ${p}`;
    assert.ok(peakOf(x) > 0 && peakOf(y) > 0, `${what}: silent`);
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
const settingsFor = (p) => (p === 'hihat' ? HATS : ['drum', 'crash', 'ride'].includes(p) ? GRID : {});

for (const piece of ['drum', 'crash', 'ride', 'hihat', 'kick', 'tom1']) {
  test(`GPU voices sound as the CPU's: ${piece} alone`, { skip, timeout: 300000 }, async () => {
    await compare(piece, { seconds: 1, seed: 2, kit: { [piece]: settingsFor(piece) }, events: [hit(0.01, piece), hit(0.3, piece, 0.6)] });
  });
}

test('GPU voices sound as the CPU\'s: strokes and notes after a rest (the voices asleep)', { skip, timeout: 300000 }, async () => {
  await compare('rest', {
    seconds: 2.2, seed: 3, kit: { tom1: {}, bass: {}, drum: GRID, ride: GRID },
    events: [hit(1.5, 'tom1'), hit(1.6, 'drum'), { t: 1.7, piece: 'bass', gesture: 'note', on: true, pitch: 33, vel: 0.9 }, hit(1.8, 'ride', 0.8)],
  });
});

test('GPU voices sound as the CPU\'s: the strings', { skip, timeout: 300000 }, async () => {
  await compare('strings', {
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

test('GPU voices sound as the CPU\'s: physical values given by name', { skip, timeout: 600000 }, async () => {
  const note = (t, piece, pitch) => ({ t, piece, gesture: 'note', on: true, pitch, vel: 0.9 });
  const strings = { neckHz: [90, 300], aperture: 0.02, blend: 0.3, lossOvertone: 0.02, handAt: 0.12, handAngle: 1.2, coil: [3000, 2], direct: 1 };
  await compare('strings by name', {
    seconds: 1, seed: 4,
    kit: { bass: { physics: { ...strings, tension: [150, 180, 200, 220], openHz: [36.7, 55, 73.4, 98] } }, guitar: { physics: { ...strings, stiffness: [2e-4, 1e-4, 1e-4, 2e-4, 6e-5, 3e-5] } } },
    events: [note(0.01, 'bass', 28), note(0.3, 'bass', 38), note(0.05, 'guitar', 40), note(0.1, 'guitar', 64)],
  });
  const plate = { stiff: 1.2, bell: 0.3, rim: 0.4, uneven: 0.25, spot: 0.1, ring: 8, speed: 7, high: 2 };
  await compare('cymbals by name', {
    seconds: 1, seed: 4,
    kit: { crash: { ...GRID, physics: plate }, ride: { ...GRID, physics: { ...plate, felt: 0.003 } }, hihat: { ...HATS, physics: { ...plate, tilt: 2, clamp: 0.14, late: 0.3 } } },
    events: [hit(0.01, 'crash'), hit(0.01, 'ride'), hit(0.01, 'hihat'), hit(0.4, 'hihat', 0.5)],
  });
});

// what the browser harness checked kernel by kernel (test/browser, before step 4): a buried kick with a port, the
// toms' close mic as strokes land in different places, the floor tom, a slapped bass rattling on its frets, a hard
// vertical pick, and the ride handed between its modes and the grid by its crash and the finger
test('GPU voices sound as the CPU\'s: the corners the kernels have', { skip, timeout: 900000 }, async () => {
  await compare('corners', {
    seconds: 1.6, seed: 5,
    kit: { kick: { port: 6 }, tom1: { kmic: 'top' }, floor: {}, bass: { hand: 'slap', action: 0.1 }, guitar: { hand: 'pick', action: 0.05 }, ride: GRID },
    events: [
      { t: 0, piece: 'kick', gesture: 'press', on: true, u: [0, 0] }, hit(0.01, 'kick', 0.9), { t: 0.3, piece: 'kick', gesture: 'press', on: false },
      hit(0.05, 'tom1', 1, { u: [0.6, 0.2] }), hit(0.35, 'tom1', 0.8, { u: [-0.1, -0.5] }), hit(0.6, 'tom1', 0.9, { u: [0, 0] }),
      hit(0.1, 'floor', 1),
      { t: 0.05, piece: 'bass', gesture: 'note', on: true, pitch: 31, vel: 1 }, { t: 0.5, piece: 'bass', gesture: 'note', on: false, pitch: 31 },
      { t: 0.2, piece: 'guitar', gesture: 'note', on: true, pitch: 43, vel: 1 },
      hit(0.02, 'ride', 0.8),
      { t: 0.5, piece: 'ride', gesture: 'press', on: true, u: [0.3, 0.2] }, { t: 0.7, piece: 'ride', gesture: 'press', on: false },
      hit(1.0, 'ride', 0.7),
    ],
  });
});

test('GPU voices sound as the CPU\'s: the kit with gestures and settings mid-score', { skip, timeout: 900000 }, async () => {
  await compare('drums', {
    seconds: 1.6, seed: 11, master: { volume: 0.5, room: 0.3 },
    kit: { snare: { tension: 0.3 }, hihat: { ...HATS, pedal: 0.2 }, drum: { ...GRID, shape: 'star', mic: [0.1, -0.2] }, ride: { ...GRID, hard: 0.2 }, kick: { kmic: 'front' }, tom1: {} },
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
      { t: 0.65, piece: 'drum', set: { mic: [-0.3, 0.3] } }, hit(0.7, 'snare', 0.5),
      { t: 0.95, piece: 'drum', gesture: 'press', on: true, u: [0, 0] }, { t: 1.1, piece: 'drum', gesture: 'press', on: false },
      { t: 1.2, piece: 'snare', set: { tension: 0.5 } }, hit(1.25, 'snare'), hit(1.3, 'hihat', 0.9),
    ],
  }, { follow: false });   // (the snare is on the CPU in both: it has no GPU engine.) Rebuilds and retunings land on each backend's own batch: where and how loud only
});
