/**
 * The GPU's kernels against the CPU's, on the engine (runtime/src/gpu.cpp under Emscripten on Node's Dawn, and
 * runtime/src/core.cpp), generated from the same instrument definitions: the same grid, the same hits, fingers,
 * pedal and retunings must make the same sound, within a tolerance (docs/native.md, module 10; this was the
 * browser harness's test_gpu_matches_cpu). Each instrument alone; several as one kit, a voice joining mid-run (the
 * kit rebuilt, the others' state carried across); a step-length change (retime); a state written in (as the modes
 * hand over). The crash is chaotic, so it must match tightly at first and loosely after.
 * Skipped without the webgpu package, without a GPU, or without the runtime's GPU build (npm run runtime).
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { layout, makeExcitation, packParams, addHit, retime, carriesFor, rampTo } from '../../src/engine/params.js';
import { airyModes } from '../../src/engine/coupling.js';
import { probeOperators } from '../../src/modal/modes.js';
import { gpuSkip, openGpu, settle, withHeap, takeBatches } from './gpu-helpers.js';
import { rt, specIndex, withStr, cppCore } from '../engine.js';

const skip = gpuSkip;
const fs = 48000;

/** As the harness had them: a hit off-centre, then the finger rubbing, then off. */
const UI = { tension: 0.6, damp: 0.3, wash: 0.0, shape: 'round' };
const HIT = { w: 1.2, amp: 0.8, durS: 6, startS: 0 };
function scenario(instrument, G, R, ui, tol, early = null) {
  const c = G / 2;
  return { instrument, G, R, ui, mic: 0.3, tol, early, hits: [{ x: c + 5.3, y: c - 3.1, ...HIT }],
    batches: [{ k: 40 }, { k: 40, finger: [c - 4, c + 2], rub: 0.7 }, { k: 40 }] };
}
// A cymbal is heard by a microphone in the air. The GPU sums what it hears of the lows four samples at a time
// (src/engine/stick.js), which is off by a thousandth or two of the peak. The levels by octave are checked below
const HEARD = 2e-3, FIRM = 6e-3;
const CASES = {
  'drum-round': scenario('drum', 64, 28, UI, 1e-4),
  'drum-heart': scenario('drum', 64, 28, { ...UI, shape: 'heart' }, 1e-4),
  'drum-star-small': scenario('drum', 32, 14, { ...UI, shape: 'star' }, 1e-4),
  'cymbal-clean': scenario('cymbal', 64, 25.6, UI, HEARD),
  'cymbal-crash': scenario('cymbal', 64, 25.6, { ...UI, wash: 1.0 }, 1e-2, HEARD),
  'cymbal-crash-small': scenario('cymbal', 28, 12, { ...UI, wash: 1.0 }, 1e-2, HEARD),
  // the snare's wires come off the head and slap back: contact, so a looser match over the whole run
  'snare': scenario('snare', 64, 28, { ...UI, snares: 1, wires: 0.5 }, 1e-2, 1e-4),
  'snare-loose-small': scenario('snare', 32, 14, { ...UI, snares: 1, wires: 0.0 }, 1e-2, 1e-4),
  'snare-off': scenario('snare', 64, 28, { ...UI, snares: 0 }, 1e-4),
};
// a control moved while it rings: the ramped parameter glides through the batches the same way on both
CASES['drum-retuned'] = { ...scenario('drum', 64, 28, UI, 1e-4), batches: [{ k: 300 }, { k: 700, ui: { tension: 0.3 } }, { k: 500 }, { k: 400, ui: { tension: 0.75 } }, { k: 600 }] };
CASES['cymbal-retuned'] = { ...scenario('cymbal', 28, 12, UI, HEARD), batches: [{ k: 200 }, { k: 900, ui: { tension: 0.2 } }, { k: 600 }] };
// strokes as they are played: the stick on the plate as long as it wants (it bounces), in batches as long as the renderer's
for (const [name, shape, hard] of [['crash', 'crash', 1], ['ride', 'ride', 1], ['felt', 'crash', 0]])
  CASES[`cymbal-stroke-${name}`] = { ...scenario('cymbal', 64, 27.5, { ...UI, shape, size: 18, damp: 0, hard }, FIRM), hits: [{ x: 37.3, y: 28.9, w: 0.6, amp: 0.8, durS: 9600, startS: 20 }], batches: [{ k: 400 }, { k: 400 }] };
// the hi-hat: two plates, contact between facing cells, the rod carrying the top one
function hihat(G, R, ui, from, to, tol, hit = true) {
  const OPEN = 9 * 0.14, PRESS = 1.5 * 0.14, z = (p) => OPEN * (1 - p) ** 2 - p * PRESS, c = G / 2;
  return { instrument: 'hihat', G, R, ui, mic: 0.05, tol, early: null, act: { z: Math.max(0, z(from)), v: 0, T: z(from), w: from === to ? 1256.6 : 0 },   // (shut, from where they touch, as a voice starts)
    hits: hit ? [{ x: G * 0.08, y: c + 0.5, w: 1.2, amp: 0.8, durS: 6, startS: 0 }] : [],
    batches: [{ k: 40 }, { k: 40, act: { T: z(to), w: 1256.6 } }, { k: 40 }] };
}
const HH = { tension: 0.6, damp: 0.3, wash: 0.0 };
// open, the top moves as a whole on its felt as well as bending: its slow drift rounds a little differently in each
CASES['hihat-open-hit'] = hihat(32, 15.5, HH, 0, 0, 5e-3);
// pressed together the free rims chatter, and that is chaotic (the more so with the crash on): the two runs'
// roundings part within 5 to 20 samples and grow to tens of per cent of the sound by the end, as two takes would.
// So these match their first samples (to 1e-5 of the peak, or less) and their level, not every sample
const chaotic = (sc, level = 0.1) => ({ ...sc, chaotic: { n: 12, tol: 1e-3, level } });
// the GPU's own grid (over 64: each plate in its workgroup), the one the hat was tuned on: a finer one would be a
// stiffer per cell plate that needs more than these fixed steps
CASES['hihat-big-chick-crash'] = chaotic(hihat(88, 42.625, { ...HH, wash: 1.0 }, 0.9, 1, 1e-2));
CASES['hihat-closed-hit'] = chaotic(hihat(32, 15.5, HH, 1, 1, 1e-3));
CASES['hihat-chick'] = hihat(32, 15.5, HH, 0, 1, 1e-3, false);
CASES['hihat-chick-crash'] = chaotic(hihat(32, 15.5, { ...HH, wash: 1.0 }, 0.9, 1, 1e-2), 0.25);   // apart from sample 20 on, by a tenth in level
// the step count changes mid-ring: the GPU's retime pass must match the CPU's (with the crash on, both restart
// the coupling's variable the same way)
for (const [name, wash] of [['cymbal-retime', 0], ['cymbal-retime-crash', 1]])
  CASES[name] = { ...scenario('cymbal', 28, 12, { ...UI, wash }, HEARD), batches: [{ k: 40 }, { k: 40, K: 3 }, { k: 40, K: 6 }, { k: 40, K: 4 }] };

/** A scenario's voice: its grid, stress modes and excitation (one for each side). */
function voice(sc) {
  const spec = INSTRUMENTS[sc.instrument], grid = buildGrid(spec, sc.G, sc.R, sc.ui);
  let airy = null;
  if (spec.coupling) {
    let L = null;
    if (spec.coupling.kind !== 'stretch') { const p = cppCore(spec); L = probeOperators(p, spec, grid).L; p.close(); }
    airy = airyModes(L, grid, spec.coupling.airyModes, spec.coupling.kind);
  }
  const fresh = () => {
    const ex = makeExcitation(); ex.mk = grid.ix[Math.floor(grid.ix.length * sc.mic)]; ex.frad = 0.05 * sc.R;
    if (sc.act) Object.assign(ex.act, sc.act);
    for (const h of sc.hits) addHit(ex, h, h.startS);
    return ex;
  };
  return { sc, spec, grid, airy, fresh, lay: layout(spec) };
}
const steer = (ex, b) => {
  if (b.act) Object.assign(ex.act, b.act);   // the pedal: a new target and rate
  ex.finger = !!b.finger;
  if (b.finger) ex.fpos = b.finger;
  if (b.rub) ex.rub = b.rub;
};
/** A scenario's controls over its batches: P(K) for the current settings; retune(ex, b, K) moves them as b says. */
function controls(v) {
  let ui = v.sc.ui;
  const P = (K) => v.spec.setParams(ui, fs, K, v.sc.R);
  return { P, retune: (ex, b, K) => { if (!b.ui) return; const prev = P(K); ui = { ...ui, ...b.ui }; rampTo(ex, v.spec, P(K), prev, fs); } };
}

/** The CPU's run of a scenario. */
function onCpu(v) {
  const core = cppCore(v.spec), ex = v.fresh(), out = [], { P, retune } = controls(v);
  core.setup(v.grid, v.sc.ui.shape); core.setAiry(v.airy);
  let K = v.spec.stepsPerSample.gpu;
  for (const b of v.sc.batches) {
    steer(ex, b);
    if (b.K && b.K !== K) {
      const st = core.getState(), prev = retime(st.cur, st.prev, b.K / K);
      core.setState({ cur: st.cur, prev, carries: carriesFor(v.spec, v.grid, st.cur, prev) }); core.retimeSticks(b.K / K); K = b.K;
    }
    retune(ex, b, K);
    out.push(...core.run(b.k, P(K), ex, K, fs));
  }
  core.close();
  return out;
}

/** A GPU voice for a scenario, in the kit. */
function gpuVoice(v) {
  const h = withStr(v.sc.ui.shape ?? 'default', (sh) => rt._rs_gpu_add_voice(specIndex(v.spec.id), v.sc.G, v.sc.R, sh));
  if (v.spec.coupling?.kind === 'stretch') rt._rs_gpu_set_airy(h);
  return { ...v, h, ex: v.fresh(), K: v.spec.stepsPerSample.gpu, ctl: controls(v), out: [] };
}
/** One batch for a GPU voice (inside a frame, or a frame of its own). */
function dispatch(g, b) {
  steer(g.ex, b);
  if (b.K && b.K !== g.K) { rt._rs_gpu_retime(g.h, b.K / g.K); g.K = b.K; }
  g.ctl.retune(g.ex, b, g.K);
  const block = new ArrayBuffer(g.lay.size);
  packParams(g.spec, g.lay, g.ex, g.ctl.P(g.K), g.K, b.k, fs, new Float32Array(block), new Uint32Array(block));
  assert.ok(withHeap([new Uint8Array(block)], (p) => rt._rs_gpu_dispatch(g.h, b.k, p, block.byteLength, fs)), `${g.spec.id}: the batch is taken`);
}

/** The largest difference over the whole run and over the first 40 samples, against the CPU's peak. */
function close(name, gpu, cpu, sc) {
  assert.equal(gpu.length, cpu.length, `${name}: samples`);
  const peak = cpu.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  assert.ok(peak > 0, `${name}: the scenario makes sound`);
  let err = 0, early = 0;
  if (sc.chaotic) {   // the samples part within a few: the first ones, and the level over the run
    const first = Math.max(...gpu.slice(0, sc.chaotic.n).map((x, i) => Math.abs(x - cpu[i])));
    assert.ok(first <= sc.chaotic.tol * peak, `${name}: the first ${sc.chaotic.n} samples differ by ${first.toExponential(3)} against a peak of ${peak.toExponential(3)}`);
    const rms = (a) => Math.sqrt(a.reduce((s, x) => s + x * x, 0) / a.length), r = rms(gpu) / rms(cpu);
    assert.ok(Math.abs(r - 1) <= sc.chaotic.level, `${name}: the GPU's level is ${r.toFixed(3)} of the CPU's`);
    return;
  }
  gpu.forEach((x, i) => { const d = Math.abs(x - cpu[i]); err = Math.max(err, d); if (i < 40) early = Math.max(early, d); });
  if (sc.early) assert.ok(early <= sc.early * peak, `${name}: the first 40 samples differ by ${early.toExponential(3)} against a peak of ${peak.toExponential(3)}`);
  assert.ok(err <= sc.tol * peak, `${name}: the largest difference is ${err.toExponential(3)} against a peak of ${peak.toExponential(3)}`);
}

for (const [name, sc] of Object.entries(CASES)) {
  test(`the GPU matches the CPU: ${name}`, { skip }, async () => {
    await openGpu();
    const v = voice(sc), g = gpuVoice(v);
    try {
      for (const b of sc.batches) { dispatch(g, b); await settle(); g.out.push(...takeBatches(g.h).flatMap((x) => [...x.s])); }
      close(name, g.out, onCpu(v), sc);
    } finally { rt._rs_gpu_release(g.h); }
  });
}

// A stroke rings on alike: rounding soon parts the two runs' waves (a stroke a millionth harder parts the CPU from itself
// as far), so this compares how loud each octave is over a tenth of a second
const OCTAVES = [[45, 90], [90, 180], [180, 355], [355, 710], [710, 1400], [1400, 2800], [2800, 5600], [5600, 11300], [11300, 20000]];
function octaves(x) {
  const N = x.length, out = OCTAVES.map(() => 0), bin = fs / N;
  for (let k = Math.ceil(45 / bin); k * bin < 20000; k++) {
    const c = 2 * Math.cos((2 * Math.PI * k) / N); let a = 0, b = 0;   // (Goertzel's)
    for (let i = 0; i < N; i++) { const y = x[i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N)) + c * a - b; b = a; a = y; }
    out[OCTAVES.findIndex(([lo, hi]) => k * bin >= lo && k * bin < hi)] += a * a + b * b - c * a * b;
  }
  return out.map((p) => 10 * Math.log10(p));
}
test('the GPU matches the CPU: how loud each octave of a stroke is', { skip }, async () => {
  await openGpu();
  for (const name of ['cymbal-stroke-crash', 'cymbal-stroke-ride']) {
    const v = voice({ ...CASES[name], batches: Array.from({ length: 12 }, () => ({ k: 400 })) }), g = gpuVoice(v);
    try {
      for (const b of v.sc.batches) { dispatch(g, b); await settle(); g.out.push(...takeBatches(g.h).flatMap((x) => [...x.s])); }
      const a = octaves(g.out), c = octaves(onCpu(v));
      a.forEach((x, i) => assert.ok(Math.abs(x - c[i]) < 0.5, `${name}, ${OCTAVES[i].join('-')} Hz: ${(x - c[i]).toFixed(2)} dB over the CPU's`));
    } finally { rt._rs_gpu_release(g.h); }
  }
});

// grids whose last cells fill a thread group only partly: a driver was seen to let that group lose a barrier, and run
// a step behind the others, when its idle threads skipped a slot (src/engine/wgsl.js IDLE)
for (const [instrument, sizes] of Object.entries({ drum: [40, 48, 56], cymbal: [28, 40, 48, 52, 56], snare: [40, 48, 56], hihat: [40, 48, 56] })) {
  test(`the GPU matches the CPU on grids of other sizes: ${instrument}`, { skip }, async () => {
    await openGpu();
    const wrong = [];
    for (const G of sizes) {
      const { spec } = voice(CASES[{ drum: 'drum-round', cymbal: 'cymbal-clean', snare: 'snare', hihat: 'hihat-open-hit' }[instrument]]);
      const base = CASES[{ drum: 'drum-round', cymbal: 'cymbal-clean', snare: 'snare', hihat: 'hihat-open-hit' }[instrument]], f = G / base.G;
      const sc = { ...base, G, R: (spec.grid.gpu.R * G) / spec.grid.gpu.G, hits: base.hits.map((h) => ({ ...h, x: h.x * f, y: h.y * f })),
        batches: base.batches.map((b) => (b.finger ? { ...b, finger: b.finger.map((x) => x * f) } : b)) };
      const v = voice(sc), g = gpuVoice(v);
      try {
        for (const b of sc.batches) { dispatch(g, b); await settle(); g.out.push(...takeBatches(g.h).flatMap((x) => [...x.s])); }
        close(`${instrument} ${G}`, g.out, onCpu(v), sc);
      } catch (e) { wrong.push(e.message); } finally { rt._rs_gpu_release(g.h); }
    }
    assert.deepEqual(wrong, []);
  });
}
// several as one kit: every GPU voice in the single kit kernel, batch i of each voice in frame i + join (a voice
// joining mid-run rebuilds the kit and moves the others' state, which must carry on unbroken)
const KITS = {
  'drum-cymbal-hihat': [CASES['drum-round'], CASES['cymbal-clean'], CASES['hihat-chick']],
  'snare-hihat-crash': [CASES.snare, CASES['hihat-open-hit'], CASES['cymbal-crash-small']],
  'join-mid-run': [CASES['drum-star-small'], { ...CASES['hihat-open-hit'], join: 1 }, { ...CASES['cymbal-retime'], join: 2 }],
  'crash-and-chick': [CASES['cymbal-crash-small'], CASES['hihat-chick-crash']],
};
for (const [name, scs] of Object.entries(KITS)) {
  test(`the GPU matches the CPU in one kit: ${name}`, { skip }, async () => {
    await openGpu();
    const vs = scs.map((sc) => ({ v: voice(sc), join: sc.join ?? 0, g: null }));
    try {
      const frames = Math.max(...vs.map((x) => x.join + x.v.sc.batches.length));
      for (let f = 0; f < frames; f++) {
        for (const x of vs) if (x.join === f) x.g = gpuVoice(x.v);
        rt._rs_gpu_begin();
        for (const x of vs) { const b = x.v.sc.batches[f - x.join]; if (b && x.g) dispatch(x.g, b); }
        rt._rs_gpu_end();
        await settle();
        for (const x of vs) if (x.g) x.g.out.push(...takeBatches(x.g.h).flatMap((y) => [...y.s]));
      }
      for (const x of vs) close(`${name}/${x.v.sc.instrument}`, x.g.out, onCpu(x.v), x.v.sc);
    } finally { for (const x of vs) if (x.g) rt._rs_gpu_release(x.g.h); }
  });
}

test('the GPU matches the CPU from a state written in (as the modes hand over)', { skip }, async () => {
  await openGpu();
  const sc = { ...CASES['cymbal-clean'], hits: [] }, v = voice(sc), NN = v.grid.NN;
  const cur = new Float32Array(NN), prev = new Float32Array(NN);
  for (const c of v.grid.ix) { const x = (c % v.grid.G) / v.grid.G - 0.5, y = Math.floor(c / v.grid.G) / v.grid.G - 0.5; cur[c] = 1e-3 * Math.cos(9 * x) * Math.cos(7 * y); prev[c] = 0.98 * cur[c]; }
  const g = gpuVoice(v);
  try {
    withHeap([cur, prev], (c, p) => rt._rs_gpu_write_state(g.h, c, p, 0, 0, -1));
    const b = { k: 600 };
    dispatch(g, b); await settle();
    g.out.push(...takeBatches(g.h).flatMap((x) => [...x.s]));
    const core = cppCore(v.spec), ex = v.fresh();
    core.setup(v.grid, sc.ui.shape); core.setAiry(v.airy);
    core.setState({ cur, prev, carries: carriesFor(v.spec, v.grid, cur, prev) });
    close('written in', g.out, [...core.run(b.k, controls(v).P(v.spec.stepsPerSample.gpu), ex, v.spec.stepsPerSample.gpu, fs)], { tol: 2e-2 });   // (it starts at full speed: as sharp a push as there is)
    core.close();
  } finally { rt._rs_gpu_release(g.h); }
});
