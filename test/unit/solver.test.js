import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rateSaves, cantText, Solver, UP, GPU_OVER, ACTIVE } from '../../src/app/solver.js';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { QUALITY } from '../../src/app/quality.js';

// Auto's solver (src/app/solver.js), on a small table of its own (the real one is measured: src/app/quality.js)
const Q = {
  pieces: {
    hihat: [{ backend: 'cpu', G: 32, err: 14, cost: 1 }, { backend: 'cpu', G: 40, err: 10, cost: 1.3 }, { backend: 'cpu', G: 48, err: 10.5, cost: 1.7 },
      { backend: 'gpu', G: 48, err: 11 }, { backend: 'gpu', G: 64, err: 10 }, { backend: 'gpu', G: 88, err: 3 }],
    snare: [{ backend: 'cpu', G: 64, err: 4, cost: 1 }, { backend: 'cpu', G: 88, err: 0, cost: 1.6 }, { backend: 'gpu', G: 48, err: 8 }, { backend: 'gpu', G: 64, err: 4.6 }],
    drum: [{ backend: 'cpu', G: 48, err: 5, cost: 0.6 }, { backend: 'cpu', G: 64, err: 0, cost: 1, def: true },
      { backend: 'gpu', G: 48, err: 5 }, { backend: 'gpu', G: 64, err: 0, def: true }],
  },
  rates: {},
};
const hihat = { id: 'hihat', cpuCost: 0.8 }, snare = { id: 'snare', cpuCost: 0.33 };
const T0 = 1e6;
/** n seconds of a voice playing its option at a load. */
const play = (s, piece, backend, G, load, n) => { for (let i = 0; i < n; i++) { s.sample(piece, backend, G, load, T0); s.second(); } };
const voice = (piece, spec, backend, G, extra = {}) => ({ piece, spec, backend, G, asleep: true, busy: false, own: {}, fixed: false, share: 1, ...extra });
const roomy = { used: 0, cap: 7, threads: 10, spare: 8 };

test('solver: CPU options start coarsest, GPU options finest; pieces without a table have no sizes', () => {
  const s = new Solver(Q);
  assert.deepEqual(s.sizes('hihat'), { cpu: 32, gpu: 88 });
  assert.deepEqual(s.sizes('hihat', { cpu: 50 }), { gpu: 88 }, "the slider's size is the piece's own");
  assert.deepEqual(s.sizes('kick'), {});
  assert.equal(s.backendOf('kick', 'cpu'), 'cpu');
});

test("solver: a piece starts on its own default, not the table's coarsest, and steps down from it (the drum played 48 on CPUs)", () => {
  const s = new Solver(Q);
  assert.deepEqual(s.sizes('drum'), { cpu: 64, gpu: 64 });
  assert.ok(s.down('drum', 'cpu'));
  assert.deepEqual(s.sizes('drum'), { cpu: 48, gpu: 64 });
  assert.ok(!s.down('drum', 'cpu'), 'at its coarsest');
});

test("solver: the generated table is whole: every grid piece has both backends (the snare the CPU only), coarsest first, one default each, the CPU's costing 1", () => {
  for (const [p, os] of Object.entries(QUALITY.pieces)) {
    for (const b of ['cpu', 'gpu']) {
      const G = os.filter((o) => o.backend === b).map((o) => o.G);
      if (b === 'gpu' && p === 'snare') { assert.equal(G.length, 0, 'the snare has no GPU engine'); continue; }
      assert.ok(G.length >= 1, `${p} ${b}`);
      assert.deepEqual(G, [...G].sort((a, c) => a - c), `${p} ${b}`);
      const d = os.filter((o) => o.backend === b && o.def);
      assert.equal(d.length, 1, `${p} ${b}: one default`);
      if (b === 'cpu') assert.equal(d[0].cost, 1, `${p}: costs are against the default`);
    }
    for (const o of os) assert.ok(Number.isFinite(o.err) && o.err >= 0 && (o.backend === 'gpu' || o.cost > 0), `${p} ${JSON.stringify(o)}`);
  }
  for (const r of Object.values(QUALITY.rates)) for (const e of Object.values(r)) assert.ok(e >= 0 && e < 20);
});

test('solver: a quiet CPU voice goes up after playing a while, if its busiest load still fits', () => {
  const s = new Solver(Q);
  play(s, 'hihat', 'cpu', 32, 0.46, UP.seconds - 1);
  assert.equal(s.best([voice('hihat', hihat, 'cpu', 32)], roomy, false, T0), null, 'too little heard yet');
  play(s, 'hihat', 'cpu', 32, 0.46, 1);
  assert.equal(s.best([voice('hihat', hihat, 'cpu', 32, { asleep: false })], roomy, false, T0), null, 'not while it rings');
  assert.equal(s.best([voice('hihat', hihat, 'cpu', 32, { share: 0 })], roomy, false, T0), null, 'not in the audio thread');
  assert.equal(s.best([voice('hihat', hihat, 'cpu', 32)], { ...roomy, used: 0.8, cap: 0.9 }, false, T0), null, 'the threads together have no room: 0.8 - 0.46 + 0.6');
  const m = s.best([voice('hihat', hihat, 'cpu', 32)], roomy, false, T0);
  assert.deepEqual([m.backend, m.G], ['cpu', 40], '0.46 x 1.3 = 0.6 fits; 48 sounds no better than 40');
  s.take(m);
  assert.equal(s.sizes('hihat').cpu, 40);
  // on 40 it measures again; 48 is worse in the table, so nothing
  play(s, 'hihat', 'cpu', 40, 0.6, UP.seconds);
  assert.equal(s.best([voice('hihat', hihat, 'cpu', 40)], roomy, false, T0), null);
});

test('solver: with a GPU, a piece goes where it sounds best: the hi-hat to the GPU, the snare to 88 on the CPU', () => {
  const s = new Solver(Q);
  play(s, 'hihat', 'cpu', 32, 0.46, UP.seconds);
  const m = s.best([voice('hihat', hihat, 'cpu', 32)], roomy, true, T0);
  assert.deepEqual([m.backend, m.G], ['gpu', 88], '3 dB on the GPU against 10 on the CPU, and nearly free there');
  s.take(m);
  assert.equal(s.backendOf('hihat', 'cpu'), 'gpu');
  // the snare on the GPU (no CPU room at first, say): 88 on a CPU thread sounds better and has room now
  const n = s.best([voice('snare', snare, 'gpu', 64)], roomy, true, T0);
  assert.deepEqual([n.backend, n.G], ['cpu', 88]);
  assert.equal(s.best([voice('snare', snare, 'gpu', 64, { fixed: true })], roomy, true, T0), null, 'the engine buttons chose the GPU');
  assert.equal(s.best([voice('snare', snare, 'gpu', 64)], { ...roomy, cap: 0.3 }, true, T0), null, 'no room even for 64 (0.33)');
  const k = s.best([voice('snare', snare, 'gpu', 64)], { ...roomy, cap: 0.4 }, true, T0);
  assert.deepEqual([k.backend, k.G], ['cpu', 64], 'room for 64 (0.33), not 88 (0.53): 0.6 dB better than the GPU');
});

test('solver: the most for the least, weighted by what is being played', () => {
  const s = new Solver(Q), T1 = T0 + ACTIVE.recent + 1;
  play(s, 'hihat', 'cpu', 32, 0.3, UP.seconds);
  play(s, 'snare', 'cpu', 64, 0.3, UP.seconds);
  // hi-hat: 4 dB for 0.09 of a thread (44 a thread); snare: 4 dB for 0.18 (22)
  const vs = [voice('hihat', hihat, 'cpu', 32), voice('snare', snare, 'cpu', 64)];
  assert.equal(s.best(vs, roomy, false, T0).piece, 'hihat');
  // later, only the snare still being played: the hi-hat counts a quarter (11)
  s.sample('snare', 'cpu', 64, 0.3, T1);
  assert.equal(s.best(vs, roomy, false, T1).piece, 'snare');
});
test('solver: overloaded, a size down and capped there; at the coarsest, moved for good; reset undoes it', () => {
  const s = new Solver(Q);
  play(s, 'snare', 'cpu', 64, 0.2, UP.seconds);
  s.take(s.best([voice('snare', snare, 'cpu', 64)], roomy, false, T0));
  assert.equal(s.sizes('snare').cpu, 88);
  assert.equal(s.down('snare', 'cpu'), true);
  assert.equal(s.sizes('snare').cpu, 64);
  play(s, 'snare', 'cpu', 64, 0.1, UP.seconds);
  assert.equal(s.best([voice('snare', snare, 'cpu', 64)], roomy, false, T0), null, 'capped where it was overloaded');
  assert.equal(s.down('snare', 'cpu'), false, 'the coarsest');
  s.move('snare', 'gpu');
  assert.equal(s.backendOf('snare', 'cpu'), 'gpu');
  assert.equal(s.best([voice('snare', snare, 'gpu', 64)], roomy, true, T0), null, 'moved for good');
  s.reset();
  assert.equal(s.backendOf('snare', 'cpu'), 'cpu');
  assert.equal(s.sizes('snare').cpu, 64);
});

test('a lower rate is not enough for the hi-hat on a CPU, and is for a piece just over; the page says what can\'t be played', () => {
  const { hihat } = INSTRUMENTS, R = hihat.grid.cpu.R, ui = { tension: 0.5, damp: 0.3, wash: 0.6 };
  assert.equal(rateSaves(1.9, hihat, ui, { fs: 48000, K: hihat.steps(ui, 48000, R), R }), false);
  assert.equal(rateSaves(1.1, { steps: () => 1 }, ui, { fs: 48000, K: 1, R }), true);
  assert.equal(rateSaves(1.1, { steps: () => 1 }, ui, { fs: 32000, K: 1, R }), false, 'already at the lowest');
  assert.equal(cantText([], true), '');
  assert.match(cantText([['Hi-hat', 1.93]], false), /^Hi-hat: .*1\.9 times.*WebGPU/);
  assert.match(cantText([['Hi-hat', 1.93]], true), /Auto/);
  // a piece without a GPU engine: no graphics card helps it
  assert.match(cantText([['Piano', 1.2, true]], true), /takes a faster one\.$/);
  assert.match(cantText([['Piano', 1.2, true], ['Hi-hat', 1.9]], true), /^Piano and Hi-hat: .*Auto to play Hi-hat on the graphics card/);
  assert.match(cantText([['Piano', 1.2, true], ['Hi-hat', 1.9]], false), /Hi-hat takes a graphics card/);
});

test('solver: a slow batch now and then is not a GPU overloaded', () => {
  const s = new Solver();
  for (let i = 0; i < 3 * GPU_OVER.seconds; i++) {
    for (let b = 0; b < 20; b++) s.gpuSample(b ? 0.75 : 2);
    assert.equal(s.second(), false);
    assert.ok(!s.gpuBusy);
  }
});

test('solver: the GPU overloaded a few seconds running steps down its finest grid, and closes the GPU to moves', () => {
  const s = new Solver(Q);
  for (let i = 0; i < GPU_OVER.seconds - 1; i++) { s.gpuSample(1.2); assert.equal(s.second(), false); }
  assert.equal(s.best([voice('snare', snare, 'cpu', 64)], roomy, true, T0)?.backend ?? null, null, 'busy: no moves to it (and the snare has none better on the CPU without a measurement)');
  s.gpuSample(0.5);
  assert.equal(s.second(), false, 'a calm second starts the count again');
  let over = false;
  for (let i = 0; i < GPU_OVER.seconds; i++) { s.gpuSample(1.2); over = s.second(); }
  assert.equal(over, true);
  const pick = s.gpuToStep([{ piece: 'snare', G: 64, own: {} }, { piece: 'hihat', G: 88, own: {} }, { piece: 'kick', G: 64, own: {} }]);
  assert.equal(pick.piece, 'hihat');
  assert.ok(s.down('hihat', 'gpu'));
  assert.equal(s.sizes('hihat').gpu, 64);
  assert.equal(s.gpuToStep([{ piece: 'hihat', G: 88, own: { gpu: 88 } }]), null, "a size of the piece's own stays");
});

test('solver: the rate goes down a step at a time to 32 kHz, and not from a rate of its own', () => {
  const s = new Solver(Q);
  assert.equal(s.lowerRate(48000), 40000);
  assert.equal(s.lowerRate(40000), 32000);
  assert.equal(s.lowerRate(32000), null);
  assert.equal(s.lowerRate(44100), null);
});

test('solver: an estimate before any measurement, then what was measured, scaled by the table', () => {
  const s = new Solver(Q);
  const o88 = Q.pieces.snare[1];
  assert.ok(Math.abs(s.cpuCost('snare', snare, o88) - 0.33 * 1.6) < 1e-9);
  s.sample('snare', 'cpu', 64, 0.25, T0);
  assert.ok(Math.abs(s.cpuCost('snare', snare, o88) - 0.25 * 1.6) < 1e-9);
  s.sample('snare', 'cpu', 88, 0.35, T0);
  assert.equal(s.cpuCost('snare', snare, o88), 0.35);
});
