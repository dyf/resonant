import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Grids, LADDERS, UP, GPU_OVER } from '../../src/app/grids.js';

// Auto's grid sizes for the plates (src/app/grids.js)
const hihat = { id: 'hihat' }, cymbal = { id: 'cymbal' }, drum = { id: 'drum' };
/** n seconds of a CPU voice playing its grid at a load. */
const play = (g, piece, G, load, n) => { for (let s = 0; s < n; s++) { g.sample(piece, G, load); g.second(); } };
const quiet = (piece, spec, G, share = 1) => ({ piece, spec, G, asleep: true, own: {}, share });

test('grids: CPU plates start coarsest, GPU plates finest; other instruments are left alone', () => {
  const g = new Grids();
  assert.deepEqual(g.sizes('hihat', hihat), { cpu: 32, gpu: 88 });
  assert.deepEqual(g.sizes('ride', cymbal), { cpu: 28, gpu: 64 });
  assert.deepEqual(g.sizes('drum', drum), {});
  assert.deepEqual(g.sizes('ride', cymbal, { cpu: 50 }), { gpu: 64 }, "the slider's size is the piece's own");
  for (const l of Object.values(LADDERS)) for (const b of ['cpu', 'gpu']) assert.deepEqual(l[b], [...l[b]].sort((a, c) => a - c));
});

test('grids: a CPU plate goes up when quiet, after playing a while, if its busiest load still fits', () => {
  const g = new Grids();
  play(g, 'hihat', 32, 0.3, UP.seconds - 1);
  assert.equal(g.up(quiet('hihat', hihat, 32), 0, 5), false, 'not yet: too little heard');
  play(g, 'hihat', 32, 0.3, 1);
  assert.equal(g.up({ ...quiet('hihat', hihat, 32), asleep: false }, 0, 5), false, 'not while it rings');
  assert.equal(g.up(quiet('hihat', hihat, 32, 0), 0, 5), false, 'not in the audio thread');
  assert.equal(g.up(quiet('hihat', hihat, 32, 0.5), 0, 5), false, '0.3 x (40/32)^2 = 0.47 > 0.75 of half a thread');
  assert.equal(g.up(quiet('hihat', hihat, 32), 4.6, 5), false, 'the threads together have no room');
  assert.equal(g.up(quiet('hihat', hihat, 32), 0, 5), true);
  assert.equal(g.sizes('hihat', hihat).cpu, 40);
  // at 40 it starts over: the next rung (48) needs 0.6 x 1.44 = 0.86 > 0.75
  assert.equal(g.up(quiet('hihat', hihat, 40), 0, 5), false, 'nothing heard on the new grid yet');
  play(g, 'hihat', 40, 0.6, UP.seconds);
  assert.equal(g.up(quiet('hihat', hihat, 40), 0, 5), false);
  assert.equal(g.sizes('hihat', hihat).cpu, 40);
});

test('grids: overloaded, a rung down, and never back up until reset', () => {
  const g = new Grids();
  play(g, 'ride', 28, 0.1, UP.seconds);
  assert.ok(g.up(quiet('ride', cymbal, 28), 0, 5));
  play(g, 'ride', 36, 0.1, UP.seconds);
  assert.ok(g.up(quiet('ride', cymbal, 36), 0, 5));
  assert.equal(g.sizes('ride', cymbal).cpu, 44);
  assert.equal(g.down('ride', cymbal, 'cpu'), true);
  assert.equal(g.sizes('ride', cymbal).cpu, 36);
  play(g, 'ride', 36, 0.05, UP.seconds);
  assert.equal(g.up(quiet('ride', cymbal, 36), 0, 5), false, 'capped where it was overloaded');
  assert.equal(g.down('ride', cymbal, 'cpu'), true);
  assert.equal(g.down('ride', cymbal, 'cpu'), false, 'the coarsest: the caller moves it instead');
  g.reset();
  assert.equal(g.sizes('ride', cymbal).cpu, 28);
  play(g, 'ride', 28, 0.05, UP.seconds);
  assert.ok(g.up(quiet('ride', cymbal, 28), 0, 5));
});

test('grids: the GPU overloaded for a few seconds running steps down its finest plate', () => {
  const g = new Grids();
  for (let s = 0; s < GPU_OVER.seconds - 1; s++) { g.gpuSample(1.2); assert.equal(g.second(), false); }
  g.gpuSample(0.5);
  assert.equal(g.second(), false, 'a calm second starts the count again');
  let over = false;
  for (let s = 0; s < GPU_OVER.seconds; s++) { g.gpuSample(1.2); over = g.second(); }
  assert.equal(over, true);
  const vs = [{ piece: 'ride', spec: cymbal, G: 64, own: {} }, { piece: 'hihat', spec: hihat, G: 88, own: {} }, { piece: 'drum', spec: drum, G: 64, own: {} }];
  const pick = g.gpuToStep(vs);
  assert.equal(pick.piece, 'hihat');
  assert.ok(g.down(pick.piece, pick.spec, 'gpu'));
  assert.equal(g.sizes('hihat', hihat).gpu, 64);
  assert.equal(g.gpuToStep([{ ...vs[1], own: { gpu: 88 } }]), null, "a size of the piece's own stays");
});
