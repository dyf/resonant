/**
 * Programs on the GPU (src/parts/program.js): loops side by side, sums and gathers give what the same arithmetic gives
 * one after another, with and without subgroups; and the piano's kernel is one a GPU takes.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { gpuSkip } from './gpu-helpers.js';
import { emitProgramWGSL, program, wgslBlock } from '../../src/parts/program.js';
import { PIANO } from '../../src/piano/step.js';

const TINY = program({
  id: 'tiny', counts: ['N', 'K'], params: { g: 'f' }, states: { last: 'd' }, outputs: ['o'],
  arrays: { X: 'state f', Y: 'state f', W: 'f', ROW: 'i' },
  before: 'array kept[2] = 0.0;',
  step: `
    sum a = 0.0; sum b[2] = d(0.0);
    over (i : 0 .. N) { X[i] = g*X[i] + W[i]; a += X[i]; }
    gather a;
    for (k : 0 .. K) {                       // rows of different lengths, their sums to two places
      sum r = 0.0;
      over (i : ROW[k] .. ROW[k + 1]) { r += W[i]*X[i]; }
      b[k%2] += 2.0*r;
      b[1] += 1.0;                           // known to every thread: counted once
    }
    gather b;
    over (k : 0 .. K) {
      var s = 0.0;
      for (i : ROW[k] .. ROW[k + 1]) { s += X[i]; }
      Y[k] = s;
    }
    gather;
    kept[1] += Y[K - 1];
    out_o = a + 0.5*f(b[0]) - 0.25*f(b[1]) + f(last) + kept[1];
    last = d(Y[0]);`,
});
const N = 700, K = 7, ROW = [0, 3, 3, 260, 517, 518, 640, 700], G = 0.9, SAMPLES = 5;
const W = Float32Array.from({ length: N }, (_, i) => Math.sin(i * 1.7) / 8);

/** The same, one after another. */
function expected() {
  const X = Array.from({ length: N }, () => 0.1), out = [];
  let last = 0.5, kept = 0;
  for (let t = 0; t < SAMPLES; t++) {
    const b = [0, 0], Y = Array.from({ length: K }, () => 0);
    let a = 0;
    for (let i = 0; i < N; i++) a += X[i] = G * X[i] + W[i];
    for (let k = 0; k < K; k++) { for (let i = ROW[k]; i < ROW[k + 1]; i++) { b[k % 2] += 2 * W[i] * X[i]; Y[k] += X[i]; } b[1] += 1; }
    kept += Y[K - 1];
    out.push(a + 0.5 * b[0] - 0.25 * b[1] + last + kept);
    last = Y[0];
  }
  return { out, X, last };
}

async function open() {
  const adapter = await navigator.gpu.requestAdapter(), sg = adapter.features.has('subgroups');
  return { dev: await adapter.requestDevice({ requiredFeatures: sg ? ['subgroups'] : [] }), kinds: sg ? [false, true] : [false] };
}

test('a program runs on the GPU as it reads', { skip: gpuSkip }, async () => {
  const { dev, kinds } = await open(), L = wgslBlock(TINY), want = expected(), U = GPUBufferUsage;
  const near = (a, b, what) => assert.ok(Math.abs(a - b) < 2e-4 * (1 + Math.abs(b)), `${what}: ${a}, not ${b}`);
  for (const subgroups of kinds) {
    const buffer = (x, usage) => { const b = dev.createBuffer({ size: x.byteLength, usage: usage | U.COPY_DST | U.COPY_SRC }); dev.queue.writeBuffer(b, 0, x); return b; };
    const q = new Uint32Array(L.size), at = L.header, set = { n: SAMPLES, N, K, o_X: at, o_Y: at + N, o_W: 0, o_ROW: 0 };
    for (const [k, v] of Object.entries(set)) q[L.words[k]] = v;
    new Float32Array(q.buffer)[L.words.g] = G;
    const st = new Float32Array(at + N + K).fill(0.1); st[0] = 0.5;
    const bufs = [buffer(q, U.UNIFORM), buffer(st, U.STORAGE), buffer(W, U.STORAGE), buffer(Uint32Array.from(ROW), U.STORAGE), buffer(new Float32Array(SAMPLES), U.STORAGE)];
    dev.pushErrorScope('validation');
    const pipe = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code: emitProgramWGSL(TINY, { subgroups }) }), entryPoint: 'main' } });
    const group = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: bufs.map((b, binding) => ({ binding, resource: { buffer: b } })) });
    const e = dev.createCommandEncoder(), p = e.beginComputePass();
    p.setPipeline(pipe); p.setBindGroup(0, group); p.dispatchWorkgroups(1); p.end();
    const back = dev.createBuffer({ size: 4 * SAMPLES + st.byteLength, usage: U.MAP_READ | U.COPY_DST });
    e.copyBufferToBuffer(bufs[4], 0, back, 0, 4 * SAMPLES); e.copyBufferToBuffer(bufs[1], 0, back, 4 * SAMPLES, st.byteLength);
    dev.queue.submit([e.finish()]);
    assert.equal((await dev.popErrorScope())?.message, undefined);
    await back.mapAsync(GPUMapMode.READ);
    const got = new Float32Array(back.getMappedRange().slice(0));
    want.out.forEach((x, t) => near(got[t], x, `subgroups ${subgroups}, sample ${t}`));
    near(got[SAMPLES], want.last, 'what it keeps');
    want.X.forEach((x, i) => near(got[SAMPLES + at + i], x, `X[${i}]`));
  }
  dev.destroy();
});

test('the piano\'s kernel compiles for the GPU', { skip: gpuSkip }, async () => {
  const { dev, kinds } = await open();
  for (const subgroups of kinds) {
    const m = dev.createShaderModule({ code: emitProgramWGSL(PIANO, { subgroups }) });
    assert.deepEqual((await m.getCompilationInfo()).messages.filter((x) => x.type === 'error').map((x) => `${x.lineNum}: ${x.message}`), []);
    await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: m, entryPoint: 'main' } });
  }
  dev.destroy();
});
