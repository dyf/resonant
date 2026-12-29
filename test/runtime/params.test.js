/**
 * The parameter block and the excitation that fills it (runtime/src/params.cpp). Needs npm run runtime.
 *
 * Every instrument, at several rates and step counts, runs a random script of hits, finger presses and rubs, rod moves
 * and parameter changes (ramps), batch by batch in odd sizes: the blocks and the excitation's state are as they were, to the bit,
 * frozen (test/fixtures/params.json). And what they are to be: hits in the batch they fall in, a ramp along one line whatever the
 * batches, the rod's motion, a change of the step's length that keeps the motion.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { skip } from '../engine.js';
import { GRIDS, Excitation, layout, retime, laplacian } from '../grids.js';
import { frozen } from '../fixtures/frozen.js';

function rng(seed) {   // mulberry32
  return () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = seed;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const words = (block) => ({ f: new Float32Array(block.buffer), u: new Uint32Array(block.buffer) });

test('the block: 16 bytes aligned, the hits, the engine\'s own values, then the instrument\'s', { skip }, () => {
  for (const spec of Object.values(GRIDS)) {
    const lay = layout(spec);
    assert.equal(lay.size % 16, 0);
    assert.equal(lay.off('steps'), 32);
    spec.params.forEach((n, i) => assert.equal(lay.off(n), 32 + 18 + i, `${spec.id}.${n}`));   // 4 u32 + 14 f32 engine values
    spec.ramps.forEach((n, i) => { assert.ok(spec.params.includes(n)); assert.equal(lay.off(`${n}_step`), 32 + 18 + spec.params.length + i, `${spec.id}.${n}`); });
    assert.ok(lay.size >= (32 + 18 + spec.params.length + spec.ramps.length) * 4);
  }
});

for (const spec of Object.values(GRIDS)) for (const [fs, K] of [[48000, 1], [48000, 4], [44100, 2], [96000, 3]]) {
  test(`parameter blocks: ${spec.id} at ${fs} Hz, ${K} steps a sample`, { skip }, () => {
    const r = rng(fs * 7 + K + spec.id.length), ex = new Excitation({ frad: 3.5, mk: 1234 });
    const newP = () => Object.fromEntries(spec.params.map((n) => [n, 1e-3 + r() * (r() < 0.5 ? 1 : 1e-4)]));
    let P = newP();
    const seen = [];
    for (let b = 0; b < 300; b++) {
      const op = r();
      if (op < 0.15) ex.hit({ x: 5 + 40 * r(), y: 5 + 40 * r(), w: 0.3 + 3 * r(), amp: r(), durS: 1 + Math.floor(40 * r()) }, ex.samp + Math.floor(300 * r()));
      else if (op < 0.25) { ex.finger = !ex.finger; ex.fpos = [50 * r(), 50 * r()]; } else if (op < 0.29) ex.rub = r();
      else if (op < 0.34) { ex.act.T = r() - 0.5; ex.act.w = 50 + 500 * r(); } else if (op < 0.45) {
        const prev = P; P = newP();
        ex.rampTo(spec, P, prev, fs, r() < 0.2, r() < 0.5 ? 0.03 : 0.002 * r());
      }
      seen.push(ex.pack(spec, P, K, [1, 7, 64, 128, 128, 333][Math.floor(6 * r())], fs));
      seen.push(['samp', 'press', 'rub', 'seed', 'nhits', 'lastHit'].map((f) => ex[f]), { ...ex.act }, ex.active);
    }
    frozen('params')(`${spec.id} at ${fs} Hz, ${K} steps`, seen);
    ex.free();
  });
}

test('hits are timed from their batch\'s start, and go once they have ended; four at most', { skip }, () => {
  const spec = GRIDS.drum, ex = new Excitation({ samp: 90 }), P = { c2: 0.1, s0: 0, s1: 0 };
  ex.hit({ x: 10, y: 11, w: 2, amp: 0.5, durS: 4 }, 100);
  const { f, u } = words(ex.pack(spec, P, 1, 16, 48000));
  assert.deepEqual([f[0], f[1], f[2]], [10, 11, 2]);
  assert.equal(f[16], 10);        // starts 10 samples into this batch
  assert.equal(f[17], 4);
  assert.equal(u[layout(spec).off('steps')], 16);
  assert.equal(ex.samp, 106);
  ex.pack(spec, P, 1, 16, 48000);
  assert.equal(ex.nhits, 0);  // ended at sample 104
  for (let i = 0; i < 6; i++) ex.hit({ x: i, y: 0, w: 1, amp: 1, durS: 3 }, 0);
  assert.equal(ex.nhits, 4);
});

test('ramps: a moved control glides along one line whatever the batches', { skip }, () => {
  const spec = GRIDS.drum, lay = layout(spec), fs = 48000, R = 28, over = 0.03;
  const P0 = spec.setParams({ tension: 0.3, damp: 0.3 }, fs, 1, R), P1 = spec.setParams({ tension: 0.7, damp: 0.3 }, fs, 1, R);
  const at = (batches) => {   // the value of c2 at each step, batch by batch, after the control moves at sample 0
    const ex = new Excitation(), out = [];
    ex.rampTo(spec, P1, P0, fs, false, over);
    for (const k of batches) {
      const { f } = words(ex.pack(spec, P1, 1, k, fs));
      for (let s = 0; s < k; s++) out.push(f[lay.off('c2')] + f[lay.off('c2_step')] * s);
    }
    return out;
  };
  // the line: from the old value to the new over that long, then the new
  const T = Math.round(over * fs), line = (t) => P0.c2 + (P1.c2 - P0.c2) * Math.min(1, t / T), n = T + 600;
  for (const batches of [[n], [100, 333, 700, n - 1133], [64, 64, 1000, n - 1128]]) {
    const v = at(batches);
    let t = 0;
    for (const k of batches) {   // every batch starts on the line and ends on it; between, straight
      assert.ok(Math.abs(v[t] - line(t)) < 1e-6 * P1.c2, `batch start ${t}`);
      t += k;
    }
    for (let i = 1; i < n; i++) assert.ok(v[i] >= v[i - 1] - 1e-9, 'it only rises');
    assert.ok(Math.abs(v[n - 1] - P1.c2) <= (P1.c2 - P0.c2) / batches.at(-1) + 1e-6 * P1.c2, 'it arrives');   // (float32)
  }
});

test('the rod goes to its target, critically damped, the same however its time is cut; a press settles', { skip }, () => {
  const start = () => { const ex = new Excitation({ finger: true }); Object.assign(ex.act, { z: 0.2, v: -1, T: 0.5, w: 300 }); return ex; };
  const fs = 44100, a = start(), b = start(), n = 1200, t = n / fs;
  a.advance(n, fs);
  for (const k of [1, 499, 200, 500]) b.advance(k, fs);
  const A = 0.2 - 0.5, B = -1 + 300 * A, z = 0.5 + (A + B * t) * Math.exp(-300 * t);
  for (const ex of [a, b]) { assert.ok(Math.abs(ex.act.z - z) < 1e-12, `${ex.act.z} vs ${z}`); assert.ok(Math.abs(ex.press - (1 - Math.exp(-t / 0.006))) < 1e-12); }
});

test('a step of another length keeps the motion; the Laplacian is the cells\' neighbours\'', { skip }, () => {
  const r = rng(99), G = 24, n = G * G, some = () => Float32Array.from({ length: n }, () => r() - 0.5), cur = some(), prev = some();
  for (const ratio of [0.5, 0.75, 2, 3]) retime(cur, prev, ratio).forEach((p, i) => assert.equal(p, Math.fround(cur[i] - (cur[i] - prev[i]) / ratio)));
  const ix = Uint32Array.from({ length: (G - 4) ** 2 }, (_, i) => (2 + Math.floor(i / (G - 4))) * G + 2 + (i % (G - 4))), inside = new Set(ix);
  laplacian({ G, ix }, cur).forEach((x, k) => assert.ok(Math.abs(x - (inside.has(k) ? cur[k - 1] + cur[k + 1] + cur[k - G] + cur[k + G] - 4 * cur[k] : 0)) < 1e-6));
});
