/**
 * The mix on threads in WebAssembly (dist/runtime/mix_test.mjs, the page's engine-mix.mjs with a test entry point;
 * docs/native.md, step 11): Emscripten's pthreads, Mixer::threads and src/pool.cpp as natively. A score rendered with
 * the voices on 1, 2 and 4 threads gives the same samples, and the same as the single-threaded test build's. Needs
 * npm run runtime.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { ROOT, rt, skip as rtSkip, f32 } from '../engine.js';

const MOD = join(ROOT, 'dist', 'runtime', 'mix_test.mjs');
const skip = rtSkip || (existsSync(MOD) ? false : 'needs the threaded mix built by Emscripten: npm run runtime');
// three pthreads beside the calling thread: up to four threads
const mt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default({ pool: 3 });

function threaded(score, threads, rate = 48000, seed = 1) {
  const s = mt.stringToNewUTF8(JSON.stringify(score));
  const o = mt._mt_render(s, rate, seed, threads);
  mt._free(s);
  try {
    const err = mt.UTF8ToString(mt._mt_rendered_error(o));
    if (err) throw new Error(err);
    const n = mt._mt_rendered_length(o), at = (p) => new Float32Array(mt.HEAPU8.buffer, p, n).slice();
    return { left: at(mt._mt_rendered_left(o)), right: at(mt._mt_rendered_right(o)), threads: mt._mt_rendered_threads(o) };
  } finally { mt._mt_rendered_free(o); }
}
function single(score, rate = 48000, seed = 1) {
  const s = rt.stringToNewUTF8(JSON.stringify(score));
  const o = rt._rs_offline_render(s, rate, seed, 0, 0);
  rt._free(s);
  try {
    const err = rt.UTF8ToString(rt._rs_rendered_error(o));
    if (err) throw new Error(err);
    const n = rt._rs_rendered_length(o);
    return { left: f32(rt._rs_rendered_left(o), n).slice(), right: f32(rt._rs_rendered_right(o), n).slice() };
  } finally { rt._rs_rendered_free(o); }
}
const same = (a, b, what) => {
  assert.equal(a.left.length, b.left.length, `${what}: length`);
  for (const ch of ['left', 'right']) {
    const i = a[ch].findIndex((x, k) => !Object.is(x, b[ch][k]));
    assert.equal(i, -1, `${what}: ${ch} differs first at sample ${i}`);
  }
};

const groove = JSON.parse(readFileSync(join(ROOT, 'examples', 'groove.json'), 'utf8'));
// two seconds of the groove: every piece of the kit at once
const short = { ...groove, seconds: 2 };
// the guitar beside the groove's pieces
const more = {
  ...groove, seconds: 1.5, seed: 4,
  kit: { ...groove.kit, guitar: {} },
  events: [
    ...groove.events.filter((e) => e.t < 1.5),
    { t: 0.1, piece: 'guitar', gesture: 'note', on: true, pitch: 52, vel: 0.8 },
    { t: 0.9, piece: 'guitar', gesture: 'note', on: false, pitch: 52 },
  ],
};

for (const [name, score] of [['the groove', short], ['strings and drums', more]]) {
  test(`${name}: the same on 1, 2 and 4 threads, and as the single-threaded build`, { skip }, () => {
    const one = threaded(score, 1);
    assert.equal(one.threads, 1);
    assert.ok(one.left.some((x) => Math.abs(x) > 1e-3), 'it plays');
    same(one, single(score), `${name}, 1 thread vs the single-threaded build`);
    for (const n of [2, 4]) {
      const r = threaded(score, n);
      assert.equal(r.threads, n, `${n} threads asked for, ${r.threads} ran`);
      same(r, one, `${name}, ${n} threads vs 1`);
    }
  });
}

test('the mix runs its voices on other threads', { skip }, () => {
  // more voices than threads, each heavy: across 4 threads it takes clearly less wall time than on 1
  const time = (n) => { const t = performance.now(); threaded(short, n); return performance.now() - t; };
  time(4);   // warm
  const t1 = time(1), t4 = time(4);
  assert.ok(t4 < 0.8 * t1, `4 threads ${t4.toFixed(0)} ms vs 1 thread ${t1.toFixed(0)} ms`);
});
