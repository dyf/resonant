/**
 * The engine as the page's threads hold it (docs/native.md, steps 4 and 11): the page's module
 * (dist/runtime/engine-page.mjs: the session) with the mix in the mix worker's threaded module (engine-mix.mjs, here
 * its test build mix_test.mjs, on 4 threads) and the modes in the modes worker's (dist/runtime/engine.wasm, through
 * src/engine/host.js), every message crossing as bytes, as between the page, the mix worker and the modes worker. It
 * must play what the page's module plays with the mix inside it, to the bit. Needs npm run runtime.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Engine } from '../../src/engine/host.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const PAGE = join(ROOT, 'dist', 'runtime', 'engine-page.mjs'), WASM = join(ROOT, 'dist', 'runtime', 'engine.wasm');
const MIX_MOD = join(ROOT, 'dist', 'runtime', 'mix_test.mjs');
const skip = [PAGE, WASM, MIX_MOD].every(existsSync) ? false : 'needs the engine built: npm run runtime';
const RATE = 48000, L = 128, THREADS = 4;
const KIND = { voice: 0, to: 1, mix: 2, master: 4 };   // a ToMix message's first byte (wire.hpp)

/** The mix worker's module, on THREADS threads: receive(bytes), render() -> [left, right], out() -> reports. */
async function mixModule() {
  const X = await (await import('file://' + MIX_MOD.replace(/\\/g, '/'))).default({ pool: THREADS - 1 });
  const heap = () => X.wasmMemory.buffer, check = (ok) => { if (!ok) throw new Error(X.UTF8ToString(X._mx_error())); return ok; };
  const m = check(X._mx_new(RATE));
  X._mx_threads(m, THREADS);
  assert.equal(X._mx_thread_count(m), THREADS);
  return {
    now: (t) => X._mx_now(m, t),
    receive(b) { const q = X._malloc(b.length); new Uint8Array(heap(), q, b.length).set(b); try { check(X._mx_receive(m, q, b.length)); } finally { X._free(q); } },
    render() { const q = check(X._mx_render(m, L)) / 4, f = new Float32Array(heap()); return [f.slice(q, q + L), f.slice(q + L, q + 2 * L)]; },
    out() {
      const list = [];
      for (let i = 0; i < X._mx_out_count(); i++) { const q = X._mx_out_ptr(i); list.push(new Uint8Array(heap(), q, X._mx_out_len(i)).slice()); }
      X._mx_out_clear();
      return list;
    },
  };
}

/** The page's module, with C strings handled. */
async function page() {
  const M = await (await import('file://' + PAGE.replace(/\\/g, '/'))).default();
  const call = (name, ...args) => {
    const strs = [];
    const a = args.map((x) => (typeof x === 'string' ? (strs.push(M.stringToNewUTF8(x)), strs.at(-1)) : x));
    try { return M[`_${name}`](...a); } finally { for (const p of strs) M._free(p); }
  };
  return { M, call, str: (p) => M.UTF8ToString(p) };
}

/** A run of the session: the pieces built, the master posted, the gestures given; then n blocks rendered. */
async function run({ local, pieces, gestures, blocks, seed = 1 }) {
  const { M, call, str } = await page();
  const en = new Engine(new WebAssembly.Module(readFileSync(WASM)));
  const p = call('pg_new', RATE, seed, local ? 1 : 0);
  assert.ok(p, str(M._pg_error()));
  const mix = local ? null : await mixModule();
  const seen = new Set();
  /** Deliver what the page said: to the mix (its bytes), modes requests (solved by the other module). */
  const deliver = () => {
    for (let i = 0; i < M._pg_out_count(p); i++) {
      const ptr = M._pg_out_ptr(p, i), b = M.HEAPU8.slice(ptr, ptr + M._pg_out_len(p, i));
      if (M._pg_out_tag(p, i) === 0) {
        seen.add(b[0]);
        mix.receive(b);
      } else {
        const dv = new DataView(b.buffer), s = (o) => { const n = dv.getUint32(o, true); return [new TextDecoder().decode(b.subarray(o + 4, o + 4 + n)), o + 4 + n]; };
        const [key, o1] = s(0), [inst, o2] = s(o1), G = dv.getUint32(o2, true), R = dv.getFloat64(o2 + 4, true), [shape] = s(o2 + 12);
        en.with([inst, shape], (a, na, b2, nb) => en.check(en.x.en_solve(a, na, G, R, b2, nb)));
        const [solved] = en.out(), q = M._malloc(solved.length);
        M.HEAPU8.set(solved, q);
        try { assert.ok(call('pg_provide', p, key, q, solved.length), str(M._pg_error())); } finally { M._free(q); }
      }
    }
    M._pg_out_clear(p);
  };
  for (const piece of pieces) assert.ok(str(call('pg_build', p, piece, 'cpu')), `${piece}: built`);
  M._pg_master(p);
  const left = new Float32Array(blocks * L), right = new Float32Array(blocks * L);
  for (let k = 0; k < blocks; k++) {
    const t = (k * L) / RATE;
    M._pg_now(p, t);
    if (!local) mix.now(t);   // the mix's clock as its messages arrive
    // each gesture a little before it is due, with its time (as the page schedules them)
    for (const [piece, g] of gestures) if (g.t <= t + 0.03 && g.t > t + 0.03 - L / RATE) assert.equal(call('pg_perform', p, piece, JSON.stringify(g)), 1, `${piece}: played`);
    deliver();
    if (local) {
      const q = M._pg_render(p, L), lr = M.HEAPF32.subarray(q / 4, q / 4 + 2 * L);
      left.set(lr.subarray(0, L), k * L); right.set(lr.subarray(L), k * L);
    } else {
      const [l, r] = mix.render();
      left.set(l, k * L); right.set(r, k * L);
      for (const b of mix.out()) { const q2 = M._malloc(b.length); M.HEAPU8.set(b, q2); try { M._pg_receive(p, q2, b.length); } finally { M._free(q2); } }
    }
  }
  const views = Object.fromEntries(pieces.map((x) => [x, { engine: str(call('pg_engine', p, x)), modes: call('pg_modes', p, x), n: call('pg_surface_n', p, x) }]));
  return { left, right, views, seen };
}

const bits = (x) => new Uint32Array(x.buffer, x.byteOffset, x.length);
function firstDiff(a, b) { const x = bits(a), y = bits(b); for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return i; return -1; }
const peak = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

test('engine: the page\'s controls through the session\'s set: new parameters, a rebuild where the page placed it', { skip, timeout: 120000 }, async () => {
  const { M, call, str } = await page();
  const p = call('pg_new', RATE, 1, 1);
  const info = () => JSON.parse(str(call('pg_info', p, 'drum')));
  // the page's Auto put the drum on the CPU, though the setting says the GPU (and this session has none)
  assert.ok(call('pg_put_shared', p, JSON.stringify({ backend: 'gpu' })), str(M._pg_error()));
  assert.ok(str(call('pg_build', p, 'drum', 'cpu')), str(M._pg_error()));
  const before = info();
  // a slider (on: params): the voice's parameters change, the voice stays
  assert.equal(call('pg_set', p, 'drum', JSON.stringify({ tension: 0.9 }), -1), 1, str(M._pg_error()));
  const tuned = info();
  assert.equal(tuned.id, before.id, 'the same voice');
  assert.notDeepEqual(tuned.P, before.P, 'new parameters');
  // a choice that rebuilds (the shape): a new voice, still on the CPU
  assert.equal(call('pg_set', p, 'drum', JSON.stringify({ shape: 'star' }), -1), 1, str(M._pg_error()));
  const rebuilt = info();
  assert.ok(rebuilt.cfg > tuned.cfg, 'rebuilt (in place: the same engine)');
  assert.equal(rebuilt.backend, 'cpu', 'where the page placed it');
  assert.notEqual(rebuilt.cells, before.cells, 'its new shape');
});

test('engine: the mix on threads in its module and the modes in theirs play the same, to the bit', { skip, timeout: 600000 }, async () => {
  const pieces = ['kick', 'snare', 'hihat', 'tom1', 'crash', 'bass', 'guitar'];
  const gestures = [
    ['kick', { gesture: 'strike', u: [0.1, 0], vel: 1, t: 0.04 }], ['snare', { gesture: 'strike', u: [0.1, 0.05], vel: 0.9, t: 0.05 }],
    ['hihat', { gesture: 'strike', u: [0.2, 0.1], vel: 0.8, t: 0.1 }], ['tom1', { gesture: 'strike', u: [0.05, 0.1], vel: 1, t: 0.12 }],
    ['crash', { gesture: 'strike', u: [0.3, 0.1], vel: 1, t: 0.15 }], ['bass', { gesture: 'note', on: true, pitch: 40, vel: 0.9, t: 0.2 }],
    ['guitar', { gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9, t: 0.25 }],
  ];
  const opts = { pieces, gestures, blocks: Math.ceil((1.5 * RATE) / L), seed: 5 };
  const a = await run({ ...opts, local: true }), b = await run({ ...opts, local: false });
  for (const ch of ['left', 'right']) {
    const i = firstDiff(a[ch], b[ch]);
    assert.equal(i, -1, `${ch} differs from sample ${i} (${a[ch][i]} against ${b[ch][i]})`);
  }
  assert.ok(peak(a.left) > 0.01, 'it plays');
  assert.deepEqual(b.views, a.views, 'what the voices draw');
  assert.ok(b.views.crash.modes > 0 && b.views.crash.engine === 'modal', 'the crash got its modes from the modes module');
  for (const [name, k] of Object.entries(KIND)) assert.ok(b.seen.has(k), `message kind ${name} crossed`);
});
