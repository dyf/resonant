/** What engine.test.js runs, each run in a worker thread (elsewhere.js): the page's module and the engine's, driven block by block. */
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Engine, head } from '../../src/engine/host.js';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const PAGE = join(ROOT, 'dist', 'runtime', 'engine-page.mjs');
export const WASM = join(ROOT, 'dist', 'runtime', 'engine.wasm');
export const skip = existsSync(PAGE) && existsSync(WASM) ? false : 'needs the engine built: npm run runtime';
export const RATE = 48000, L = 128;

/** The page's module, with C strings handled. */
export async function page() {
  const M = await (await import('file://' + PAGE.replace(/\\/g, '/'))).default();
  const call = (name, ...args) => {
    const strs = [];
    const a = args.map((x) => (typeof x === 'string' ? (strs.push(M.stringToNewUTF8(x)), strs.at(-1)) : x));
    try { return M[`_${name}`](...a); } finally { for (const p of strs) M._free(p); }
  };
  return { M, call, str: (p) => M.UTF8ToString(p) };
}

/** The modes the page asked for (the request's bytes), solved by the other module and handed over. */
function solve({ M, call, str }, p, en, b) {
  const dv = new DataView(b.buffer), s = (o) => { const n = dv.getUint32(o, true); return [new TextDecoder().decode(b.subarray(o + 4, o + 4 + n)), o + 4 + n]; };
  const [key, o1] = s(0), [inst, o2] = s(o1), G = dv.getUint32(o2, true), R = dv.getFloat64(o2 + 4, true), [shape] = s(o2 + 12);
  en.with([inst, shape], (a, na, b2, nb) => en.check(en.x.en_solve(a, na, G, R, b2, nb)));
  const [solved] = en.out(), q = M._malloc(solved.length);
  M.HEAPU8.set(solved, q);
  try { assert.ok(call('pg_provide', p, key, q, solved.length), str(M._pg_error())); } finally { M._free(q); }
}

/** A run of the session: the pieces built, the master posted, the gestures given; then n blocks rendered. */
export async function run({ local, pieces, gestures, blocks, seed = 1 }) {
  const { M, call, str } = await page();
  const en = new Engine(new WebAssembly.Module(readFileSync(WASM)));
  const p = call('pg_new', RATE, seed, local ? 1 : 0);
  assert.ok(p, str(M._pg_error()));
  const mix = local ? null : en.check(en.x.en_mix_new(RATE));
  const seen = new Set();
  /** Deliver what the page said: to the mix (its bytes), modes requests (solved by the other module). */
  const deliver = () => {
    for (let i = 0; i < M._pg_out_count(p); i++) {
      const ptr = M._pg_out_ptr(p, i), b = M.HEAPU8.slice(ptr, ptr + M._pg_out_len(p, i));
      if (M._pg_out_tag(p, i) === 0) {
        seen.add(head(b).kind);
        en.with([b], (q, n) => en.check(en.x.en_mix_receive(mix, q, n)));
      } else {
        solve({ M, call, str }, p, en, b);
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
    if (!local) en.x.en_mix_now(mix, t);   // the worklet's clock as its messages arrive
    // each gesture a little before it is due, with its time (as the page schedules them)
    for (const [piece, g] of gestures) if (g.t <= t + 0.03 && g.t > t + 0.03 - L / RATE) assert.equal(call('pg_perform', p, piece, JSON.stringify(g)), 1, `${piece}: played`);
    deliver();
    let lr;
    if (local) { const q = M._pg_render(p, L); lr = M.HEAPF32.subarray(q / 4, q / 4 + 2 * L); }
    else {
      const q = en.check(en.x.en_mix_render(mix, L));
      lr = en.f32.subarray(q / 4, q / 4 + 2 * L);
      for (const b of en.out()) { const q2 = M._malloc(b.length); M.HEAPU8.set(b, q2); try { M._pg_receive(p, q2, b.length); } finally { M._free(q2); } }
    }
    left.set(lr.subarray(0, L), k * L); right.set(lr.subarray(L), k * L);
  }
  const views = Object.fromEntries(pieces.map((x) => [x, { engine: str(call('pg_engine', p, x)), modes: call('pg_modes', p, x), n: call('pg_surface_n', p, x) }]));
  return { left, right, views, seen };
}

/**
 * A piece's gestures (a bass note, on at 0.2 s, off at 1 s) with the sound `lag` seconds behind the session's clock, as
 * on a machine too slow for real time; at `at` (the session's time) built again at `rate`. The level (rms) of each
 * 0.1 s of sound, for so many seconds; and jump, the sharpest corner (second difference) around the build, over the loudest sample.
 */
const NOTE = [{ gesture: 'note', on: true, pitch: 40, vel: 0.9, t: 0.2 }, { gesture: 'note', on: false, pitch: 40, t: 1 }];
export async function rebuiltAt({ piece = 'bass', gestures = NOTE, lag = 0, at = Infinity, rate = RATE, look = at, grid, seconds = 1.6 }) {
  const { M, call, str } = await page();
  const en = new Engine(new WebAssembly.Module(readFileSync(WASM)));
  const p = call('pg_new', RATE, 1, 0), mix = en.check(en.x.en_mix_new(RATE));
  const deliver = () => {
    for (let i = 0; i < M._pg_out_count(p); i++) {
      const ptr = M._pg_out_ptr(p, i), b = M.HEAPU8.slice(ptr, ptr + M._pg_out_len(p, i));
      if (M._pg_out_tag(p, i) === 0) en.with([b], (q, n) => en.check(en.x.en_mix_receive(mix, q, n)));
      else solve({ M, call, str }, p, en, b);
    }
    M._pg_out_clear(p);
  };
  assert.ok(str(call('pg_build', p, piece, 'cpu')), str(M._pg_error()));
  M._pg_master(p);
  for (const g of gestures) assert.equal(call('pg_perform', p, piece, JSON.stringify(g)), 1);
  const levels = [], blocks = Math.ceil((seconds * RATE) / L), per = Math.round((0.1 * RATE) / L);
  let built = false, sum = 0, x1 = 0, x2 = 0, top = 0;
  levels.jump = 0;
  for (let k = 0; k < blocks; k++) {
    const t = (k * L) / RATE;
    M._pg_now(p, t + lag); en.x.en_mix_now(mix, t);
    if (!built && t + lag >= at) {
      built = true;
      if (grid) assert.equal(call('pg_set', p, piece, JSON.stringify({ gridSize: { cpu: grid } }), -1), 1, str(M._pg_error()));   // (it rebuilds)
      else {
        assert.ok(call('pg_put_shared', p, JSON.stringify({ simRate: rate })), str(M._pg_error()));
        assert.ok(str(call('pg_build', p, piece, 'cpu')), str(M._pg_error()));
      }
    }
    deliver();
    const q = en.check(en.x.en_mix_render(mix, L)), x = en.f32.subarray(q / 4, q / 4 + L);
    for (const v of x) {
      sum += v * v; top = Math.max(top, Math.abs(v));
      if (Math.abs(t + lag - look) < 0.02) levels.jump = Math.max(levels.jump, Math.abs(v - 2 * x1 + x2));
      x2 = x1; x1 = v;
    }
    en.out();   // its reports: not wanted here
    if ((k + 1) % per === 0) { levels.push(Math.sqrt(sum / (per * L))); sum = 0; }
  }
  levels.jump /= top;
  return levels;
}
