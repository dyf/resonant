/**
 * The C++ runtime's signal processing (runtime/src/dsp.cpp) against src/dsp/dsp.js (docs/native.md, step 3,
 * module 3). Needs npm run runtime.
 *
 * The design (an amp's filters and levels, a pickup's gain, the resampler's table) is double arithmetic in the
 * same order as the JavaScript, with sin, cos, tanh, pow and exp from each side's library: within a few double ulps,
 * and the table to an f32 ulp. Then each block end to end, the C++ owner driving dsp.c (built by Emscripten) and
 * dsp.js driving dist/kit.wasm on the same signal: to within -120 dB of the signal (two compilers of one C).
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ampDesign, ampGain, pickupGain, resampleTable, StringAmp, Pickup, Resampler, Limiter, Bus } from '../../src/dsp/dsp.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const MOD = join(ROOT, 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();
const wasm = () => new WebAssembly.Instance(new WebAssembly.Module(readFileSync(join(ROOT, 'dist', 'kit.wasm'))));

/** Relative difference, in units of a double's epsilon at the larger magnitude. */
const dulps = (a, b) => (a === b ? 0 : Math.abs(a - b) / (Math.max(Math.abs(a), Math.abs(b)) * 2 ** -52));
function f32ulps(a, b) {
  if (a === b) return 0;
  const i = new Int32Array(new Float32Array([a, b]).buffer);
  return Math.abs(i[0] - i[1]);
}
/** Signal in the runtime's heap, and back. */
function withHeap(arrays, fn) {
  const ptrs = arrays.map((a) => { const p = rt._malloc(a.byteLength || 8); new Uint8Array(rt.HEAPU8.buffer, p, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)); return p; });
  try { return fn(...ptrs); } finally { ptrs.forEach((p) => rt._free(p)); }
}
const back = (T, p, n) => new T(rt.HEAPU8.buffer, p, n).slice();
/** How far below the signal the difference is, in dB (-Infinity: identical). */
function belowDb(a, b) {
  let d = 0, s = 0;
  for (let i = 0; i < a.length; i++) { d = Math.max(d, Math.abs(a[i] - b[i])); s = Math.max(s, Math.abs(a[i])); }
  return 20 * Math.log10(d / s);
}

/** A test signal: a few partials, a decay, a little noise (fixed seed). */
function signal(n, fs, amp = 0.3) {
  const x = new Float32Array(n);
  let seed = 12345;
  for (let i = 0; i < n; i++) {
    seed = (seed * 1103515245 + 12345) >>> 0;
    const t = i / fs;
    x[i] = amp * Math.exp(-3 * t) * (Math.sin(2 * Math.PI * 110 * t) + 0.5 * Math.sin(2 * Math.PI * 1234 * t) + 0.2 * Math.sin(2 * Math.PI * 7777 * t))
      + 0.01 * (seed / 2 ** 32 - 0.5);
  }
  return x;
}

const KNOBS = [
  ['bass', {}], ['bass', { tone: 0, drive: 0 }], ['bass', { tone: 1, drive: 1, inGain: 2.5 }], ['bass', { tone: 0.37, drive: 0.81 }],
  ['guitar', {}], ['guitar', { tone: 0, drive: 0, mid: 0 }], ['guitar', { tone: 1, drive: 1, mid: 1, inGain: 0.4 }],
  ['guitar', { tone: 0.2, drive: 0.93, mid: 0.66 }],
];
const RATES = [44100, 48000, 88200, 96000, 64000, 192000];
const args = (kind, p) => [kind === 'guitar' ? 1 : 0, p.tone ?? NaN, p.drive ?? NaN, p.mid ?? NaN, p.inGain ?? NaN];

test('amp design matches', { skip }, () => {
  let worst = 0;
  for (const fs of RATES) for (const [kind, p] of KNOBS) {
    const js = ampDesign(fs, kind, p), out = rt._malloc(8 * 200);
    const n = rt._rs_amp_design(fs, ...args(kind, p), out), c = back(Float64Array, out, n);
    rt._free(out);
    const what = `${kind} ${JSON.stringify(p)} at ${fs}`;
    assert.deepEqual([...c.slice(0, 4)], [js.pre.length, js.os.length, js.post.length, js.stages], what);
    const want = [js.g, js.bias, js.level, ...[...js.pre, ...js.os, ...js.post].flatMap((f) => [f.b0, f.b1, f.b2, f.a1, f.a2])];
    assert.equal(n, 4 + want.length, what);
    want.forEach((v, i) => { const u = dulps(c[4 + i], v); worst = Math.max(worst, u); assert.ok(u <= 64, `${what}: value ${i}: ${c[4 + i]} vs ${v}`); });
    const g = rt._rs_amp_gain(...args(kind, p));
    assert.ok(dulps(g, ampGain(kind, p)) <= 64, `${what}: gain`);
  }
  console.log(`  amp design: worst ${worst.toFixed(1)} double ulps`);
});

test('pickup gain matches', { skip }, () => {
  for (const kind of [0, 1, 2]) for (const fs of RATES) for (const ref of [44100, 48000])
    assert.ok(dulps(rt._rs_pickup_gain(kind, 0.37, ref, fs), pickupGain({ kind, gain: 0.37, ref }, fs)) <= 4, `${kind} ${fs} ${ref}`);
});

test('resampler table matches', { skip }, () => {
  let worst = 0;
  for (const [a, b] of [[44100, 48000], [48000, 44100], [96000, 48000], [192000, 44100], [32000, 48000], [64000, 96000]]) {
    const js = resampleTable(a, b), out = rt._malloc(4 * js.length);
    rt._rs_resample_table(a, b, out);
    const c = back(Float32Array, out, js.length);
    rt._free(out);
    for (let i = 0; i < js.length; i++) { const u = f32ulps(c[i], js[i]); worst = Math.max(worst, u); assert.ok(u <= 1, `${a} to ${b}: ${i}: ${c[i]} vs ${js[i]}`); }
  }
  console.log(`  resampler table: worst ${worst} f32 ulp`);
});

const QUIET = -120;   // dB below the signal: two compilers of one C, nothing more

test('the amps run the same', { skip }, () => {
  const inst = wasm();
  for (const fs of [48000, 96000]) for (const [kind, p] of KNOBS) {
    const x = signal(fs / 4, fs), js = new StringAmp(inst, fs, kind);
    js.set(p, 0.7);
    const a = js.run(x.slice());
    const c = withHeap([x], (px) => { rt._rs_amp_run(fs, ...args(kind, p), 0.7, px, x.length); return back(Float32Array, px, x.length); });
    const db = belowDb(a, c);
    assert.ok(db < QUIET, `${kind} ${JSON.stringify(p)} at ${fs}: ${db.toFixed(1)} dB`);
  }
});

test('pickups, the resampler, the limiter and the bus run the same', { skip }, () => {
  const inst = wasm(), fs = 48000, x = signal(fs / 2, fs, 1.5);
  for (const kind of [0, 1, 2]) {
    const a = new Pickup(inst, kind, 0.8).run(x.slice());
    const c = withHeap([x], (px) => { rt._rs_pickup_run(kind, 0.8, px, x.length); return back(Float32Array, px, x.length); });
    assert.ok(belowDb(a, c) < QUIET, `pickup ${kind}`);
  }
  for (const [a, b] of [[48000, 44100], [44100, 48000], [96000, 48000], [32000, 96000]]) for (const chunk of [128, 5000]) {
    const r = new Resampler(inst, a, b), got = [];
    for (let i = 0; i < x.length; i += chunk) got.push(...r.push(x.subarray(i, i + chunk)));
    const out = rt._malloc(4 * (Math.ceil((x.length * b) / a) + 64));
    const n = withHeap([x], (px) => rt._rs_resample_run(a, b, px, x.length, chunk, out));
    const c = back(Float32Array, out, n);
    rt._free(out);
    assert.equal(n, got.length, `${a} to ${b}, chunks of ${chunk}: length`);
    assert.ok(belowDb(Float32Array.from(got), c) < QUIET, `${a} to ${b}, chunks of ${chunk}`);
  }
  {
    const l = x.slice(), r = signal(fs / 2, fs, 1.1).reverse(), lim = new Limiter(inst, fs);
    const cl = l.slice(), cr = r.slice();
    lim.run(l, r);
    const [ol, or] = withHeap([cl, cr], (pl, pr) => { rt._rs_limiter_run(fs, pl, pr, cl.length); return [back(Float32Array, pl, cl.length), back(Float32Array, pr, cl.length)]; });
    assert.ok(belowDb(l, ol) < QUIET && belowDb(r, or) < QUIET, 'limiter');
  }
  {
    const n = 1024 * 23, l = x.slice(0, n), r = x.slice(400, 400 + n), wet = signal(n, fs, 0.4);
    const bus = new Bus(inst, fs, 1024), L = new Float32Array(n), R = new Float32Array(n);
    bus.set(0.8, 0.3);
    for (let i = 0; i < n; i += 1024) {
      const [bl, br, bw] = bus.views(1024);
      bl.set(l.subarray(i, i + 1024)); br.set(r.subarray(i, i + 1024)); bw.set(wet.subarray(i, i + 1024));
      bus.run(1024);
      const [ol, or] = bus.views(1024);
      L.set(ol, i); R.set(or, i);
    }
    const [cl, cr] = withHeap([l, r, wet], (pl, pr, pw) => { rt._rs_bus_run(fs, 0.8, 0.3, pl, pr, pw, n); return [back(Float32Array, pl, n), back(Float32Array, pr, n)]; });
    assert.ok(belowDb(L, cl) < QUIET && belowDb(R, cr) < QUIET, `bus: ${belowDb(L, cl).toFixed(1)} dB`);
  }
});
