/**
 * The C++ runtime's signal processing (runtime/src/dsp.cpp) (docs/native.md, step 3, module 3). Needs npm run
 * runtime.
 *
 * The design (an amp's filters and levels, a pickup's gain, the resampler's table), then each block end to end on a
 * test signal: the amps, pickups, the resampler in chunks, the limiter and the bus. Frozen (test/fixtures/dsp.json)
 * as the C++ produced them when this test last held them against src/dsp/dsp.js (deleted in step 4) on dist/kit.wasm: the
 * design within 64 double ulps (the table one f32 ulp), the blocks within -120 dB of the signal (two compilers of
 * one C).
 */
import { test } from 'node:test';
import { rt, skip } from '../engine.js';
import { frozen } from '../fixtures/frozen.js';

const check = skip ? null : frozen('dsp');
/** Signal in the runtime's heap, and back. */
function withHeap(arrays, fn) {
  const ptrs = arrays.map((a) => { const p = rt._malloc(a.byteLength || 8); new Uint8Array(rt.HEAPU8.buffer, p, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)); return p; });
  try { return fn(...ptrs); } finally { ptrs.forEach((p) => rt._free(p)); }
}
const back = (T, p, n) => new T(rt.HEAPU8.buffer, p, n).slice();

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

test('amp design', { skip }, () => {
  for (const fs of RATES) for (const [kind, p] of KNOBS) {
    const out = rt._malloc(8 * 200), n = rt._rs_amp_design(fs, ...args(kind, p), out), c = back(Float64Array, out, n);
    rt._free(out);
    check(`amp design: ${kind} ${JSON.stringify(p)} at ${fs}`, { design: c, gain: rt._rs_amp_gain(...args(kind, p)) });
  }
});

test('pickup gain', { skip }, () => {
  const g = [];
  for (const kind of [0, 1, 2]) for (const fs of RATES) for (const ref of [44100, 48000]) g.push(rt._rs_pickup_gain(kind, 0.37, ref, fs));
  check('pickup gains', g);
});

test('resampler table', { skip }, () => {
  for (const [a, b] of [[44100, 48000], [48000, 44100], [96000, 48000], [192000, 44100], [32000, 48000], [64000, 96000]]) {
    const n = 257 * 32, out = rt._malloc(4 * n);   // (phases + 1) x taps
    rt._rs_resample_table(a, b, out);
    check(`resampler table: ${a} to ${b}`, back(Float32Array, out, n));
    rt._free(out);
  }
});

test('the amps', { skip }, () => {
  for (const fs of [48000, 96000]) for (const [kind, p] of KNOBS) {
    const x = signal(fs / 4, fs);
    check(`amp: ${kind} ${JSON.stringify(p)} at ${fs}`, withHeap([x], (px) => { rt._rs_amp_run(fs, ...args(kind, p), 0.7, px, x.length); return back(Float32Array, px, x.length); }));
  }
});

test('pickups, the resampler, the limiter and the bus', { skip }, () => {
  const fs = 48000, x = signal(fs / 2, fs, 1.5);
  for (const kind of [0, 1, 2]) check(`pickup ${kind}`, withHeap([x], (px) => { rt._rs_pickup_run(kind, 0.8, px, x.length); return back(Float32Array, px, x.length); }));
  for (const [a, b] of [[48000, 44100], [44100, 48000], [96000, 48000], [32000, 96000]]) for (const chunk of [128, 5000]) {
    const out = rt._malloc(4 * (Math.ceil((x.length * b) / a) + 64));
    const n = withHeap([x], (px) => rt._rs_resample_run(a, b, px, x.length, chunk, out));
    check(`resampler: ${a} to ${b}, chunks of ${chunk}`, back(Float32Array, out, n));
    rt._free(out);
  }
  {
    const l = x.slice(), r = signal(fs / 2, fs, 1.1).reverse();
    check('limiter', withHeap([l, r], (pl, pr) => { rt._rs_limiter_run(fs, pl, pr, l.length); return [back(Float32Array, pl, l.length), back(Float32Array, pr, l.length)]; }));
  }
  {
    const n = 1024 * 23, l = x.slice(0, n), r = x.slice(400, 400 + n), wet = signal(n, fs, 0.4);
    check('bus', withHeap([l, r, wet], (pl, pr, pw) => { rt._rs_bus_run(fs, 0.8, 0.3, pl, pr, pw, n); return [back(Float32Array, pl, n), back(Float32Array, pr, n)]; }));
  }
});
