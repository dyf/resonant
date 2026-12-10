/**
 * The C++ runtime's parameters module (runtime/src/params.cpp) against src/engine/params.js, on the same inputs
 * (docs/native.md, step 3, module 1). Needs the Emscripten build: npm run runtime.
 *
 * Every instrument, at several rates and step counts, runs a random script of hits, finger presses and rubs, actuator moves
 * and parameter changes (ramps), batch by batch in odd sizes; after each batch the blocks must match, words of
 * integers exactly and floats to an ulp (Math.exp and pow differ from the C library's in the last bit of a double
 * now and then), and so must the excitation's state.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { layout, makeExcitation, packParams, rampTo, addHit, advance, retime, gridLaplacian, fingerActive } from '../../src/engine/params.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

const F = { finger: 0, fx: 1, fy: 2, frad: 3, press: 4, rub: 5, mk: 6, seed: 7, samp: 8, az: 9, av: 10, aT: 11, aw: 12, nhits: 13, lastHit: 14 };

function rng(seed) {   // mulberry32
  return () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = seed;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const specIndex = (id) => { for (let s = 0; s < rt._rs_spec_count(); s++) if (rt.UTF8ToString(rt._rs_spec_id(s)) === id) return s; return -1; };
function doubles(xs) { const p = rt._malloc(8 * xs.length); rt.HEAPF64.set(xs, p / 8); return p; }

function ulps(a, b) {   // distance between two float32s in units of the last place
  if (a === b) return 0;
  const i = new Int32Array(new Float32Array([a, b]).buffer);
  return Math.abs(i[0] - i[1]);
}

test('the instruments the runtime was built with are the kit', { skip }, () => {
  assert.deepEqual(Array.from({ length: rt._rs_spec_count() }, (_, s) => rt.UTF8ToString(rt._rs_spec_id(s))), Object.keys(INSTRUMENTS));
  for (const spec of Object.values(INSTRUMENTS)) {
    const s = specIndex(spec.id), lay = layout(spec);
    assert.equal(rt._rs_layout_size(s), lay.size, spec.id);
    for (const n of lay.names) {
      const p = rt.stringToNewUTF8(n);
      assert.equal(rt._rs_layout_off(s, p), lay.off[n], `${spec.id}.${n}`);
      rt._free(p);
    }
  }
});

for (const spec of Object.values(INSTRUMENTS)) for (const [fs, K] of [[48000, 1], [48000, 4], [44100, 2], [96000, 3]]) {
  test(`parameter blocks match: ${spec.id} at ${fs} Hz, ${K} steps a sample`, { skip }, () => {
    const s = specIndex(spec.id), lay = layout(spec), r = rng(fs * 7 + K + spec.id.length);
    const block = new ArrayBuffer(lay.size), f32 = new Float32Array(block), u32 = new Uint32Array(block);
    const out = rt._malloc(lay.size), ex = makeExcitation(), cx = rt._rs_ex_new();
    const set = (f, v) => rt._rs_ex_set(cx, F[f], v);
    ex.frad = 3.5; ex.mk = 1234; set('frad', 3.5); set('mk', 1234);
    const newP = () => spec.params.map(() => 1e-3 + r() * (r() < 0.5 ? 1 : 1e-4));
    let P = newP(), prev = null;
    const obj = (arr) => Object.fromEntries(spec.params.map((n, i) => [n, arr[i]]));
    let worst = 0;
    for (let b = 0; b < 300; b++) {
      const op = r();
      if (op < 0.15) {
        const h = { x: 5 + 40 * r(), y: 5 + 40 * r(), w: 0.3 + 3 * r(), amp: r(), durS: 1 + Math.floor(40 * r()) }, at = ex.samp + Math.floor(300 * r());
        addHit(ex, h, at); rt._rs_add_hit(cx, h.x, h.y, h.w, h.amp, h.durS, at);
      } else if (op < 0.25) {
        ex.finger = !ex.finger; ex.fpos = [50 * r(), 50 * r()];
        set('finger', ex.finger ? 1 : 0); set('fx', ex.fpos[0]); set('fy', ex.fpos[1]);
      } else if (op < 0.29) {
        ex.rub = r(); set('rub', ex.rub);   // a rub on the surface (src/core/voices.js)
      } else if (op < 0.34) {
        ex.act.T = r() - 0.5; ex.act.w = 50 + 500 * r(); set('aT', ex.act.T); set('aw', ex.act.w);
      } else if (op < 0.45) {
        prev = P; P = newP();
        const changed = r() < 0.2, over = r() < 0.5 ? 0.03 : 0.002 * r();
        rampTo(ex, spec, obj(P), obj(prev), fs, changed, over);
        const pp = doubles(P), pq = doubles(prev);
        rt._rs_ramp_to(s, cx, pp, pq, fs, changed ? 1 : 0, over);
        rt._free(pp); rt._free(pq);
      }
      const k = [1, 7, 64, 128, 128, 333][Math.floor(6 * r())];
      packParams(spec, lay, ex, obj(P), K, k, fs, f32, u32);
      const pp = doubles(P);
      rt._rs_pack(s, cx, pp, K, k, fs, out);
      rt._free(pp);
      const cf = new Float32Array(rt.HEAPU8.buffer, out, lay.size / 4), cu = new Uint32Array(rt.HEAPU8.buffer, out, lay.size / 4);
      for (let w = 0; w < lay.size / 4; w++) {
        const name = w < 32 ? `hit word ${w}` : lay.names[w - 32] ?? 'padding';
        if (w >= 32 && w < 36) assert.equal(cu[w], u32[w], `batch ${b}: ${name}`);
        else { const d = ulps(cf[w], f32[w]); worst = Math.max(worst, d); assert.ok(d <= 1, `batch ${b}: ${name} ${cf[w]} vs ${f32[w]}`); }
      }
      const near = (a, c, what) => assert.ok(Math.abs(a - c) <= 1e-12 * Math.max(1, Math.abs(c)), `batch ${b}: ${what} ${a} vs ${c}`);
      near(rt._rs_ex_get(cx, F.samp), ex.samp, 'samp'); near(rt._rs_ex_get(cx, F.press), ex.press, 'press');
      near(rt._rs_ex_get(cx, F.rub), ex.rub, 'rub'); near(rt._rs_ex_get(cx, F.az), ex.act.z, 'actuator z');
      near(rt._rs_ex_get(cx, F.av), ex.act.v, 'actuator v');
      assert.equal(rt._rs_ex_get(cx, F.seed), ex.seed, `batch ${b}: seed`);
      assert.equal(rt._rs_ex_get(cx, F.nhits), ex.hits.length, `batch ${b}: hits`);
      assert.equal(rt._rs_ex_get(cx, F.lastHit), ex.lastHit ?? -1e9, `batch ${b}: last hit`);
      assert.equal(!!rt._rs_ex_active(cx), fingerActive(ex), `batch ${b}: finger active`);
    }
    rt._rs_ex_free(cx); rt._free(out);
  });
}

test('advance alone, retime and the Laplacian match', { skip }, () => {
  const r = rng(99), ex = makeExcitation(), cx = rt._rs_ex_new();
  ex.finger = true; rt._rs_ex_set(cx, F.finger, 1); ex.act = { z: 0.2, v: -1, T: 0.5, w: 300 };
  rt._rs_ex_set(cx, F.az, 0.2); rt._rs_ex_set(cx, F.av, -1); rt._rs_ex_set(cx, F.aT, 0.5); rt._rs_ex_set(cx, F.aw, 300);
  for (let i = 0; i < 50; i++) {
    const k = 1 + Math.floor(500 * r());
    advance(ex, k, 44100); rt._rs_advance(cx, k, 44100);
    assert.ok(Math.abs(rt._rs_ex_get(cx, F.az) - ex.act.z) <= 1e-12 && Math.abs(rt._rs_ex_get(cx, F.press) - ex.press) <= 1e-12);
  }
  rt._rs_ex_free(cx);
  const G = 24, n = G * G, cur = Float32Array.from({ length: n }, () => r() - 0.5), prev = Float32Array.from({ length: n }, () => r() - 0.5);
  const ix = Uint32Array.from({ length: (G - 4) * (G - 4) }, (_, i) => (2 + Math.floor(i / (G - 4))) * G + 2 + (i % (G - 4)));
  const pc = rt._malloc(4 * n), pp = rt._malloc(4 * n), po = rt._malloc(4 * n), pi = rt._malloc(4 * ix.length);
  rt.HEAPF32.set(cur, pc / 4); rt.HEAPF32.set(prev, pp / 4); rt.HEAPU32.set(ix, pi / 4);
  for (const ratio of [0.5, 0.75, 2, 3]) {
    rt._rs_retime(pc, pp, po, n, ratio);
    assert.deepEqual(new Float32Array(rt.HEAPU8.buffer, po, n), retime(cur, prev, ratio), `retime ${ratio}`);
  }
  rt._rs_laplacian(G, pi, ix.length, pc, po, n);
  assert.deepEqual(new Float32Array(rt.HEAPU8.buffer, po, n), gridLaplacian({ G, ix }, cur));
  for (const p of [pc, pp, po, pi]) rt._free(p);
});
