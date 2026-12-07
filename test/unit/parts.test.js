import { test } from 'node:test';
import assert from 'node:assert/strict';
import { toC, toWGSL, reindex, emitWGSL, wgslLayout } from '../../src/parts/assembly.js';
import { AssemblyCpu } from '../../src/parts/cpu.js';
import { DRUM2, drum2Model, drum2Params } from '../../src/parts/drum2.js';
import { kick } from '../../src/instruments/kick.js';
import { strikeWeights } from '../../src/kick/model.js';
import { wasmInstance, maxAbs } from './helpers.js';

test('the neutral language reads the same on both targets', () => {
  const code = 'let a = max(x, 1e-30); var b = 0.5*a; repeat (30) { b += 1.0; if (b > f(N)) { break; } } once { buf[idx(b)] = a; }';
  const c = toC(code);
  assert.match(c, /const float a = pa_max\(x, 1e-30f\);/);
  assert.match(c, /float b = 0\.5f\*a;/);
  assert.match(c, /for \(int it_ = 0; it_ < 30; it_\+\+\)/);
  assert.match(c, /\(float\)\(N\)/);
  assert.match(c, /\{ buf\[\(unsigned\)\(b\)\] = a; \}/);
  const w = toWGSL(code);
  assert.match(w, /let a = max\(x, 1e-30\);/);
  assert.match(w, /for \(var it_ = 0; it_ < 30; it_\+\+\)/);
  assert.match(w, /f32\(N\)/);
  assert.match(w, /if \(li == 0u\) \{ buf\[u32\(b\)\] = a; \}/);
  assert.equal(reindex('a[b[i] + 1] + a[2]', 'a', (k) => `st[o + (${k})]`), 'st[o + (b[i] + 1)] + st[o + (2)]');
});

test('the drum assembly lays out its parameter block and state for the GPU', () => {
  const L = wgslLayout(DRUM2);
  assert.equal(L.u32[0], 'n');
  for (const k of ['M', 'e0', 'e1', 'NC', 'DLEN', 'at_stroke', 'at_release']) assert.ok(L.u32.includes(k), k);
  for (const k of ['h', 'Kb', 'sV', 'land', 'betaB']) assert.ok(L.f32.includes(k), k);
  for (const k of ['r', 'zb', 'Fc', 'hold', 'wm1']) assert.ok(k in L.states, k);
  const w = emitWGSL(DRUM2, { WG: 256 });
  assert.match(w, /@compute @workgroup_size\(256\)\nfn main\(/);
  assert.deepEqual(w.match(/@\w+/g).filter((x) => !['@compute', '@group', '@binding', '@builtin', '@workgroup_size'].includes(x)), []);   // every per-mode reference resolved
});

function drum(ui = { tension: 0.4, damp: 0.3, hard: 0.55, reso: 0.2, port: 0 }) {
  const m = kick.build(ui, 48000), c = new AssemblyCpu(wasmInstance(), DRUM2).load(drum2Model(m));
  for (const [k, v] of Object.entries(drum2Params(m, kick.beater(ui.hard), { front: 1, top: 1 }))) c.set(k, v);
  return { m, c };
}

test('a stroke landing somewhere new mid-batch is the same as moving there before it', () => {
  const n = 3000, at = 700;
  const a = drum(), w = strikeWeights(a.m, 0.6);
  a.c.run(at);
  a.c.array('KINn').set(w);
  a.c.set('sV', 1.2); a.c.set('land', 1);
  const A = a.c.run(n, { stroke: 0 });
  const b = drum();
  b.c.run(at);
  b.c.array('KIN').set(w);
  b.c.set('sV', 1.2); b.c.set('land', 0);
  const B = b.c.run(n, { stroke: 0 });
  assert.ok(maxAbs(A.inside) > 1);
  assert.deepEqual(Array.from(A.inside), Array.from(B.inside));
  // ...and an event at sample k of a batch is the same as one at the start of the next
  const c = drum(); c.c.set('sV', 1.2);
  const C = Float32Array.from(c.c.run(at + n, { stroke: at }).inside);
  const d = drum(); d.c.run(at); d.c.set('sV', 1.2);
  const D = d.c.run(n, { stroke: 0 }).inside;
  assert.deepEqual(Array.from(C.subarray(at)), Array.from(D));
});

test('a held stroke and its release: the beater stays in, then comes back', () => {
  const { c } = drum();
  c.set('sV', 1.5); c.set('sHold', 40);
  c.run(4800, { stroke: 0 });
  assert.ok(c.get('Fc') > 20, `held: ${c.get('Fc')} N`);
  c.run(4800, { release: 0 });
  assert.equal(c.get('Fc'), 0);
  assert.ok(c.get('zb') < 0);
});
