import { test } from 'node:test';
import assert from 'node:assert/strict';
import { reindex, emitWGSL, wgslLayout } from '../../src/parts/assembly.js';
import { compile } from '../../src/lang/neutral.js';
import { DRUM2 } from '../../src/parts/drum2.js';
import { skip, KickEngine } from '../engine.js';
import { kick } from '../../src/instruments/kick.js';
import { strikeWeights } from '../../src/kick/model.js';
import { maxAbs } from './helpers.js';

test('the neutral language reads the same on both targets', () => {
  const code = 'let a = max(x, 1e-30); var b = 0.5*a; repeat (30) { b += 1.0; if (b > f(N)) { break; } } once { buf[idx(b)] = a; }';
  const names = { x: 'f', N: 'i', buf: 'f[]' };
  const c = compile(code, { target: 'c', names });
  assert.match(c, /const float a = pa_max\(x, 1e-30f\);/);
  assert.match(c, /float b = 0\.5f \* a;/);
  assert.match(c, /for \(unsigned it0_ = 0u; it0_ < 30u; it0_\+\+\)/);
  assert.match(c, /\(\(float\)\(N\)\)/);
  assert.match(c, /buf\[\(\(unsigned\)\(b\)\)\] = a;/);
  const w = compile(code, { target: 'wgsl', names, index: (n, k) => `st[o + (${k})]` });
  assert.match(w, /let a: f32 = max\(x, 1e-30\);/);
  assert.match(w, /for \(var it0_ = 0u; it0_ < 30u; it0_\+\+\)/);
  assert.match(w, /f32\(N\)/);
  assert.match(w, /if \(li == 0u\) \{\s*st\[o \+ \(u32\(b\)\)\] = a;\s*\}/);
  assert.equal(reindex('a[b[i] + 1] + a[2]', 'a', (k) => `st[o + (${k})]`), 'st[o + (b[i] + 1)] + st[o + (2)]');
});

test('the neutral language: mistakes are errors, with where they are', () => {
  const bad = (code, re) => assert.throws(() => compile(code, { target: 'c', names: { x: 'f', N: 'i', buf: 'f[]' }, refs: ['u', 'up'], where: 'test' }), re);
  bad('let a = y;', /unknown name 'y' \(line 1, column 9\)/);
  bad('let a = x; a = 1.0;', /'a' is a let/);
  bad('let a = max(x);', /max takes 2 arguments, not 1/);
  bad('let a = x + N;', /mixes a float and an index/);
  bad('buf[x] = 1.0;', /index of 'buf' must be a whole number/);
  bad('if (x) { }', /condition of an if/);
  bad('break;', /break outside a repeat/);
  bad('let a = x * 2.0', /expected ';'/);
  bad('let a = sin(x);', /unknown function 'sin'/);
  bad('@q = 1.0;', /no per-mode value '@q'/);
});

test('the drum assembly lays out its parameter block and state for the GPU', () => {
  const L = wgslLayout(DRUM2);
  assert.equal(L.u32[0], 'n');
  for (const k of ['M', 'e0', 'e1', 'NC', 'DLEN']) assert.ok(L.u32.includes(k), k);
  for (const k of ['h', 'Kb', 'betaB']) assert.ok(L.f32.includes(k), k);
  assert.deepEqual(DRUM2.events.map((e) => [e.name, e.args]), [['stroke', ['sV', 'sHold', 'land']], ['release', []]]);
  for (const k of ['r_batter', 'r_reso', 'zb', 'Fc', 'hold', 'wm1']) assert.ok(k in L.states, k);
  const w = emitWGSL(DRUM2, { WG: 256 });
  assert.match(w, /@compute @workgroup_size\(256\)\nfn main\(/);
  assert.deepEqual(w.match(/@\w+/g).filter((x) => !['@compute', '@group', '@binding', '@builtin', '@workgroup_size'].includes(x)), []);   // every per-mode reference resolved
});

/** The kick's drum2 assembly in the engine, its beater and both mics set, to drive directly. */
function drum(ui = { tension: 0.4, damp: 0.3, hard: 0.55, reso: 0.2, port: 0 }) {
  const m = kick.build(ui, 48000), e = new KickEngine();
  e.setModel(m); e.setBeater(kick.beater(ui.hard)); e.setOutside({ front: 1, top: 1 });
  return { m, c: e.c };
}

test('a stroke landing somewhere new mid-batch is the same as moving there before it', { skip }, () => {
  const n = 3000, at = 700;
  const a = drum(), w = strikeWeights(a.m, 0.6);
  a.c.run(at);
  a.c.array('KINn').set(w);
  const A = { inside: Float32Array.from(a.c.run(n, [{ name: 'stroke', at: 0, args: { sV: 1.2, land: 1 } }]).inside) };
  const b = drum();
  b.c.run(at);
  b.c.array('KIN').set(w);
  const B = b.c.run(n, [{ name: 'stroke', at: 0, args: { sV: 1.2 } }]);
  assert.ok(maxAbs(A.inside) > 1);
  assert.deepEqual(Array.from(A.inside), Array.from(B.inside));
  // ...and an event at sample k of a batch is the same as one at the start of the next
  const c = drum();
  const C = Float32Array.from(c.c.run(at + n, [{ name: 'stroke', at, args: { sV: 1.2 } }]).inside);
  const d = drum(); d.c.run(at);
  const D = d.c.run(n, [{ name: 'stroke', at: 0, args: { sV: 1.2 } }]).inside;
  assert.deepEqual(Array.from(C.subarray(at)), Array.from(D));
});

test('a held stroke and its release: the beater stays in, then comes back', { skip }, () => {
  const { c } = drum();
  c.run(4800, [{ name: 'stroke', at: 0, args: { sV: 1.5, sHold: 40 } }]);
  assert.ok(c.get('Fc') > 20, `held: ${c.get('Fc')} N`);
  c.run(4800, [{ name: 'release', at: 0 }]);
  assert.equal(c.get('Fc'), 0);
  assert.ok(c.get('zb') < 0);
});

test('events in one batch run in sample order, several of a kind', { skip }, () => {
  // a stroke, a release, a second stroke: as three batches cut at those samples
  const ev = [{ name: 'stroke', at: 2000, args: { sV: 1 } }, { name: 'stroke', at: 100, args: { sV: 2, sHold: 30 } }, { name: 'release', at: 900 }];
  const a = drum(), A = Float32Array.from(a.c.run(4000, ev).inside);
  const b = drum(), parts = [];
  b.c.run(100);
  parts.push(Float32Array.from(b.c.run(800, [ev[1]].map((e) => ({ ...e, at: 0 }))).inside));
  parts.push(Float32Array.from(b.c.run(1100, [{ name: 'release', at: 0 }]).inside));
  parts.push(Float32Array.from(b.c.run(2000, [{ name: 'stroke', at: 0, args: { sV: 1 } }]).inside));
  assert.deepEqual(Array.from(A.subarray(100)), parts.flatMap((x) => Array.from(x)));
});

