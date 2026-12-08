import { test } from 'node:test';
import assert from 'node:assert/strict';
import { tokens, text, declarations } from '../../src/engine/wgsl-tokens.js';
import { genWGSLKit } from '../../src/engine/wgsl-kit.js';
import { DRUM2_KIND } from '../../src/kick/wgsl.js';
import { GUITAR_KIND } from '../../src/strings/wgsl.js';

// WGSL as tokens (src/engine/wgsl-tokens.js) and the kit's rewrite on them (src/engine/wgsl-kit.js)
const SRC = `enable subgroups;
// a comment naming st[0] and Q.x
struct Params { n: u32, st: f32 };
@group(0) @binding(0) var<uniform> Q: Params;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
var<workgroup> sh: array<f32, 64>;
var<workgroup> wn: u32;
const K = 3u;
fn helper(x: f32) -> f32 { return x * f32(K); }
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
  let a = Q.st + st[li + K]; sh[li] = helper(a); wn = li; let b = workgroupUniformLoad(&wn);
  st[Q.n] = sh[0u];
}`;

test('wgsl tokens: written back exactly; a module split into its declarations', () => {
  assert.equal(text(tokens(SRC)), SRC);
  const d = declarations(tokens(SRC));
  assert.deepEqual(d.map((x) => [x.kind, x.name ?? null, x.space ?? null]), [
    ['enable', null, null], ['struct', 'Params', null], ['var', 'Q', 'uniform'], ['var', 'st', 'storage'], ['var', 'sh', 'workgroup'],
    ['var', 'wn', 'workgroup'], ['const', 'K', null], ['fn', 'helper', null], ['fn', 'main', null]]);
  assert.ok(d.at(-1).entry && !d.at(-2).entry);
});

test('kit: an instrument rewritten by its structure: regions, W, suffixes, fields and comments left alone', () => {
  const kind = { wgsl: () => SRC };
  const { code } = genWGSLKit([{ modal: true, kind, name: 'x', bases: { st: 100 }, groups: 1 }], 64);
  assert.match(code, /struct Params_0 \{ n: u32, st: f32 \};/);                  // the field called st stays
  assert.match(code, /let a = Q_0\.st \+ rw\[100u \+ \(li \+ K_0\)\];/);
  assert.match(code, /W\[0u \+ \(li\)\] = helper_0\(a\);/);                      // a workgroup array: a region of W
  assert.match(code, /W\[64u\] = bitcast<f32>\(li\);/);                         // a u32: bit-cast in
  assert.match(code, /bitcast<u32>\(workgroupUniformLoad\(&W\[64u\]\)\)/);       // and out
  assert.match(code, /rw\[100u \+ \(Q_0\.n\)\] = W\[0u \+ \(0u\)\];/);
  assert.match(code, /fn run_0\(li: u32\)/);
  assert.match(code, /a comment naming st\[0\] and Q\.x/);                      // comments as they were
  assert.doesNotMatch(code, /var<storage, read_write> st|fn main\(@builtin\(local_invocation_index\) li: u32\) \{\n  let a/);
});

test('kit: two assemblies in one kernel, each with its own names', () => {
  const B = { st: 0, tape: 10, md: 20, ix: 30 };
  const { code, groups } = genWGSLKit([{ modal: true, kind: DRUM2_KIND, name: 'kick', bases: B, groups: 1 }, { modal: true, kind: GUITAR_KIND, name: 'guitar', bases: { st: 1000, tape: 2000, md: 3000, ix: 4000 }, groups: 1 }], 256);
  assert.equal(groups, 2);
  assert.match(code, /fn run_0\(/); assert.match(code, /fn run_1\(/);
  assert.match(code, /struct Params_0 \{/); assert.match(code, /struct Params_1 \{/);
  assert.doesNotMatch(code, /[^\w]Q\./);                                             // every block is Q_i
  assert.equal((code.match(/var<uniform>/g) ?? []).length, 2);
});
