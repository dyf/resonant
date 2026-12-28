/** Programs: whole steps in the neutral language (src/lang/neutral.js's loops side by side, src/parts/program.js), and the piano's. */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compile } from '../../src/lang/neutral.js';
import { emitProgramC, emitProgramWGSL, program, wgslBlock } from '../../src/parts/program.js';
import { PIANO } from '../../src/piano/step.js';

const NAMES = { N: { type: 'i', mut: false }, x: { type: 'f', mut: false }, w: { type: 'd', mut: false }, X: { type: 'f[]', mut: true, model: true }, Y: { type: 'f[]', mut: true, model: true }, W: { type: 'f[]', mut: false, model: true } };
const c = (code, more) => compile(code, { target: 'c', names: { ...NAMES }, where: 'test', ...more });
const w = (code, more) => compile(code, { target: 'wgsl', workers: 256, names: { ...NAMES }, where: 'test', ...more });

test('loops one after another and side by side, on both targets', () => {
  const one = 'for (k : 0 .. N) { let a = 2*k; }';
  assert.match(c(one), /for \(unsigned k = 0u, k_to = N; k < k_to; k\+\+\) \{\s*const unsigned a = 2u \* k;/);
  assert.match(w(one), /for \(var k = 0u; k < N; k\+\+\) \{/);
  const side = 'over (i : 0 .. N) { X[i] = x*W[i]; }';
  assert.match(c(side), /for \(unsigned i = 0u, i_to = N; i < i_to; i\+\+\)/);
  assert.match(w(side), /\(li \+ 256u - at_ % 256u\) % 256u; i < i_b; i \+= 256u\)/);   // a thread takes every 256th turn, from where the last over stopped
  const eights = c('over (i : 0 .. N by 8) { X[i] = x*W[i]; }');
  assert.match(eights, /& ~7u/);
  assert.match(eights, /vectorize\(assume_safety\)/);
  assert.doesNotMatch(c('var a = 0.0; for (i : 0 .. N by 8) { a += W[i]; }'), /assume_safety/);   // only an over promises that
});

test('sums: gathered by the GPU\'s threads, counted once when every thread knows them', () => {
  const code = 'sum a = 0.0; sum b[9] = d(0.0); over (i : 0 .. N) { a += W[i]; } b[1] += w*a; b[2] += 1.0; gather a, b; X_ = a + f(b[1]);';
  const names = { ...NAMES, X_: 'f' }, g = w(code, { names: { ...names } });
  assert.equal(g.match(/sum8\(/g).length, 2);   // ten numbers, eight at a time
  assert.match(g, /if \(li == 0u\) \{\s*b\[2u?\] \+= 1\.0/);
  assert.doesNotMatch(g, /if \(li == 0u\) \{\s*b\[1u?\]/);   // each thread adds its own share
  assert.doesNotMatch(c(code, { names: { ...names } }), /gather|sum8|li /);
});

test('precise numbers are doubles in C and floats on the GPU', () => {
  const code = 'var y = d(x); y = max(y*y, w); let z = sqrt(y); X_ = f(z);', names = { ...NAMES, X_: 'f' };
  const a = c(code, { names: { ...names } });
  assert.match(a, /double y = /);
  assert.match(a, /pa_maxd\(/);
  assert.match(a, /__builtin_sqrt\(/);
  assert.match(w(code, { names: { ...names } }), /var y: f32 = /);
});

test('the rules of loops side by side: what a GPU would do otherwise than C is an error', () => {
  const bad = (code, re, more) => assert.throws(() => c(code, more), re, code);
  const sum = 'sum a = 0.0; over (i : 0 .. N) { a += W[i]; } ';
  bad(`${sum} let b = 2.0*a;  if (b > 1.0) { }`, /not gathered/);
  bad(`${sum} gather a; a += 1.0;`, /'a' is gathered/);
  bad(`${sum} a = 1.0;`, /can only be added to/);
  bad(`${sum} gather a; gather a;`, /gathered already/);
  bad('if (x > 0.0) { gather; }', /gather cannot be in an if/);
  bad('over (i : 0 .. N) { gather; }', /gather cannot be in an over/);
  bad('over (i : 0 .. N) { over (j : 0 .. N) { } }', /an over cannot be in another/);
  bad('over (i : 0 .. N) { sum a = 0.0; }', /cannot be declared in an over/);
  bad('var a = 0.0; over (i : 0 .. N) { a += W[i]; }', /not this over's own: use a sum/);
  bad('X[0] = 1.0;', /can only change in an over/);
  bad('over (i : 0 .. N) { W[i] = 1.0; }', /'W'/);
  bad('over (i : 0 .. N) { X[i] = 1.0; } over (i : 0 .. N) { Y[i] = X[i]; }', /changed by another over: gather before/);
  c('over (i : 0 .. N) { X[i] = 1.0; } gather; over (i : 0 .. N) { Y[i] = X[i]; }');
  bad('for (k : 0 .. N) { over (i : 0 .. N) { Y[i] = X[i]; } over (i : 0 .. N) { X[i] = 1.0; } }', /changed by another over/);   // the next turn's first
  bad('over (i : 0 .. N) { Y[i] = X[i]; } over (i : 0 .. N) { X[i] = 1.0; }', /changed by another over/, { again: true });      // the next sample's
  bad('over (i : 0 .. N by 4) { }', /'by' takes only 8/);
  bad('let as = 1.0;', /'as' is a word of C or WGSL/);
});

test('a program in C and WGSL: its block, its arrays and what it keeps', () => {
  const p = program({ id: 'tiny', counts: ['N'], params: { g: 'd' }, states: { last: 'd' }, arrays: { X: 'state f', W: 'f', AT: 'i' }, outputs: ['o'],
    step: 'sum a = 0.0; over (i : 0 .. N) { let y = f(g)*X[AT[i]] + W[i]; X[AT[i]] = y; a += y; } gather a; out_o = a - f(last); last = d(a);' });
  const code = emitProgramC(p);
  assert.match(code, /double g;/);
  assert.match(code, /EXPORT void tiny_run\(tiny_block \*D, unsigned n\)/);
  assert.match(code, /D->last = last;/);
  const L = wgslBlock(p);
  assert.deepEqual(['n', 'N', 'g', 'o_X', 'o_W', 'o_AT'].map((k) => L.words[k]), [0, 1, 2, 3, 4, 5]);
  assert.equal(L.header, 4);
  const g = emitProgramWGSL(p);
  assert.match(g, /st\[given_\.o_X \+ \(ix\[given_\.o_AT \+ \(i\)\]\)\] = y;/);
  assert.match(g, /if \(li == 0u\) \{ st\[0\] = last; \}/);
  assert.throws(() => program({ ...p, params: { g: 'd' }, states: {}, arrays: { X: 'f' }, step: 'over (i : 0 .. N) { X[i] = 1.0; }' }) && emitProgramC(program({ id: 't', counts: ['N'], params: {}, states: {}, arrays: { X: 'f' }, outputs: [], step: 'over (i : 0 .. N) { X[i] = 1.0; }' })), /'X'/);
});

test('the piano\'s step is written for both', () => {
  assert.match(emitProgramC(PIANO), /EXPORT void piano_run\(/);
  const g = emitProgramWGSL(PIANO);
  assert.doesNotMatch(g, /double|undefined/);
});
