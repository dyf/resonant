/** Programs: whole steps in the neutral language (src/lang/neutral.js's loops side by side, src/lang/program.js), and the piano's. */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compile } from '../../src/lang/neutral.js';
import { cLayout, emitProgramC, program } from '../../src/lang/program.js';
import { BASS } from '../../src/strings/step.js';
import { PIANO } from '../../src/piano/step.js';

const NAMES = { N: { type: 'i', mut: false }, x: { type: 'f', mut: false }, w: { type: 'd', mut: false }, X: { type: 'f[]', mut: true, model: true }, Y: { type: 'f[]', mut: true, model: true }, W: { type: 'f[]', mut: false, model: true } };
const c = (code, more) => compile(code, { names: { ...NAMES }, where: 'test', ...more });

test('loops one after another and side by side', () => {
  const one = 'for (k : 0 .. N) { let a = 2*k; }';
  assert.match(c(one), /for \(unsigned k = 0u, k_to = N; k < k_to; k\+\+\) \{\s*const unsigned a = 2u \* k;/);
  const side = 'over (i : 0 .. N) { X[i] = x*W[i]; }';
  assert.match(c(side), /for \(unsigned i = 0u, i_to = N; i < i_to; i\+\+\)/);
  const eights = c('over (i : 0 .. N by 8) { X[i] = x*W[i]; }');
  assert.match(eights, /& ~7u/);
  assert.match(eights, /vectorize\(assume_safety\)/);
  assert.doesNotMatch(c('var a = 0.0; for (i : 0 .. N by 8) { a += W[i]; }'), /assume_safety/);   // only an over promises that
});

test('sums: what is outside an over is only added to in it', () => {
  const code = 'var a = 0.0; array b[9] = d(0.0); over (i : 0 .. N) { a += W[i]; b[i%9] -= d(W[i]); } b[1] += w*a; X_ = a + f(b[1]);';
  const out = c(code, { names: { ...NAMES, X_: 'f' } });
  assert.match(out, /float a = 0\.0f;/);
  assert.match(out, /double b\[9\] = \{0\};/);
});

test('precise numbers are doubles', () => {
  const a = c('var y = d(x); y = max(y*y, w); let z = sqrt(y); X_ = f(z);', { names: { ...NAMES, X_: 'f' } });
  assert.match(a, /double y = /);
  assert.match(a, /pa_maxd\(/);
  assert.match(a, /__builtin_sqrt\(/);
});

test('the rules of loops side by side: turns that could meet are an error', () => {
  const bad = (code, re) => assert.throws(() => c(code), re, code);
  bad('over (i : 0 .. N) { over (j : 0 .. N) { } }', /an over cannot be in another/);
  bad('var a = 0.0; over (i : 0 .. N) { a = W[i]; }', /not this over's own: it can only be added to/);
  bad('var a = 0.0; over (i : 0 .. N) { a *= W[i]; }', /can only be added to/);
  bad('var a = 0.0; over (i : 0 .. N) { a += W[i]; X[i] = a; }', /'a' is added to by this over/);
  bad('var a = 0.0; over (i : 0 .. N) { X[i] = a; a += W[i]; }', /'a' is added to by this over/);
  bad('var a = 0.0; over (i : 0 .. N) { a += a*W[i]; }', /'a' is added to by this over/);
  bad('array b[2] = 0.0; over (i : 0 .. N) { b[0] += W[i]; if (b[1] > 1.0) { X[i] = 1.0; } }', /'b' is added to by this over/);
  c('var a = 0.0; over (i : 0 .. N) { let a = W[i]; X[i] = a; }');   // its own a
  c('var a = 0.0; over (i : 0 .. N) { a += W[i]; } over (i : 0 .. N) { X[i] = a; }');
  bad('over (i : 0 .. N) { W[i] = 1.0; }', /'W'/);
  bad('over (i : 0 .. N by 4) { }', /'by' takes only 8/);
  bad('let auto = 1.0;', /'auto' is a word of C/);
});

test('a program: its block, its arrays and what it keeps', () => {
  const p = program({ id: 'tiny', counts: ['N'], params: { g: 'd' }, states: { last: 'd' }, arrays: { X: 'state f', W: 'f', AT: 'i' }, outputs: ['o'],
    step: 'var a = 0.0; over (i : 0 .. N) { let y = f(g)*X[AT[i]] + W[i]; X[AT[i]] = y; a += y; } out_o = a - f(last); last = d(a);' });
  const code = emitProgramC(p);
  assert.match(code, /double g;/);
  assert.match(code, /EXPORT void tiny_run\(tiny_block \*D, unsigned n\)/);
  assert.match(code, /D->last = last;/);
  assert.match(code, /const float \*W;/);
  assert.throws(() => emitProgramC(program({ id: 't', counts: ['N'], params: {}, states: {}, arrays: { X: 'f' }, outputs: [], step: 'over (i : 0 .. N) { X[i] = 1.0; }' })), /'X'/);
});

test('a program in the runtime\'s own block: sizes, events, a piece of C', () => {
  const def = { id: 'own', counts: ['M'], params: ['g'], states: ['v'], arrays: { X: 'state f M', AT: 'i M+1' }, outputs: ['o'],
    events: { hit: { args: ['by'], code: 'v += by;' } }, c: { more: { helpers: 'static int help;\n', code: 'v += X[0];' } }, step: 'call more; out_o = g*v;' };
  const p = program(def), L = cLayout(p), out = emitProgramC(p);
  assert.deepEqual(p.arrays.map((a) => a.size), [{ count: 'M', add: 0 }, { count: 'M', add: 1 }]);
  assert.deepEqual(L.arrays, ['X', 'AT', 'out_o']);
  assert.match(out, /static int help;\nEXPORT void own_run\(unsigned \*H, unsigned n\)/);
  assert.match(out, /const float by = A_\[0\];\nv \+= by;/);
  assert.match(out, /\{\nv \+= X\[0\];\n\}/);
  const bad = (more, re) => assert.throws(() => emitProgramC(program({ ...def, ...more })), re);
  bad({ arrays: { X: 'state f M', Y: 'f' } }, /array Y needs a size/);
  bad({ arrays: { X: 'state f N' } }, /array X needs a size, a count/);
  bad({ arrays: { X: 'real' } }, /array X: 'real'/);
  bad({ states: { v: 'd' } }, /holds no precise numbers/);
  bad({ states: ['v', 'g'] }, /g is declared twice/);
  bad({ step: 'call less;' }, /no piece of C called 'less'/);
  bad({ step: 'over (i : 0 .. M) { call more; }' }, /cannot be in an over/);
  bad({ events: { hit: { args: ['a', 'b', 'c', 'd', 'e'], code: '' } } }, /more than 4 arguments/);
  bad({ arrays: { X: 'state f' } }, /events need the runtime's own block/);
});

test('the strings\' programs hold a set of tables for each that may change', () => {
  for (const n of ['K1', 'UDH', 'LAM', 'PA', 'PLK']) assert.ok(BASS.arrays.some((a) => a.name === `${n}n` && a.state), n);
});

test('the piano\'s step is a program', () => {
  assert.match(emitProgramC(PIANO), /EXPORT void piano_run\(/);
});
