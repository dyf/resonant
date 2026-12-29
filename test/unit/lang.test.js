import { test } from 'node:test';
import assert from 'node:assert/strict';
import { law } from '../../src/engine/laws.js';
import { parse, emit, compileInstrument, LangError } from '../../src/lang/lang.js';
import { INSTRUMENTS } from '../../src/instruments/index.js';

const ctx = { params: ['a'], fields: ['k'], carries: ['m'], helpers: { h: 1 }, mode: 'update', where: 'test' };
const ok = (src) => parse(src, ctx);
const bad = (src, re, extra = {}) => assert.throws(() => parse(src, { ...ctx, ...extra }), (e) => e instanceof LangError && re.test(e.message), `expected ${re} for: ${src}`);

test('every instrument parses and checks', () => {
  for (const spec of Object.values(INSTRUMENTS)) assert.doesNotThrow(() => compileInstrument(spec), spec.name);
});

test('accepts the full language', () => {
  ok(`let x = U(-2,1) + F_k(0,0)*$a; var y = -x; if (x > 0.0 && !(y < 1e-3)) { y = h(x); } else if (x == 0.0) { y = 0.5; } else { y = max(abs(x), sqrt(2.0)); }
      un = y + PREV + C_m + hitF + fingerDamp + fingerForce; C_m = x; // comment`);
});

test('rejects mistakes with clear messages', () => {
  bad('un = 2;', /write 2\.0, not 2/);
  bad('un = $b;', /unknown parameter '\$b'/);
  bad('un = F_z(0,0);', /unknown field 'F_z'/);
  bad('un = C_z;', /unknown carried value 'C_z'/);
  bad('un = U(3,0);', /outside the stencil/);
  bad('un = U(0.5,0);', /whole numbers/);
  bad('un = foo(1.0);', /unknown function 'foo'/);
  bad('un = max(1.0);', /takes 2 arguments, got 1/);
  bad('un = q;', /unknown name 'q'/);
  bad('let x = 1.0; x = 2.0; un = x;', /declared with let/);
  bad('let x = 1.0; let x = 2.0; un = x;', /already declared/);
  bad('let x = 1.0;', /never sets 'un'/);
  bad('let x = un; un = 1.0;', /can be assigned but not read/);
  bad('un = 1.0 @ 2.0;', /unexpected character '@'/);
  bad('if (1.0 > 0.0) { let t = 1.0; } un = t;', /unknown name 't'/);   // block scoping
  bad('return 1.0;', /only allowed in helpers/);
  bad('let q = U(0,0); return q;', /only available in the update/, { mode: 'helper', args: [] });
  bad('let q = 1.0;', /must end with return/, { mode: 'helper', args: [] });
});

test('reports line and column', () => {
  assert.throws(() => parse('let x = 1.0;\n  un = y;', ctx), /line 2, column 8/);
});

test('a law: one text for both backends, setting only what it is given', () => {
  const l = law('a law', { args: ['x'], vars: ['v'], params: ['ah'] }, 'let y = exp(x)*$ah; v = v + y;');
  assert.equal(l('c'), 'const float y = (expf(x) * Q.ah);\nv = (v + y);');
  assert.equal(l('wgsl'), 'let y = (exp_acc(x) * Q.ah);\nv = (v + y);');   // (the kernels' own exp)
  assert.throws(() => law('a law', { args: ['x'] }, 'x = 1.0;'), /a law: 'x' was declared with let/);
  assert.throws(() => law('a law', {}, 'let y = z;'), /a law: unknown name 'z'/);
  assert.throws(() => law('a law', {}, 'return 1.0;'), /return is only allowed in helpers/);
});

test('emits the same structure to WGSL and C', () => {
  const ast = ok('let x = U(1,-1) * 2.0; un = x + F_k(-1,0) + C_m; C_m = exp(x);');
  const w = emit(ast, 'wgsl', { slot: 0 }), c = emit(ast, 'c');
  assert.match(w, /let x = \(A\[U\+k-1u\*G\+1u\] \* 2\.0\);/);
  assert.match(c, /const float x = \(A\[U\+k-1u\*G\+1u\] \* 2\.0f\);/);
  assert.match(w, /f_k_m1_00/); assert.match(c, /F_k\[k-1u\]/);
  assert.match(w, /c_m0 = exp\(x\)/); assert.match(c, /C_m\[k\] = expf\(x\)/);
});

test('instrument errors name the instrument', () => {
  const broken = { ...INSTRUMENTS.drum, name: 'Broken', update: 'un = 1;' };
  assert.throws(() => compileInstrument(broken), /Broken update: write 1\.0/);
});

test('controls: outputs set once, unconditionally, never read; the portable built-ins', async () => {
  const { compileControl, controlOf } = await import('../../src/lang/control.js');
  const out = { params: [], fields: [], carries: [], helpers: {}, control: true, mode: 'output', outputs: ['a', 'b'], args: ['t', 'fs'], where: 'test' };
  const okOut = (src) => parse(src, out);
  const badOut = (src, re) => assert.throws(() => parse(src, out), (e) => e instanceof LangError && re.test(e.message), `expected ${re} for: ${src}`);
  okOut('let x = pow(t, 1.5) + ceil(fs) - floor(fs); $a = x; $b = exp(x);');
  badOut('$a = 1.0;', /never assigns \$b/);
  badOut('$a = 1.0; $a = 2.0; $b = 0.0;', /'\$a' is already assigned/);
  badOut('$a = 1.0; $b = $a;', /'\$a' is an output; it can be assigned but not read/);
  badOut('if (t > 0.5) { $a = 1.0; } $b = 0.0;', /outside any if/);
  badOut('$a = 1.0; $c = 0.0;', /unknown output '\$c'/);
  badOut('$a = atan2(t, fs); $b = 0.0;', /unknown function 'atan2'/);
  assert.throws(() => parse('un = pow(1.0, 2.0);', ctx), /unknown function 'pow'/);   // the update keeps its own built-ins
  // emitted with the portable functions, both ways
  const ast = okOut('$a = pow(t, 1.5); $b = exp(ceil(t));');
  assert.match(emit(ast, 'js', { control: true, output: (n) => `P.${n}` }), /P\.a = pow\(t, 1\.5\);\nP\.b = exp\(Math\.ceil\(t\)\);/);
  assert.match(emit(ast, 'cpp', { control: true, output: (n) => `out[${n === 'a' ? 0 : 1}]` }), /out\[0\] = resonant::pm::pow\(t, 1\.5\);\nout\[1\] = resonant::pm::exp\(std::ceil\(t\)\);/);
  // every instrument's compile; an unset or null setting takes its input's default
  for (const spec of Object.values(INSTRUMENTS)) assert.doesNotThrow(() => compileControl(spec), spec.name);
  const s = INSTRUMENTS.cymbal, ui = { shape: 'crash', tension: 0.5, damp: 0.3 };
  assert.deepEqual(controlOf(s).setParams(ui, 48000, 2, 30), controlOf(s).setParams({ ...ui, wash: 0.5, size: null }, 48000, 2, 30));
});
