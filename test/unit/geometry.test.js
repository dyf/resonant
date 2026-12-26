import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { kick } from '../../src/instruments/kick.js';
import { tom } from '../../src/instruments/tom.js';
import { snare } from '../../src/instruments/snare.js';
import { parse, LangError } from '../../src/lang/lang.js';
import { compileGeometry, geometryOf, cppGeometry, hypot } from '../../src/lang/geometry.js';

test('every instrument has its geometry in the language, and it compiles to JavaScript and C++', () => {
  for (const spec of [...Object.values(INSTRUMENTS), snare, kick, tom]) {
    const c = compileGeometry(spec);
    assert.deepEqual(Object.keys(c.fields), spec.fields, spec.id);
    assert.equal(typeof geometryOf(spec).mask(0, 0.5), 'boolean', spec.id);
  }
  assert.match(cppGeometry(Object.values(INSTRUMENTS)), /static double geo_cymbal_h_thick\(/);
  assert.deepEqual(geometryOf(INSTRUMENTS.drum).variants, ['round', 'square', 'star', 'heart']);
});

test('geometry has its own built-ins, and only geometry', () => {
  const geo = { params: [], fields: [], carries: [], geometry: true, mode: 'helper', args: ['x', 'y'] };
  assert.doesNotThrow(() => parse('return pow(hypot(x, y), 2.0) + atan2(y, x) + floor(x) + spot(x, y);', geo));
  const update = { params: [], fields: [], carries: [], mode: 'update' };
  assert.throws(() => parse('un = hypot(1.0, 2.0);', update), LangError);
  assert.throws(() => parse('return U(0,0);', geo), LangError);   // geometry can't read the grid
});

test("the language's hypot is exactly rounded arithmetic", () => {
  assert.equal(hypot(3, 4), 5);
  assert.equal(hypot(45 / 51, 24 / 51), Math.sqrt((45 / 51) ** 2 + (24 / 51) ** 2));
});
