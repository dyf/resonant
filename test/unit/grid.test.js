import { splitFloats } from '../../src/engine/wgsl-split.js';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { SHAPE_NAMES } from '../../src/instruments/shapes.js';
import { buildGrid, nearestInside } from '../../src/engine/grid.js';
import { layout, makeExcitation, packParams, addHit } from '../../src/engine/params.js';
import { STENCIL_RADIUS } from '../../src/lang/lang.js';

test('inside cells keep clear of the grid edge, for every instrument, shape and size', () => {
  for (const spec of Object.values(INSTRUMENTS)) for (const shape of SHAPE_NAMES) for (const G of [16, 28, 44, 64, 96]) {
    const g = buildGrid(spec, G, (spec.grid.gpu.R * G) / spec.grid.gpu.G, { shape });
    assert.ok(g.ix.length > 0, `${spec.id} ${shape} ${G}`);
    for (const k of g.ix) {
      const i = k % G, j = (k / G) | 0;
      assert.ok(i >= STENCIL_RADIUS && j >= STENCIL_RADIUS && i < G - STENCIL_RADIUS && j < G - STENCIL_RADIUS);
    }
  }
});

test('default GPU grids fit in 32 KB of workgroup memory', () => {
  for (const spec of Object.values(INSTRUMENTS)) {
    // two plates in contact run one workgroup each, holding a (G/2)^2 window (engine/wgsl-split.js)
    const floats = spec.contact ? splitFloats(spec.grid.gpu.G, 512) : 2 * spec.grid.gpu.G ** 2;
    assert.ok(floats * 4 <= 32768, spec.id);
  }
});

test('parameter block layout is 16-byte aligned and puts the engine values first', () => {
  for (const spec of Object.values(INSTRUMENTS)) {
    const lay = layout(spec);
    assert.equal(lay.size % 16, 0);
    assert.equal(lay.off.steps, 32);
    assert.equal(lay.off[spec.params[0]], 32 + 18);   // 4 u32 + 14 f32 engine values
    assert.ok(lay.size >= (32 + lay.names.length) * 4);
  }
});

test('packParams schedules hits relative to the batch and retires finished ones', () => {
  const spec = INSTRUMENTS.drum, lay = layout(spec), ex = makeExcitation();
  const f32 = new Float32Array(lay.size / 4), u32 = new Uint32Array(f32.buffer);
  addHit(ex, { x: 10, y: 11, w: 2, amp: 0.5, durS: 4 }, 100);
  ex.samp = 90;
  packParams(spec, lay, ex, { c2: 0.1, s0: 0, s1: 0 }, 1, 16, 48000, f32, u32);
  assert.equal(f32[16], 10);        // starts 10 samples into this batch
  assert.equal(f32[17], 4);
  assert.equal(u32[lay.off.steps], 16);
  assert.equal(ex.samp, 106);
  packParams(spec, lay, ex, { c2: 0.1, s0: 0, s1: 0 }, 1, 16, 48000, f32, u32);
  assert.equal(ex.hits.length, 0);  // ended at sample 104
  for (let i = 0; i < 6; i++) addHit(ex, { x: i, y: 0, w: 1, amp: 1, durS: 3 }, 0);
  assert.equal(ex.hits.length, 4);  // at most four at once
});

test('nearestInside finds an inside cell', () => {
  const g = buildGrid(INSTRUMENTS.cymbal, 64, 25.6, {});
  assert.equal(g.inside[nearestInside(g, 32, 32)], 1);   // centre is the mounting hole
  assert.equal(g.inside[nearestInside(g, 0, 0)], 1);
});
