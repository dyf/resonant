/**
 * The grids (runtime/src/grid.cpp, with each instrument's outlines and fields: runtime/src/*_spec.cpp). Needs npm run runtime.
 *
 * Every instrument and outline, over grid sizes from 16 to 128, at the instrument's own scale and at two others: the cells inside
 * keep clear of the edge, and the rest is what they say (their numbers, the rows, the nearest one to a place); and the cells, the
 * drawing's mask and the fields are as they were, to the bit, frozen (test/fixtures/grid.json).
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rt, skip } from '../engine.js';
import { GRIDS, withGrid, gridOf } from '../grids.js';
import { frozen } from '../fixtures/frozen.js';

const REACH = 2;   // the stencil's (resonant/grid.hpp)
const SIZES = [...Array.from({ length: 29 }, (_, i) => 16 + 4 * i), 17, 33, 47, 81, 127];

for (const spec of Object.values(GRIDS)) for (const shape of spec.shapes) {
  test(`grids: ${spec.id}, ${shape}`, { skip }, () => {
    const check = frozen('grid'), base = spec.grid.cpu;
    for (const G of SIZES) {
      const all = [1, 0.83, 1.1].map((scale) => {
        const R = ((base.R * G) / base.G) * scale, what = `G ${G}, R ${R}`;
        return withGrid(spec, G, R, shape, (g) => {
          const grid = gridOf(g, G, R, spec.fields), { inside, ix, lo, hi, fields, tex } = grid;
          assert.ok(ix.length > 0, what);
          for (const k of ix) { const i = k % G, j = Math.floor(k / G); if (Math.min(i, j) < REACH || Math.max(i, j) >= G - REACH) assert.fail(`${what}: cell ${i}, ${j} is by the edge`); }
          assert.deepEqual(Array.from(ix), Array.from(inside.keys()).filter((k) => inside[k]), `${what}: the cells inside`);
          for (let j = 0; j < G; j++) {
            const row = inside.subarray(j * G, (j + 1) * G), first = row.indexOf(1);
            assert.deepEqual([lo[j], hi[j]], first < 0 ? [0, 0] : [first, row.lastIndexOf(1) + 1], `${what}: row ${j}`);
          }
          const far = (k, x, y) => ((k % G) + 0.5 - x) ** 2 + (Math.floor(k / G) + 0.5 - y) ** 2;
          for (const [x, y] of [[G / 2, G / 2], [3.2, G / 3], [G - 1.5, 0.5], [G * 0.7, G * 0.21]]) {
            const near = rt._rs_grid_nearest(g, x, y);
            assert.equal(far(near, x, y), ix.reduce((m, k) => Math.min(m, far(k, x, y)), Infinity), `${what}: nearest to ${x}, ${y}`);
            assert.equal(inside[near], 1);
          }
          return { ix, tex, fields };
        });
      });
      check(`${spec.id} ${shape} ${G}`, all);
    }
  });
}
