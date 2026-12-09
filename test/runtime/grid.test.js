/**
 * The C++ runtime's grids (runtime/src/grid.cpp, with the geometry compiled from the instrument language) against
 * src/engine/grid.js and the CPU core's row spans (docs/native.md, step 3, module 2). Needs npm run runtime.
 *
 * Every instrument and outline, every grid size from 16 to 128, at the instrument's own scale and at two others:
 * the cells inside, the mask texture and the row spans exactly; the fields to an f32 ulp (the C library's hypot,
 * pow and atan2 may differ from V8's in a double's last bit).
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid, nearestInside, rowSpans } from '../../src/engine/grid.js';
import { geometryOf } from '../../src/lang/geometry.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();
const specIndex = (id) => { for (let s = 0; s < rt._rs_spec_count(); s++) if (rt.UTF8ToString(rt._rs_spec_id(s)) === id) return s; return -1; };

function ulps(a, b) {
  if (a === b) return 0;
  const i = new Int32Array(new Float32Array([a, b]).buffer);
  return Math.abs(i[0] - i[1]);
}

for (const spec of Object.values(INSTRUMENTS)) {
  test(`grids match: ${spec.id}`, { skip }, () => {
    const s = specIndex(spec.id), base = spec.grid.cpu;
    let grids = 0, worst = 0;
    for (const shape of geometryOf(spec).variants) for (let G = 16; G <= 128; G++) for (const scale of [1, 0.83, 1.1]) {
      const R = ((base.R * G) / base.G) * scale, js = buildGrid(spec, G, R, { shape }), NN = G * G;
      const sh = rt.stringToNewUTF8(shape), g = rt._rs_grid_new(s, G, R, sh);
      rt._free(sh);
      const view = (T, what, n) => new T(rt.HEAPU8.buffer, rt._rs_grid_data(g, what), n);
      const what = `${shape}, G ${G}, R ${R}`;
      assert.equal(rt._rs_grid_nix(g), js.ix.length, `${what}: cells inside`);
      assert.deepEqual(view(Uint8Array, 0, NN), js.inside, `${what}: inside`);
      assert.deepEqual(view(Uint32Array, 1, js.ix.length), js.ix, `${what}: ix`);
      assert.deepEqual(view(Uint8Array, 2, 4 * NN), js.tex, `${what}: mask texture`);
      const { lo, hi } = rowSpans(js);
      assert.deepEqual(view(Uint32Array, 3, G), lo, `${what}: row starts`);
      assert.deepEqual(view(Uint32Array, 4, G), hi, `${what}: row ends`);
      spec.fields.forEach((f, i) => {
        const c = view(Float32Array, 10 + i, NN), j = js.fields[f];
        for (let k = 0; k < NN; k++) { const d = ulps(c[k], j[k]); worst = Math.max(worst, d); if (d > 1) assert.fail(`${what}: field ${f}[${k}] ${c[k]} vs ${j[k]}`); }
      });
      for (const [x, y] of [[G / 2, G / 2], [3.2, G / 3], [G - 1.5, 0.5], [G * 0.7, G * 0.21]])
        assert.equal(rt._rs_grid_nearest(g, x, y), nearestInside(js, x, y), `${what}: nearest to ${x}, ${y}`);
      rt._rs_grid_free(g);
      grids++;
    }
    assert.ok(grids >= 339, grids);
  });
}
