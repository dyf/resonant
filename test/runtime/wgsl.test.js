/**
 * The C++ runtime's GPU kernels (runtime/src/wgsl.cpp: the compiler's templates, dist/kit_wgsl.inc, expanded and
 * assembled into the kit) against src/engine/wgsl-kit.js (docs/native.md, module 10): the very same WGSL, character
 * for character, for every instrument, outline and grid size, at the kit's workgroup sizes, with and without
 * subgroups, alone and together; and every step-change pass. Needs npm run runtime.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { geometryOf } from '../../src/lang/geometry.js';
import { genWGSLKit, genRetimeWGSLKit } from '../../src/engine/wgsl-kit.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

const SPECS = Object.values(INSTRUMENTS), KIT_WG = [256, 512];
const B = (i) => ({ st: 1000 * i + 8, tape: 1000 * i + 400, cr: 1000 * i + 600, cp: 1000 * i + 700, fld: 1000 * i + 16, psi: 1000 * i + 300, ix: 1000 * i + 20 });
const gridOf = (spec, G, shape) => buildGrid(spec, G, (spec.grid.gpu.R * G) / spec.grid.gpu.G, { shape });

/** The C++ kit for voices given as { spec, G, shape }, and the JavaScript's for the same. */
function both(voices, WG, subgroups) {
  const desc = voices.map((v, i) => ({ spec: v.spec.id, G: v.G, shape: v.shape ?? '', bases: B(i + 1) }));
  const js = genWGSLKit(voices.map((v, i) => ({ spec: v.spec, grid: gridOf(v.spec, v.G, v.shape || undefined), bases: B(i + 1) })), WG, { subgroups }).code;
  const s = rt.stringToNewUTF8(JSON.stringify({ WG, subgroups, voices: desc }));
  try { return { cpp: rt.UTF8ToString(rt._rs_kit_wgsl(s)), js, desc }; } finally { rt._free(s); }
}

for (const spec of SPECS) {
  test(`kit kernels match: ${spec.id}`, { skip }, () => {
    let n = 0;
    for (const shape of geometryOf(spec).variants) for (let G = 16; G <= 64; G += 4) {
      if (!gridOf(spec, G, shape).ix.length) continue;
      for (const WG of KIT_WG) for (const subgroups of [false, true]) {
        const { cpp, js, desc } = both([{ spec, G, shape }], WG, subgroups);
        assert.equal(cpp, js, `${spec.id} ${shape} G ${G} WG ${WG}${subgroups ? ' subgroups' : ''}`);
        n++;
        if (WG === KIT_WG[0] && !subgroups) {   // the step-change pass
          const s = rt.stringToNewUTF8(JSON.stringify({ voices: desc }));
          try { assert.equal(rt.UTF8ToString(rt._rs_retime_wgsl(s, 0)), genRetimeWGSLKit(spec, gridOf(spec, G, shape), B(1)), `${spec.id} ${shape} G ${G}: retime`); } finally { rt._free(s); }
        }
      }
    }
    assert.ok(n > 20, `${n} kits`);
  });
}

test('mixed kits match, in several orders', { skip }, () => {
  const all = SPECS.map((spec) => ({ spec, G: spec.grid.gpu.G }));
  for (const vs of [all, [...all].reverse(), [all[0], all.at(-1), all[0], all[1]]]) {
    for (const WG of KIT_WG) for (const subgroups of [false, true]) {
      const { cpp, js } = both(vs, WG, subgroups);
      assert.equal(cpp, js, `${vs.map((v) => v.spec.id)} WG ${WG}`);
    }
  }
});
