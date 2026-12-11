/**
 * The C++ runtime's GPU kernels (runtime/src/wgsl.cpp: the compiler's templates, dist/kit_wgsl.inc, expanded and
 * assembled into the kit) against src/engine/wgsl-kit.js (docs/native.md, module 10): the very same WGSL, character
 * for character, for every instrument, outline and grid size, at the kit's workgroup sizes, with and without
 * subgroups, alone and mixed with the modal kinds; and every step-change pass. Needs npm run runtime.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { geometryOf } from '../../src/lang/geometry.js';
import { genWGSLKit, genRetimeWGSLKit, KIT_WG } from '../../src/engine/wgsl-kit.js';
import { DRUM2_KIND } from '../../src/kick/wgsl.js';
import { BASS_KIND, GUITAR_KIND } from '../../src/strings/wgsl.js';

const MOD = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'dist', 'runtime', 'runtime_test.mjs');
const skip = existsSync(MOD) ? false : 'needs the runtime built by Emscripten: npm run runtime';
const rt = skip ? null : await (await import('file://' + MOD.replace(/\\/g, '/'))).default();

const SPECS = Object.values(INSTRUMENTS), KINDS = { drum2: DRUM2_KIND, bass: BASS_KIND, guitar: GUITAR_KIND };
const B = (i) => ({ st: 1000 * i + 8, tape: 1000 * i + 400, cr: 1000 * i + 600, cp: 1000 * i + 700, fld: 1000 * i + 16, psi: 1000 * i + 300, md: 1000 * i + 50, ix: 1000 * i + 20, xb: 1000 * i + 4 });
const gridOf = (spec, G, shape) => buildGrid(spec, G, (spec.grid.gpu.R * G) / spec.grid.gpu.G, { shape });

/** The C++ kit for voices given as { spec, G, shape } or { modal, name }, and the JavaScript's for the same. */
function both(voices, WG, subgroups) {
  const desc = voices.map((v, i) => (v.modal ? { modal: v.modal, name: v.name, bases: B(i + 1) } : { spec: v.spec.id, G: v.G, shape: v.shape ?? '', bases: B(i + 1) }));
  const js = genWGSLKit(voices.map((v, i) => (v.modal ? { modal: true, kind: KINDS[v.modal], name: v.name, bases: B(i + 1), groups: 1 }
    : { spec: v.spec, grid: gridOf(v.spec, v.G, v.shape || undefined), bases: B(i + 1), groups: v.spec.contact ? 2 : 1 })), WG, { subgroups }).code;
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

test('mixed kits match: grid instruments and modal voices, in several orders', { skip }, () => {
  const all = SPECS.map((spec) => ({ spec, G: spec.grid.gpu.G }));
  const modal = [{ modal: 'drum2', name: 'kick' }, { modal: 'bass', name: 'bass' }, { modal: 'guitar', name: 'guitar' }, { modal: 'drum2', name: 'tom1' }];
  for (const vs of [[...all, ...modal], [...modal, ...all], [all[0], modal[0], all.at(-1), modal[2], all[1], modal[3]], [modal[1]]]) {
    for (const WG of KIT_WG) for (const subgroups of [false, true]) {
      const { cpp, js } = both(vs, WG, subgroups);
      assert.equal(cpp, js, `${vs.map((v) => v.name ?? v.spec.id)} WG ${WG}`);
    }
  }
});

// what the build tells the GPU host of each modal kind (dist/kit_wgsl.inc, from these kinds) is what the C++ lays
// out: the parameter block's size and where a batch's sample count sits (an idle voice's is zeroed there), the
// regions' capacity, the state read back, a tape per output
test('the modal kinds the GPU host is told of match the C++ layouts', { skip }, () => {
  const FIELDS = ['tapes', 'words', 'nWord', 'st', 'md', 'ix', 'read'];
  for (const [id, kind] of Object.entries(KINDS)) {
    const s = rt.stringToNewUTF8(id);
    try {
      FIELDS.forEach((f, i) => {
        const table = rt._rs_modal_kind(s, 1, i), cpp = rt._rs_modal_kind(s, 0, i);
        assert.equal(table, f in kind ? kind[f] : kind.capacity[f], `${id}.${f}: the table`);
        assert.equal(table, cpp, `${id}.${f}: the table against the C++ layout`);
      });
    } finally { rt._free(s); }
  }
});
