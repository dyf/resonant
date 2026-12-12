/**
 * The GPU kernels as templates (src/engine/wgsl-template.js, docs/native.md module 10): a kit made from the
 * templates the build writes must be the very text the generators write, for every instrument, outline, grid size,
 * workgroup size and subgroup choice, alone and together with the modal kinds, and so must each step-change pass.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { SHAPE_NAMES } from '../../src/instruments/shapes.js';
import { buildGrid } from '../../src/engine/grid.js';
import { genWGSLKit, genRetimeWGSLKit, kitFromTemplates, retimeFromTemplate, kitTemplates, KIT_WG } from '../../src/engine/wgsl-kit.js';
import { expand, kernelNumbers } from '../../src/engine/wgsl-template.js';
import { DRUM2_KIND } from '../../src/kick/wgsl.js';
import { BASS_KIND, GUITAR_KIND } from '../../src/strings/wgsl.js';

const SPECS = Object.values(INSTRUMENTS), KINDS = [DRUM2_KIND, BASS_KIND, GUITAR_KIND];
const B = (i) => ({ st: 1000 * i + 8, tape: 1000 * i + 400, cr: 1000 * i + 600, cp: 1000 * i + 700, fld: 1000 * i + 16, psi: 1000 * i + 300, md: 1000 * i + 50, ix: 1000 * i + 20, xb: 1000 * i + 4 });
const gridOf = (spec, G, shape = 'round') => buildGrid(spec, G, (spec.grid.gpu.R * G) / spec.grid.gpu.G, { shape });

test('a kit of one instrument from its template is the generated kit, at every size, outline and workgroup size', () => {
  let n = 0;
  for (const spec of SPECS) for (let G = 16; G <= 64; G += 4) for (const shape of spec.id === 'drum' ? SHAPE_NAMES : ['round']) {
    const grid = gridOf(spec, G, shape);
    if (!grid.ix.length) continue;
    assert.equal(retimeFromTemplate(spec, grid, B(2)), genRetimeWGSLKit(spec, grid, B(2)), `${spec.id} ${G} ${shape}: retime`);
    for (const WG of KIT_WG) for (const subgroups of [false, true]) {
      const v = [{ spec, grid, bases: B(1), groups: spec.contact ? 2 : 1 }];
      const want = genWGSLKit(v, WG, { subgroups }), got = kitFromTemplates(v, WG, { subgroups });
      assert.equal(got.code, want.code, `${spec.id} ${G} ${shape} WG ${WG}${subgroups ? ' subgroups' : ''}`);
      assert.equal(got.groups, want.groups);
      n++;
    }
  }
  assert.ok(n > 200, `${n} kits`);
});

test('mixed kits (grid instruments and modal kinds, in several orders) from the templates are the generated kits', () => {
  const all = SPECS.map((spec) => ({ spec, grid: gridOf(spec, spec.grid.gpu.G), groups: spec.contact ? 2 : 1 }));
  const modal = KINDS.map((kind) => ({ modal: true, kind, name: kind.name, groups: 1 }));
  const small = SPECS.map((spec) => ({ spec, grid: gridOf(spec, 20), groups: spec.contact ? 2 : 1 }));
  for (const vs of [[...all, ...modal], [...modal, ...all], [all[0], modal[0], all.at(-1), modal[2], all[1]], [...small, modal[1], ...all], [modal[0], modal[0], modal[1]]]) {
    const voices = vs.map((v, i) => ({ ...v, bases: B(i + 1) }));
    for (const WG of KIT_WG) for (const subgroups of [false, true]) {
      assert.equal(kitFromTemplates(voices, WG, { subgroups }).code, genWGSLKit(voices, WG, { subgroups }).code, `${voices.map((v) => v.name ?? v.spec.id)} WG ${WG}`);
    }
  }
});

test('the build\'s templates are the ones made on demand, and carry nothing but placeholders for what varies', () => {
  const T = kitTemplates(SPECS, KINDS);
  for (const spec of SPECS) {
    const t = T.grid[spec.id];
    for (const k of t.kernel) {
      assert.doesNotMatch(k.code, /undefined|NaN/);
      assert.match(k.code, /\/\*@S\*\//, `${spec.id}: slot blocks`);
      // no grid number written in: every one is a placeholder
      assert.doesNotMatch(k.code, new RegExp(`\\b${spec.grid.gpu.G}x${spec.grid.gpu.G}\\b`));
    }
    assert.match(t.retime, /__R_NN__/);
  }
  for (const kind of KINDS) for (const WG of KIT_WG) assert.equal(T.modal[kind.name][WG].length, 2);
  // JSON round trip: what the page's bundle carries works the same
  const J = JSON.parse(JSON.stringify(T));
  const spec = INSTRUMENTS.snare, grid = gridOf(spec, 40), voices = [{ spec, grid, bases: B(1), groups: 1 }];
  globalThis.__RESONANT_WGSL_BUILT__ = true; globalThis.__RESONANT_WGSL__ = J;
  try { assert.equal(kitFromTemplates(voices, 256).code, genWGSLKit(voices, 256).code); } finally { delete globalThis.__RESONANT_WGSL_BUILT__; delete globalThis.__RESONANT_WGSL__; }
});

test('expanding: slot blocks repeat with their separator, placeholders fill in, a missing one is an error', () => {
  const t = 'a __R_X__;/*@S*/k__R_M__ = __R_M__u;/*@E:"\\n"*/ q___R_I__';
  assert.equal(expand(t, { X: 7, CPT: 3, I: 2 }), 'a 7;k0 = 0u;\nk1 = 1u;\nk2 = 2u; q_2');
  assert.equal(expand(t, { X: 7, CPT: 0, I: 2 }), 'a 7; q_2');
  assert.throws(() => expand(t, { CPT: 1, I: 0 }), /__R_X__/);
  // the numbers: a 40-cell-wide crash at 256 threads, the hi-hat's split
  assert.deepEqual(kernelNumbers('coupled', { G: 40, NI: 1000, WG: 256, NA: 3 }), { G: 40, NN: 1600, NI: 1000, WG: 256, CPN: 7, CPT: 4, RED: 256, NSG: 64, MBN: 50 });
  assert.equal(kernelNumbers('split', { G: 64, NI: 900, NI0: 500, NI1: 400, WG: 256 }).CPT, 2);
});
