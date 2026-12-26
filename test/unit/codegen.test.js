import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { INSTRUMENTS } from '../../src/instruments/index.js';
import { buildGrid } from '../../src/engine/grid.js';
import { genWGSL } from '../../src/engine/wgsl.js';
import { splitWindow } from '../../src/engine/wgsl-template.js';
import { genCProgram } from '../../src/engine/c.js';
import { wasmClang } from '../../build/wasm.js';

test('WGSL is generated for every instrument at several sizes and thread counts', () => {
  for (const spec of Object.values(INSTRUMENTS)) for (const G of [24, 44, 64]) for (const WG of [256, 1024]) {
    const g = buildGrid(spec, G, (spec.grid.gpu.R * G) / spec.grid.gpu.G, { shape: 'round' });
    for (const subgroups of [false, true]) {
      const code = genWGSL(spec, g, WG, { subgroups });
      assert.doesNotMatch(code, /undefined|NaN/);
      const slots = Math.ceil(g.ix.length / WG);
      if (spec.contact) {
        // two plates (wgsl-split.js): a window round each, and a slot updates a pair of facing cells
        assert.match(code, new RegExp(`var<workgroup> A: array<f32, ${2 * splitWindow(G).NW}>`));
        assert.equal((code.match(/let F = contactF/g) || []).length, Math.ceil(g.ix.length / 2 / WG));
        assert.equal(code.includes('subgroupAdd'), subgroups);
      } else if (spec.coupling) {
        // one grid in workgroup memory (the previous step lives in registers); every slot updates, weighs and writes
        assert.match(code, new RegExp(`var<workgroup> A: array<f32, ${G * G}>`));
        const perCell = spec.coupling.kind === 'stretch' ? /let gx4 = /g : /let N = 2\.0/g;
        assert.equal((code.match(perCell) || []).length, slots);
        assert.equal((code.match(/A\[k\] = un;/g) || []).length, slots);
        assert.equal(code.includes('subgroupAdd'), subgroups);
      } else {
        assert.match(code, new RegExp(`var<workgroup> A: array<f32, ${2 * G * G}>`));
        assert.equal((code.match(/if \(k\d+ < NN && VAR != 2u\)/g) || []).length, slots);
      }
    }
  }
});

test('the generated C compiles warning-free for WebAssembly', () => {
  const dir = mkdtempSync(join(tmpdir(), 'kit-'));
  const cfg = Object.fromEntries(Object.values(INSTRUMENTS).map((s) => [s.id, { G: s.grid.cpu.G, GMAX: 96 }]));
  writeFileSync(join(dir, 'k.c'), genCProgram(INSTRUMENTS, cfg));
  execFileSync(wasmClang(), ['--target=wasm32', '-O2', '-msimd128', '-mbulk-memory', '-nostdlib', '-Wall', '-Werror',
    '-Wl,--no-entry', '-Wl,--export-dynamic', '-o', join(dir, 'k.wasm'), join(dir, 'k.c')]);
});
