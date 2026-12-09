/**
 * The instruments as data, for the C++ runtime (docs/native.md: kit.json). The runtime reads what today comes
 * from importing src/instruments: this grows a module at a time as the port goes (step 3).
 *
 *   dist/kit.json          for any host
 *   dist/kit_specs.inc     the same, as C++ initialisers (the runtime compiles it in: no JSON parser at run time)
 *   dist/kit_geometry.inc  each instrument's outline and fields as C++ functions (src/lang/geometry.js)
 *
 * Module 1 (parameters) reads: id, params, ramps, finger.damp, output (pickup, gain).
 * Module 2 (grids) reads: fields, the geometry (kit.json carries its source; the C++ gets it compiled), the grid
 * sizes.
 * Module 4 (the grid core) reads: carries, the coupling (none, stretch, or von Karman with its number of stress
 * modes); the C++ gets each instrument's kernels (dist/kit.c) as function pointers.
 * Module 5 (mode shapes) reads: spec.modal, as data. Its functions of the parameters (coef, nonlinear) must each be
 * one parameter, which this checks and names by index; the bound on audible eigenvalues (kMin, through lambdaBound)
 * is a number per instrument, computed here.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../src/instruments/index.js';
import { compileGeometry, cppGeometry, cppName } from '../src/lang/geometry.js';
import { lambdaBound } from '../src/modal/bank.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const PICKUP = { displacement: 0, velocity: 1, acceleration: 2 };
const COUPLING = { none: 'CouplingKind::none', stretch: 'CouplingKind::stretch', vk: 'CouplingKind::vk' };
const KERNELS = ['size', 'init', 'setG', 'gmax', 'addr', 'cur', 'reset', 'run'];

/** The parameter (by index) that fn of the parameters returns, checked on two assignments; -1 without fn. */
function paramOf(spec, fn, what) {
  if (!fn) return -1;
  const at = (f) => Object.fromEntries(spec.params.map((p, i) => [p, f(i)]));
  const a = fn(at((i) => 1 + i / 64)), b = fn(at((i) => 7 + 3 * i));
  const i = spec.params.findIndex((p, n) => a === 1 + n / 64 && b === 7 + 3 * n);
  if (i < 0) throw new Error(`${spec.id}: modal.${what} must be one parameter, for the C++ runtime`);
  return i;
}

/** spec.modal as data (null without one). */
function modalData(spec) {
  const m = spec.modal;
  if (!m) return null;
  const idx = (p) => { const i = spec.params.indexOf(p); if (i < 0) throw new Error(`${spec.id}: no parameter ${p}`); return i; };
  const coef = (w) => paramOf(spec, (P) => m.coef(P)[w], `coef().${w}`);
  return {
    operators: Object.entries(m.operators).map(([name, op]) => ({ name, params: Object.entries(op.params).map(([p, v]) => [idx(p), v]), sign: op.sign })),
    k: coef('k'), s0: coef('s0'), s1: coef('s1'), nonlinear: paramOf(spec, m.nonlinear, 'nonlinear'),
    lambdaMax: lambdaBound(spec),
    carries: Object.entries(m.carries ?? {}).map(([name, c]) => ({ name, op: c.op, of: c.of })),
  };
}

export function kitData() {
  return Object.values(INSTRUMENTS).map((s) => ({
    id: s.id, params: s.params, ramps: s.ramps ?? [], finger: { damp: s.finger.damp },
    output: { pickup: PICKUP[s.output.pickup], gain: s.output.gain },
    fields: s.fields, masks: Object.keys(compileGeometry(s).masks), geometry: s.geometry,
    grid: { cpu: s.grid.cpu, gpu: s.grid.gpu },
    carries: s.carries ?? [], coupling: s.coupling ? { kind: s.coupling.kind, airyModes: s.coupling.airyModes } : null,
    modal: modalData(s),
  }));
}

const str = (v) => JSON.stringify(v);
const num = (v) => (Number.isInteger(v) ? `${v}.0` : String(v));
const list = (xs) => `{${xs.map(str).join(', ')}}`;

/** resonant::Modal's initialiser. */
function modalInc(m) {
  if (!m) return '{}';
  const ops = m.operators.map((o) => `{${str(o.name)}, {${o.params.map(([i, v]) => `{${i}, ${num(v)}}`).join(', ')}}, ${num(o.sign)}}`).join(', ');
  const carries = m.carries.map((c) => `{${str(c.name)}, ${str(c.op)}, ${c.of === 'prev'}}`).join(', ');
  return `{true, {${ops}}, ${m.k}, ${m.s0}, ${m.s1}, ${m.nonlinear}, ${num(m.lambdaMax)}, {${carries}}}`;
}

/** C++ aggregate initialisers for resonant::Spec, one per instrument (runtime/include/resonant/spec.hpp). */
export function specsInc(data) {
  const grid = (g) => `{${g.G}, ${num(g.R)}}`;
  const one = (s) => {
    const spec = INSTRUMENTS[s.id];
    const masks = s.masks.map((v) => `{${str(v)}, ${cppName(spec, 'mask', v)}}`).join(', ');
    const fields = s.fields.map((f) => cppName(spec, 'field', f)).join(', ');
    return `{${str(s.id)}, ${list(s.params)}, ${list(s.ramps)}, ${num(s.finger.damp)}, ${s.output.pickup}, ${num(s.output.gain)},\n` +
      ` ${list(s.fields)}, {${masks}}, {${fields}}, ${grid(s.grid.cpu)}, ${grid(s.grid.gpu)},
` +
      ` ${list(s.carries)}, ${COUPLING[s.coupling?.kind ?? 'none']}, ${s.coupling?.airyModes ?? 0},
` +
      ` ${modalInc(s.modal)},
` +
      ` {${[...KERNELS.map((k) => `${s.id}_${k}`), s.coupling ? `${s.id}_vkInit` : 'nullptr'].join(', ')}}},`;
  };
  return `/* generated by build/kit-data.js from src/instruments: do not edit */\n${data.map(one).join('\n')}\n`;
}

export function writeKitData(outDir = join(root, 'dist')) {
  mkdirSync(outDir, { recursive: true });
  const data = kitData();
  writeFileSync(join(outDir, 'kit.json'), JSON.stringify(data, null, 1));
  writeFileSync(join(outDir, 'kit_specs.inc'), specsInc(data));
  writeFileSync(join(outDir, 'kit_geometry.inc'),
    `/* generated by build/kit-data.js from src/instruments: do not edit */\n${cppGeometry(Object.values(INSTRUMENTS))}\n`);
  return data;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(`${writeKitData().length} instruments`);
