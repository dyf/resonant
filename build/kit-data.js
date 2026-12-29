/**
 * The instruments as data, for the C++ runtime.
 *
 *   dist/kit.json          for any host
 *   dist/kit_specs.inc     the same, as C++ initialisers (the runtime compiles it in: no JSON parser at run time)
 *   dist/kit_geometry.inc  each instrument's outline and fields as C++ functions (src/lang/geometry.js)
 *   dist/kit_control.inc   each instrument's step count and parameters as C++ functions (src/lang/control.js)
 *   dist/kit_instruments.inc  every instrument's controls (the kick, toms and strings too) and the kit's pieces
 *
 * The parameters (runtime/src/params.cpp) read: id, params, ramps, finger (damp, push), output (pickup, gain).
 * The grids (grid.cpp) read: fields, the geometry (kit.json carries its source; the C++ gets it compiled), the grid
 * sizes.
 * The grid core (core.cpp) reads: carries, the coupling (none or stretch); the C++ gets each instrument's kernels
 * (dist/kit.c) as function pointers.
 * The session reads each instrument's controls as physics: the inputs and their defaults, the extra
 * outputs, and the functions, compiled (spec.control).
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../src/instruments/index.js';
import { compileGeometry, cppGeometry, cppName } from '../src/lang/geometry.js';
import { controlInputs, cppControl, cppControlName } from '../src/lang/control.js';
import { kick } from '../src/instruments/kick.js';
import { tom } from '../src/instruments/tom.js';
import { snare } from '../src/instruments/snare.js';
import { bass, guitar } from '../src/instruments/strings.js';
import { piano } from '../src/instruments/piano.js';
import { PIECES } from '../src/core/kit.js';
import { DRUM_GESTURES } from '../src/instruments/gestures.js';
import { kitTemplates } from '../src/engine/wgsl-kit.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const PICKUP = { displacement: 0, velocity: 1, acceleration: 2 };
const COUPLING = { none: 'CouplingKind::none', stretch: 'CouplingKind::stretch' };
const KERNELS = ['size', 'init', 'setG', 'gmax', 'addr', 'cur', 'reset', 'run', 'runPart'];

export function kitData() {
  return Object.values(INSTRUMENTS).map((s) => ({
    id: s.id, params: s.params, ramps: s.ramps ?? [], finger: { damp: s.finger.damp, push: s.finger.push ?? 1 },
    output: { pickup: PICKUP[s.output.pickup], gain: s.output.gain, near: s.output.near ?? 0 },
    fields: s.fields, masks: Object.keys(compileGeometry(s).masks), geometry: s.geometry,
    // min: the fewest cells across; fine: cells across on the CPU offline
    grid: { cpu: s.grid.cpu, gpu: s.grid.gpu, min: s.grid.min ?? 16, fine: s.grid.fine ?? Math.max(s.grid.cpu.G, s.grid.gpu.G) },
    carries: s.carries ?? [], coupling: s.coupling ? { kind: s.coupling.kind } : null,
    control: { inputs: controlInputs(s), extra: s.control.extra ?? [], steps: s.control.steps, params: s.control.params },
  }));
}

const str = (v) => JSON.stringify(v);
/** Text as a C++ string literal, UTF-8 bytes beyond ASCII as octal escapes (no compiler reads the source's charset wrong). */
const text = (v) => '"' + [...Buffer.from(v, 'utf8')].map((b) => (b >= 0x80 ? '\\' + b.toString(8).padStart(3, '0')
  : b === 0x22 || b === 0x5c ? '\\' + String.fromCharCode(b) : String.fromCharCode(b))).join('') + '"';
const num = (v) => (Number.isInteger(v) ? `${v}.0` : String(v));
const list = (xs) => `{${xs.map(str).join(', ')}}`;

/** C++ aggregate initialisers for resonant::Spec, one per instrument (runtime/include/resonant/spec.hpp). */
export function specsInc(data) {
  const grid = (g) => `{${g.G}, ${num(g.R)}}`;
  const one = (s) => {
    const spec = INSTRUMENTS[s.id];
    const own = compileGeometry(spec).fields, fieldsOf = (v) => s.fields.map((f) => cppName(spec, 'field', f, own[f][v] ? v : 'default')).join(', ');
    const masks = s.masks.map((v) => `{${str(v)}, ${cppName(spec, 'mask', v)}, {${fieldsOf(v)}}, ${spec.geometry.edge === 'free'}}`).join(', ');
    return `{${str(s.id)}, ${list(s.params)}, ${list(s.ramps)}, ${num(s.finger.damp)}, ${num(s.finger.push)}, ${s.output.pickup}, ${num(s.output.gain)}, ${num(s.output.near)},\n` +
      ` ${list(s.fields)}, {${masks}}, ${grid(s.grid.cpu)}, ${grid(s.grid.gpu)}, ${s.grid.min}, ${s.grid.fine},
` +
      ` ${list(s.carries)}, ${COUPLING[s.coupling?.kind ?? 'none']},
` +
      ` {${[...KERNELS.map((k) => `${s.id}_${k}`), s.coupling ? `${s.id}_vkInit` : 'nullptr'].join(', ')}},
` +
      ` {{${s.control.inputs.map(([n, d]) => `{${str(n)}, ${num(d)}}`).join(', ')}}, ${list(s.control.extra)}, ${cppControlName(spec, 'steps')}, ${cppControlName(spec, 'params')}}, ${!!spec.stick}, ${!!spec.shell}, ${num(spec.plate ?? 0)}, ${spec.fields.indexOf(spec.geometry.least)},
` +
      ` {${(spec.physics ?? []).map((p) => `{${str(p.id)}, ${str(p.unit)}, ${num(p.min)}, ${num(p.max)}, ${str(p.about)}, {${p.value.map(num).join(', ')}}}`).join(', ')}}},`;
  };
  return `/* generated by build/kit-data.js from src/instruments: do not edit */\n${data.map(one).join('\n')}\n`;
}

/** A setting's value as a C++ Value: a number or a word. */
function value(v) {
  if (typeof v === 'number') return `V(${num(v)})`;
  if (typeof v === 'string') return `V(std::string(${str(v)}))`;
  throw new Error(`a setting must be a number or a word, not ${JSON.stringify(v)}`);
}
const pair = (xy) => (xy ? `std::array<double, 2>{${xy.map(num).join(', ')}}` : 'std::nullopt');

/** Every instrument's controls (resonant::InstrumentDef) and the kit's pieces (resonant::Piece), for the session. */
export function instrumentsInc() {
  const all = [...Object.values(INSTRUMENTS), snare, kick, tom, bass, guitar, piano];
  const control = (c) => {
    if (!c.about) throw new Error(`control ${c.id}: no about (what it does: src/instruments/controls.js)`);
    return `{${str(c.kind)}, ${str(c.id)}, ${'def' in c ? value(c.def) : 'std::nullopt'}, ${str(c.on ?? '')}, ` +
      `${num(c.min ?? 0)}, ${num(c.max ?? 1)}, {${(c.options ?? []).map(([v]) => value(v)).join(', ')}}, ` +
      `${text(c.label)}, ${text(c.lo ?? '')}, ${text(c.hi ?? c.text ?? '')}, {${(c.options ?? []).map(([, l]) => text(l)).join(', ')}}, ${text(c.about)}}`;
  };
  const hit = (h) => (h ? `HitShape{${[...h.width, ...h.seconds, h.amp].map(num).join(', ')}}` : 'std::nullopt');
  const rod = (s) => (s.rodTarget ? `std::array<double, 2>{${num(s.OPEN)}, ${num(s.PRESS)}}` : 'std::nullopt');
  const inst = (s) => `  {${str(s.id)}, ${str(s.name)}, ${str(s.kind ?? 'grid')}, {
${(s.controls ?? []).map((c) => `    ${control(c)},`).join('\n')}
  },
   ${list(s.gestures ?? DRUM_GESTURES)}, ${hit(s.hit)}, {${s.grid?.cpu.G ?? 0}, ${num(s.grid?.cpu.R ?? 0)}}, ${rod(s)}, ${!!s.cpuOnly}, ${s.detail ? `KhzDetail{${s.detail.live}, ${s.detail.fine}, ${s.detail.min}, ${s.detail.max}}` : 'std::nullopt'}},`;
  const piece = ([id, p]) => {
    if (!all.some((s) => s.id === p.inst)) throw new Error(`piece ${id}: no instrument ${p.inst}`);
    const preset = Object.entries(p.preset ?? {}).map(([k, v]) => `{${str(k)}, ${value(v)}}`).join(', ');
    // MIDI (midiMap): its General MIDI notes, its controllers, the channel its notes come on (-1 none, -2 the rest)
    const gm = Object.entries(p.gm ?? {}).map(([n, [where, scale, gesture = 'strike']]) => `{${+n}, ${pair(where)}, ${num(scale)}, ${str(gesture)}}`).join(', ');
    const cc = Object.entries(p.cc ?? {}).map(([c, g]) => `{${+c}, ${str(g)}}`).join(', ');
    const mel = p.melodic == null ? -1 : p.melodic === 'rest' ? -2 : p.melodic;
    return `  {${str(id)}, ${str(p.inst)}, ${str(p.name)}, {${preset}}, ${pair(p.mic)}, ${pair(p.at)}, ${num(p.gain ?? 1)}, ${num(p.pan ?? 0)}, {${gm}}, {${cc}}, ${mel}, {${Object.entries(p.spots ?? {}).map(([n, at]) => `{${str(n)}, {${at.map(num).join(', ')}}}`).join(', ')}}},`;
  };
  return `/* generated by build/kit-data.js from src/instruments and src/core/kit.js: do not edit */
const std::vector<InstrumentDef> INSTRUMENT_DEFS = {
${all.map(inst).join('\n')}
};
const std::vector<Piece> PIECE_DEFS = {
${Object.entries(PIECES).map(piece).join('\n')}
};
`;
}

export function writeKitData(outDir = join(root, 'dist')) {
  mkdirSync(outDir, { recursive: true });
  const data = kitData();
  writeFileSync(join(outDir, 'kit.json'), JSON.stringify(data, null, 1));
  writeFileSync(join(outDir, 'kit_specs.inc'), specsInc(data));
  writeFileSync(join(outDir, 'kit_geometry.inc'),
    `/* generated by build/kit-data.js from src/instruments: do not edit */\n${cppGeometry(Object.values(INSTRUMENTS))}\n`);
  writeFileSync(join(outDir, 'kit_instruments.inc'), instrumentsInc());
  writeFileSync(join(outDir, 'kit_control.inc'),
    `/* generated by build/kit-data.js from src/instruments: do not edit */\n${cppControl(Object.values(INSTRUMENTS))}\n`);
  const wgsl = wgslTemplates();
  writeFileSync(join(outDir, 'kit_wgsl.json'), JSON.stringify(wgsl));
  writeFileSync(join(outDir, 'kit_wgsl.inc'), wgslInc(wgsl));
  return data;
}

/** A WGSL text as a C++ raw string literal. */
function raw(s) {
  if (s.includes(')WGSL"')) throw new Error('a kernel template holds the raw string\'s end');
  return `R"WGSL(${s})WGSL"`;
}
const part = (p) => `{${raw(p.code)},\n  ${raw(p.struct)},\n  ${list(p.params)}, {${p.wg.map(([n, s]) => `{${str(n)}, ${str(s)}}`).join(', ')}}}`;
/** The templates for the C++ host (runtime/src/wgsl.cpp): the maths, every grid instrument's. */
export function wgslInc(t) {
  return `/* generated by build/kit-data.js from src/engine (the kernels as templates: wgsl-template.js): do not edit */
const std::string_view KIT_MATH = ${raw(t.math)};
const std::string_view KIT_EAR = ${raw(t.ear)};
const std::vector<GridTemplate> KIT_GRID = {
${Object.entries(t.grid).map(([id, g]) => `{${str(id)}, ${str(g.name)}, ${str(g.kind)}, ${g.NA},
 {{${g.kernel.map(part).join(',\n ')}}},
 ${raw(g.retime)}}`).join(',\n')}
};
`;
}

/** The GPU kernels as templates (src/engine/wgsl-template.js): every grid instrument's. */
export const wgslTemplates = () => kitTemplates(Object.values(INSTRUMENTS));

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(`${writeKitData().length} instruments`);
