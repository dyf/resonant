/**
 * The instruments as data, for the C++ runtime (docs/native.md: kit.json). The runtime reads what today comes
 * from importing src/instruments: this grows a module at a time as the port goes (step 3).
 *
 *   dist/kit.json          for any host
 *   dist/kit_specs.inc     the same, as C++ initialisers (the runtime compiles it in: no JSON parser at run time)
 *   dist/kit_geometry.inc  each instrument's outline and fields as C++ functions (src/lang/geometry.js)
 *   dist/kit_control.inc   each instrument's step count and parameters as C++ functions (src/lang/control.js)
 *   dist/kit_instruments.inc  every instrument's controls (the kick, toms and strings too) and the kit's pieces
 *
 * Module 1 (parameters) reads: id, params, ramps, finger (damp, push), output (pickup, gain).
 * Module 2 (grids) reads: fields, the geometry (kit.json carries its source; the C++ gets it compiled), the grid
 * sizes.
 * Module 4 (the grid core) reads: carries, the coupling (none, stretch, or von Karman with its number of stress
 * modes); the C++ gets each instrument's kernels (dist/kit.c) as function pointers.
 * Module 5 (mode shapes) reads: spec.modal, as data. Its functions of the parameters (coef, nonlinear) must each be
 * one parameter, which this checks and names by index; the bound on audible eigenvalues (kMin, through lambdaBound)
 * is a number per instrument, computed here.
 * Modules 6 and 7 (the kick, the strings) read the assemblies (src/parts), in dist/kit_assemblies.inc: each one's counts, parameters,
 * states, per-mode arrays, other arrays (each one's size a count plus a constant, which this checks), outputs and
 * events, and its run function in dist/kit.c.
 * Module 9 (the session) reads each instrument's controls as physics: the inputs and their defaults, the extra
 * outputs, and the functions, compiled (spec.control).
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../src/instruments/index.js';
import { compileGeometry, cppGeometry, cppName } from '../src/lang/geometry.js';
import { controlInputs, cppControl, cppControlName } from '../src/lang/control.js';
import { lambdaBound } from '../src/modal/bank.js';
import { DRUM2, SNARE2, DRUM2_CAP, DRUM2_CARRY } from '../src/parts/drum2.js';
import { BASS, GUITAR } from '../src/parts/strings.js';
import { kick } from '../src/instruments/kick.js';
import { tom } from '../src/instruments/tom.js';
import { snare } from '../src/instruments/snare.js';
import { bass, guitar } from '../src/instruments/strings.js';
import { PIECES } from '../src/core/kit.js';
import { DRUM_GESTURES } from '../src/instruments/gestures.js';
import { kitTemplates } from '../src/engine/wgsl-kit.js';
import { DRUM2_KIND } from '../src/kick/wgsl.js';
import { BASS_KIND, GUITAR_KIND, stringCap } from '../src/strings/wgsl.js';
import { BASS_DEFAULTS, GUITAR_DEFAULTS } from '../src/strings/model.js';

/** The assemblies the kernels are compiled with (src/engine/c.js emitC). */
export const ASSEMBLIES = [DRUM2, SNARE2, BASS, GUITAR];
const ARRAY_KIND = { coef: 'ArrayKind::coef', state: 'ArrayKind::state', index: 'ArrayKind::index' };
/** The most each assembly's GPU kernel holds (its kit slot's regions are sized for it), and what a retuning carries. */
const GPU_CAP = { drum2: [DRUM2_CAP, DRUM2_CARRY], bass: [stringCap(BASS, BASS_DEFAULTS.reach), []], guitar: [stringCap(GUITAR, GUITAR_DEFAULTS.reach), []] };
const capOf = (a) => GPU_CAP[a.id] ?? [{ M: a.maxModes, ...Object.fromEntries(a.parts.map((_, i) => [`e${i}`, 0])) }, []];

/** An array's size as [count index, constant]: size(c) = c[count] + constant, checked on two assignments. */
function sizeOf(a, x) {
  const at = (f) => Object.fromEntries(a.counts.map((n, i) => [n, f(i)]));
  const c1 = at((i) => 1000 * (i + 1)), c2 = at((i) => 7919 * (i + 3));
  for (const [i, n] of a.counts.entries()) {
    const k = x.size(c1) - c1[n];
    if (Math.abs(k) < 100 && x.size(c2) - c2[n] === k) return [i, k];
  }
  throw new Error(`${a.id}: the size of ${x.name} must be a count plus a constant, for the C++ runtime`);
}

/** C++ aggregate initialisers for resonant::AssemblyDef (runtime/include/resonant/assembly.hpp), one per assembly. */
export function assembliesInc(list = ASSEMBLIES) {
  const names = (xs) => `{${xs.map((x) => JSON.stringify(x)).join(', ')}}`;
  const one = (a) => {
    const [cap, carry] = capOf(a);
    const arrays = a.arrays.map((x) => { const [c, k] = sizeOf(a, x); return `{${JSON.stringify(x.name)}, ${ARRAY_KIND[x.kind]}, ${c}, ${k}, ${x.next ? 'true' : 'false'}}`; });
    const events = a.events.map((e) => `{${JSON.stringify(e.name)}, ${names(e.args)}}`);
    return `{${JSON.stringify(a.id)}, ${names(a.parts ?? [])}, ${names(a.counts)}, ${names(a.params)}, ${names(a.states)}, ${names(Object.keys(a.perMode))},\n` +
      ` {${arrays.join(', ')}},\n ${names(a.outputs)}, {${events.join(', ')}}, ${a.id}_run,\n ${names(Object.keys(a.perMode).filter((n) => a.perMode[n] === 'state'))}, {${Object.entries(cap).map(([n, v]) => `{${JSON.stringify(n)}, ${v}}`).join(', ')}}, ${a.maxModes}, ${names(carry)}},`;
  };
  return `/* generated by build/kit-data.js from src/parts: do not edit */\n${list.map(one).join('\n')}\n`;
}

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const PICKUP = { displacement: 0, velocity: 1, acceleration: 2 };
const COUPLING = { none: 'CouplingKind::none', stretch: 'CouplingKind::stretch', vk: 'CouplingKind::vk' };
const KERNELS = ['size', 'init', 'setG', 'gmax', 'addr', 'cur', 'reset', 'run', 'runPart'];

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
  const has = (w) => m.coef(Object.fromEntries(spec.params.map((p) => [p, 1])))[w] !== undefined;
  return {
    operators: Object.entries(m.operators).map(([name, op]) => ({ name, params: Object.entries(op.params).map(([p, v]) => [idx(p), v]), sign: op.sign })),
    k: coef('k'), s0: coef('s0'), s1: coef('s1'), s2: has('s2') ? coef('s2') : -1, nonlinear: paramOf(spec, m.nonlinear, 'nonlinear'),
    lambdaMax: lambdaBound(spec),
    carries: Object.entries(m.carries ?? {}).map(([name, c]) => ({ name, op: c.op, of: c.of })),
  };
}

export function kitData() {
  return Object.values(INSTRUMENTS).map((s) => ({
    id: s.id, params: s.params, ramps: s.ramps ?? [], finger: { damp: s.finger.damp, push: s.finger.push ?? 1 },
    output: { pickup: PICKUP[s.output.pickup], gain: s.output.gain, near: s.output.near ?? 0, cancel: s.output.cancel ?? 0 },
    fields: s.fields, masks: Object.keys(compileGeometry(s).masks), geometry: s.geometry,
    // min: the fewest cells across; fine: cells across on the CPU offline; tunedR: the R of the grid it was tuned on
    grid: { cpu: s.grid.cpu, gpu: s.grid.gpu, min: s.grid.min ?? 16, fine: s.grid.fine ?? Math.max(s.grid.cpu.G, s.grid.gpu.G),
      tunedR: ((s.grid.tuned ?? s.grid.gpu.G) * s.grid.gpu.R) / s.grid.gpu.G },
    carries: s.carries ?? [], coupling: s.coupling ? { kind: s.coupling.kind, airyModes: s.coupling.airyModes } : null,
    modal: modalData(s),
    control: { inputs: controlInputs(s), extra: s.control.extra ?? [], steps: s.control.steps, params: s.control.params },
  }));
}

const str = (v) => JSON.stringify(v);
/** Text as a C++ string literal, UTF-8 bytes beyond ASCII as octal escapes (no compiler reads the source's charset wrong). */
const text = (v) => '"' + [...Buffer.from(v, 'utf8')].map((b) => (b >= 0x80 ? '\\' + b.toString(8).padStart(3, '0')
  : b === 0x22 || b === 0x5c ? '\\' + String.fromCharCode(b) : String.fromCharCode(b))).join('') + '"';
const num = (v) => (Number.isInteger(v) ? `${v}.0` : String(v));
const list = (xs) => `{${xs.map(str).join(', ')}}`;

/** resonant::Modal's initialiser. */
function modalInc(m) {
  if (!m) return '{}';
  const ops = m.operators.map((o) => `{${str(o.name)}, {${o.params.map(([i, v]) => `{${i}, ${num(v)}}`).join(', ')}}, ${num(o.sign)}}`).join(', ');
  const carries = m.carries.map((c) => `{${str(c.name)}, ${str(c.op)}, ${c.of === 'prev'}}`).join(', ');
  return `{true, {${ops}}, ${m.k}, ${m.s0}, ${m.s1}, ${m.s2}, ${m.nonlinear}, ${num(m.lambdaMax)}, {${carries}}}`;
}

/** C++ aggregate initialisers for resonant::Spec, one per instrument (runtime/include/resonant/spec.hpp). */
export function specsInc(data) {
  const grid = (g) => `{${g.G}, ${num(g.R)}}`;
  const one = (s) => {
    const spec = INSTRUMENTS[s.id];
    const own = compileGeometry(spec).fields, fieldsOf = (v) => s.fields.map((f) => cppName(spec, 'field', f, own[f][v] ? v : 'default')).join(', ');
    const masks = s.masks.map((v) => `{${str(v)}, ${cppName(spec, 'mask', v)}, {${fieldsOf(v)}}, ${spec.geometry.edge === 'free'}}`).join(', ');
    return `{${str(s.id)}, ${list(s.params)}, ${list(s.ramps)}, ${num(s.finger.damp)}, ${num(s.finger.push)}, ${s.output.pickup}, ${num(s.output.gain)}, ${num(s.output.near)}, ${num(s.output.cancel)},\n` +
      ` ${list(s.fields)}, {${masks}}, ${grid(s.grid.cpu)}, ${grid(s.grid.gpu)}, ${s.grid.min}, ${s.grid.fine}, ${num(s.grid.tunedR)},
` +
      ` ${list(s.carries)}, ${COUPLING[s.coupling?.kind ?? 'none']}, ${s.coupling?.airyModes ?? 0},
` +
      ` ${modalInc(s.modal)},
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
  const all = [...Object.values(INSTRUMENTS), snare, kick, tom, bass, guitar];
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
    return `  {${str(id)}, ${str(p.inst)}, ${str(p.name)}, {${preset}}, ${pair(p.mic)}, ${pair(p.at)}, ${num(p.gain ?? 1)}, ${num(p.pan ?? 0)}, {${gm}}, {${cc}}, ${mel}},`;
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
  writeFileSync(join(outDir, 'kit_assemblies.inc'), assembliesInc());
  writeFileSync(join(outDir, 'kit_geometry.inc'),
    `/* generated by build/kit-data.js from src/instruments: do not edit */\n${cppGeometry(Object.values(INSTRUMENTS))}\n`);
  writeFileSync(join(outDir, 'kit_instruments.inc'), instrumentsInc());
  writeFileSync(join(outDir, 'kit_control.inc'),
    `/* generated by build/kit-data.js from src/instruments: do not edit */\n${cppControl(Object.values(INSTRUMENTS))}\n`);
  const wgsl = wgslTemplates();
  writeFileSync(join(outDir, 'kit_wgsl.json'), JSON.stringify(wgsl));
  writeFileSync(join(outDir, 'kit_wgsl.inc'), wgslInc(wgsl) + modalKindsInc([DRUM2_KIND, BASS_KIND, GUITAR_KIND]));
  return data;
}

/** What the GPU host needs of each modal kind (src/kick/wgsl.js, src/strings/wgsl.js): its tapes, its parameter
 * block's words and where the sample count sits, its regions' sizes in the kit, the state words a batch reads back. */
export const modalKindsInc = (kinds) => `const std::vector<ModalKindInfo> KIT_MODAL_KINDS = {
${kinds.map((k) => `{${str(k.name)}, ${k.tapes}, ${k.words}, ${k.nWord}, ${k.capacity.st}, ${k.capacity.md}, ${k.capacity.ix}, ${k.capacity.read}}`).join(',\n')}
};
`;

/** A WGSL text as a C++ raw string literal. */
function raw(s) {
  if (s.includes(')WGSL"')) throw new Error('a kernel template holds the raw string\'s end');
  return `R"WGSL(${s})WGSL"`;
}
const part = (p) => `{${raw(p.code)},\n  ${raw(p.struct)},\n  ${list(p.params)}, {${p.wg.map(([n, s]) => `{${str(n)}, ${str(s)}}`).join(', ')}}}`;
/** The templates for the C++ host (runtime/src/wgsl.cpp): the maths, every grid instrument's, every modal kind's. */
export function wgslInc(t) {
  return `/* generated by build/kit-data.js from src/engine (the kernels as templates: wgsl-template.js): do not edit */
const std::string_view KIT_MATH = ${raw(t.math)};
const std::string_view KIT_EAR = ${raw(t.ear)};
const std::vector<GridTemplate> KIT_GRID = {
${Object.entries(t.grid).map(([id, g]) => `{${str(id)}, ${str(g.name)}, ${str(g.kind)}, ${g.NA},
 {{${g.kernel.map(part).join(',\n ')}}},
 ${raw(g.retime)}}`).join(',\n')}
};
const std::vector<ModalTemplate> KIT_MODAL = {
${Object.entries(t.modal).flatMap(([kind, byWG]) => Object.entries(byWG).map(([WG, ks]) => `{${str(kind)}, ${WG},
 {{${ks.map(part).join(',\n ')}}}}`)).join(',\n')}
};
`;
}

/** The GPU kernels as templates (src/engine/wgsl-template.js): every grid instrument's, every modal kind's. */
export const wgslTemplates = () => kitTemplates(Object.values(INSTRUMENTS), [DRUM2_KIND, BASS_KIND, GUITAR_KIND]);

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(`${writeKitData().length} instruments`);
