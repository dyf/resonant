/**
 * The instruments as data, for the C++ runtime.
 *
 *   dist/kit.json          for any host
 *   dist/kit_wgsl.inc      the GPU's kernels (runtime/gpu/*.wgsl) as C++ strings
 *   dist/kit_instruments.inc  every instrument's controls (the kick, toms and strings too) and the kit's pieces
 *
 * The parameters (runtime/src/params.cpp) read: id, params, ramps, finger (damp, push), output (pickup, gain).
 * The grids (grid.cpp) read: fields, the geometry (kit.json carries its source; the C++ gets it compiled), the grid
 * sizes.
 * The grid core (core.cpp) reads: carries, the coupling (none or stretch); the C++ gets each instrument's kernels
 * (runtime/src/grid_kernels.hpp).
 * The session reads each instrument's controls as physics: the inputs and their defaults, the extra
 * outputs, and the functions, compiled (spec.control).
 */
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { INSTRUMENTS } from '../src/instruments/index.js';
import { compileGeometry } from '../src/lang/geometry.js';
import { controlInputs } from '../src/lang/control.js';
import { kick } from '../src/instruments/kick.js';
import { tom } from '../src/instruments/tom.js';
import { snare } from '../src/instruments/snare.js';
import { bass, guitar } from '../src/instruments/strings.js';
import { piano } from '../src/instruments/piano.js';
import { PIECES } from '../src/core/kit.js';
import { DRUM_GESTURES } from '../src/instruments/gestures.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const PICKUP = { displacement: 0, velocity: 1, acceleration: 2 };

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
  const inst = (s) => `  {${str(s.id)}, ${str(s.name)}, ${str(s.kind ?? 'grid')}, {
${(s.controls ?? []).map((c) => `    ${control(c)},`).join('\n')}
  },
   ${list(s.gestures ?? DRUM_GESTURES)}, {${s.grid?.cpu.G ?? 0}, ${num(s.grid?.cpu.R ?? 0)}}, ${!!s.cpuOnly}, ${s.detail ? `KhzDetail{${s.detail.live}, ${s.detail.fine}, ${s.detail.min}, ${s.detail.max}}` : 'std::nullopt'}},`;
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
  writeFileSync(join(outDir, 'kit_instruments.inc'), instrumentsInc());
  writeFileSync(join(outDir, 'kit_wgsl.inc'), wgslInc());
  return data;
}

/** The GPU's kernels for the C++ host (runtime/src/wgsl.cpp): stick.wgsl as STICK_WGSL, and so on. */
export function wgslInc() {
  const dir = join(root, 'runtime', 'gpu');
  const text = (f) => readFileSync(join(dir, f), 'utf8').replaceAll('\r\n', '\n');
  return `/* generated by build/kit-data.js from runtime/gpu: do not edit */\n` + readdirSync(dir).filter((f) => f.endsWith('.wgsl')).sort()
    .map((f) => `constexpr std::string_view ${f.replace('.', '_').toUpperCase()} = R"WGSL(${text(f)})WGSL";\n`).join('');
}

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(`${writeKitData().length} instruments`);
