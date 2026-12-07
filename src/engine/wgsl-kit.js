/**
 * One GPU kernel for a whole kit. Each instrument's own kernel (genWGSL) is rewritten into a function, run_i, and
 * one entry point hands each workgroup to its instrument: instrument i owns workgroups [first_i, first_i + groups_i).
 * One dispatch then runs every instrument side by side, on separate compute units, where separate dispatches
 * (even in one pass) run one after another.
 *
 * What the rewrite changes, per instrument:
 *   - its storage buffers become regions of four shared ones: rw (state, tape, carries, stress-weighted fields),
 *     ro (fields, stress modes / mask), rou (the inside-cell list), xba (the hi-hat's exchange); bases are constants
 *   - its parameter block becomes its own uniform binding, Q_i
 *   - its workgroup memory becomes a region of one shared array W: only one instrument runs in a workgroup, so they
 *     overlap, and the kit needs only the largest instrument's (the drum's two grids fill all 32 KB). The u32
 *     ones (the inside-cell mask MB, the scalar wna) live there bit-cast
 *   - its module-scope names (constants, functions, structs) get a suffix; the shared maths stays once
 * All instruments use the same workgroup size.
 */
import { genWGSL, genRetimeWGSL } from './wgsl.js';
import { MATH_WGSL } from './wgsl-common.js';
import { genKickWGSL } from '../kick/wgsl.js';

/** Where an instrument's data sits in the shared buffers (in 4-byte words). */
export const KIT_BUFFERS = ['rw', 'ro', 'rou', 'xba'];
export const STORAGE = { st: 'rw', tape: 'rw', cr: 'rw', cp: 'rw', fld: 'ro', psi: 'ro', md: 'ro', ix: 'rou', xb: 'xba' };   // md, ix: a kick's model

const words = (re, s) => [...s.matchAll(re)].map((m) => m[1]);
const notMember = (name) => new RegExp(`(?<![.\\w])${name}(?!\\w)`, 'g');

/**
 * Rewrite one instrument's kernel text. bases: word offsets of its regions ({st, tape, cr, cp, fld, psi, ix, xb});
 * i: its index (names and binding). Returns { code, struct, run, params, wf, wu }: the rewritten code, its
 * parameter struct, its run function's name and parameter names, and the workgroup words it needs (wf).
 */
/**
 * Rewrite every index expression name[idx] (brackets matched, so idx may hold its own): f(idx, value) gives the
 * replacement, value being the right-hand side when it is the target of a plain assignment `name[idx] = value;`.
 */
function reindex(s, name, f) {
  const re = new RegExp(`(?<![.\\w])${name}\\[`, 'g');
  let out = '', last = 0, m;
  while ((m = re.exec(s))) {
    let d = 1, j = m.index + m[0].length;
    for (; d && j < s.length; j++) d += s[j] === '[' ? 1 : s[j] === ']' ? -1 : 0;
    const idx = s.slice(m.index + m[0].length, j - 1), as = /^\s*=(?!=)\s*([^;]+);/.exec(s.slice(j));
    out += s.slice(last, m.index) + f(idx, as ? as[1] : null);
    last = j + (as ? as[0].length : 0); re.lastIndex = last;
  }
  return out + s.slice(last);
}

function rewrite(code, i, bases) {
  let s = code.replace('enable subgroups;\n', '').replace(MATH_WGSL, '');
  // the parameter struct (renamed; fields left alone) and the bindings (gone: the kit declares its own)
  let struct = '';
  s = s.replace(/struct Params \{[^}]*\};/, (m) => { struct = m.replace('struct Params', `struct Params_${i}`); return ''; });
  s = s.replace(/@group\(0\) @binding\(\d+\) var[^;]*;\n?/g, '').replace(/override VAR: u32 = 0u;\n?/, '').replace(notMember('VAR'), '0u');
  // workgroup memory: lay out this instrument's arrays (and its u32 scalar) in W
  let wf = 0;
  const wg = {}, wu = {};
  s = s.replace(/var<workgroup> (\w+): (?:array<(f32|u32), (\d+)>|u32);[^\n]*\n?/g, (_m, name, type, n) => {
    (type === 'f32' ? wg : wu)[name] = wf; wf += type ? +n : 1;
    return '';
  });
  // u32 workgroup values, bit-cast in and out of W: the scalar's writes and uniform loads, the arrays' writes and reads
  for (const [name, o] of Object.entries(wu)) {
    s = s.replace(new RegExp(`workgroupUniformLoad\\(&${name}\\)`, 'g'), `bitcast<u32>(workgroupUniformLoad(&W[${o}u]))`);
    s = s.replace(new RegExp(`(?<![.\\w])${name} = ([^;]+);`, 'g'), `W[${o}u] = bitcast<f32>($1);`);
    s = reindex(s, name, (idx, v) => (v != null ? `W[${o}u + (${idx})] = bitcast<f32>(${v});` : `bitcast<u32>(W[${o}u + (${idx})])`));
  }
  // module-scope names get the suffix
  const names = [...words(/^const (\w+)/gm, s), ...words(/; const (\w+)/g, s), ...words(/^fn (\w+)\(/gm, s)].filter((n) => n !== 'main');
  for (const n of new Set(names)) s = s.replace(notMember(n), `${n}_${i}`);
  // storage and workgroup arrays through the shared ones
  const at = (arr, o) => (idx, v) => `${arr}[${o}u + (${idx})]` + (v != null ? ` = ${v};` : '');
  for (const [name, buf] of Object.entries(STORAGE)) s = reindex(s, name, at(buf, bases[name] ?? 0));
  for (const [name, o] of Object.entries(wg)) s = reindex(s, name, at('W', o));
  s = s.replace(/(?<![.\w])Q\./g, `Q_${i}.`);
  // the entry point becomes run_i, its builtins plain parameters
  let params = [];
  s = s.replace(/@compute @workgroup_size\(\d+\)\s*\nfn main\((.*)\) \{/, (_m, args) => {
    params = args.split(',').map((a) => a.replace(/@builtin\([^)]*\)\s*/, '').trim()).filter(Boolean);
    return `fn run_${i}(${params.join(', ')}) {`;
  });
  return { code: s, struct, run: `run_${i}`, params: params.map((p) => p.split(':')[0].trim()), wf };
}

/**
 * The kit's kernel. voices: [{ spec, grid, bases, groups }] in workgroup order; a two-head drum (kick, tom) is
 * { modal: true, name, bases, groups: 1 }: its modal kernel (src/kick/wgsl.js) in one workgroup. Returns { code, groups } where
 * groups is the total workgroup count to dispatch.
 */
export function genWGSLKit(voices, WG, { subgroups = false } = {}) {
  const parts = voices.map((v, i) => rewrite(v.modal ? genKickWGSL({ subgroups, WG, kit: true }) : genWGSL(v.spec, v.grid, WG, { subgroups }), i, v.bases));
  const WF = Math.max(1, ...parts.map((p) => p.wf));
  let first = 0;
  const calls = parts.map((p, i) => {
    const lo = first; first += voices[i].groups;
    const args = p.params.map((a) => (a === 'wid' ? `vec3u(w - ${lo}u, 0u, 0u)` : a));
    return `${i ? 'else ' : ''}if (w < ${first}u) { ${p.run}(${args.join(', ')}); }`;
  });
  const sg = subgroups ? ', @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32' : '';
  const code = `${subgroups ? 'enable subgroups;\n' : ''}// the kit: ${voices.map((v) => (v.modal ? `${v.name} (modes)` : `${v.spec.name} ${v.grid.G}x${v.grid.G}`)).join(', ')}; ${WG} threads a workgroup
${parts.map((p) => p.struct).join('\n')}
${parts.map((_p, i) => `@group(0) @binding(${i}) var<uniform> Q_${i}: Params_${i};`).join('\n')}
@group(0) @binding(${parts.length}) var<storage, read_write> rw: array<f32>;
@group(0) @binding(${parts.length + 1}) var<storage, read> ro: array<f32>;
@group(0) @binding(${parts.length + 2}) var<storage, read> rou: array<u32>;
@group(0) @binding(${parts.length + 3}) var<storage, read_write> xba: array<atomic<u32>>;
var<workgroup> W: array<f32, ${WF}>;
${MATH_WGSL}
${parts.map((p) => p.code).join('\n')}

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u${sg}) {
  let w = wid.x;
  ${calls.join('\n  ')}
}
`;
  return { code, groups: first, workgroupWords: WF };
}

/** The step-length change pass for one instrument of the kit (its own small pipeline, on the shared buffers). */
export function genRetimeWGSLKit(spec, grid, bases) {
  let s = genRetimeWGSL(spec, grid);
  s = s.replace(/@group\(0\) @binding\([123]\) var[^;]*;\n/g, '');
  s = s.replace('@group(0) @binding(0) var<uniform> R: RT;', `@group(0) @binding(0) var<uniform> R: RT;
@group(0) @binding(1) var<storage, read_write> rw: array<f32>;
@group(0) @binding(2) var<storage, read> rou: array<u32>;`);
  for (const [name, buf] of Object.entries({ st: 'rw', cr: 'rw', ix: 'rou' })) s = s.replace(new RegExp(`(?<![.\\w])${name}\\[`, 'g'), `${buf}[${bases[name]}u + `);
  return s;
}
