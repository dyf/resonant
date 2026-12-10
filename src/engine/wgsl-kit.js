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
 *   - its module-scope names (constants, functions) get a suffix; the shared maths stays once
 * All instruments use the same workgroup size. The rewrite reads the kernel as tokens and top-level declarations
 * (src/engine/wgsl-tokens.js), so a name is only ever a name and brackets match.
 */
import { genWGSL, genRetimeWGSL } from './wgsl.js';
import { MATH_WGSL, sumsPerStep } from './wgsl-common.js';
import { splitCounts } from './wgsl-split.js';
import { tokens, text, closing, declarations, isName } from './wgsl-tokens.js';
import { ph, expand, kernelNumbers } from './wgsl-template.js';

/** Where an instrument's data sits in the shared buffers (in 4-byte words). */
export const KIT_BUFFERS = ['rw', 'ro', 'rou', 'xba'];
export const STORAGE = { st: 'rw', tape: 'rw', cr: 'rw', cp: 'rw', fld: 'ro', psi: 'ro', md: 'ro', ix: 'rou', xb: 'xba' };   // md, ix: a kick's model

const MATH_NAMES = new Set(declarations(tokens(MATH_WGSL)).map((d) => d.name));

/**
 * Rewrite one instrument's kernel. bases: word offsets of its regions ({st, tape, cr, cp, fld, psi, ix, xb});
 * i: its index (names and binding). Returns { code, struct, run, params, wf }: the rewritten code, its parameter
 * struct, its run function's name and parameter names, and the workgroup words it needs (wf). It works on the
 * kernel's tokens and top-level declarations (src/engine/wgsl-tokens.js), not on patterns in its text.
 */
function rewrite(code, i, bases) {
  const decls = declarations(tokens(code)), template = typeof i === 'string';
  let struct = '', wf = 0, run = null;
  const wg = {}, wu = {}, suffixed = new Set(), keep = [], wgList = [];
  // a template's workgroup arrays sit at placeholders (wgsl-template.js): their sizes may be placeholders too
  const place = (name, size) => { if (!template) { const o = wf; wf += +size; return o; } wgList.push([name, size]); return ph(`W_${name}`); };
  for (const d of decls) {
    if (d.kind === 'enable' || d.kind === 'override') continue;                       // the kit says what it enables
    if (MATH_NAMES.has(d.name) && d.kind !== 'var') continue;                         // the shared maths: once, in the kit
    if (d.kind === 'struct' && d.name === 'Params') {                                 // the parameter block: renamed
      const t = d.toks.map((x) => ({ ...x })); t[t.findIndex((x) => x.v === 'Params')].v = `Params_${i}`;
      struct = text(t).trim(); continue;
    }
    if (d.kind === 'var' && (d.space === 'uniform' || d.space === 'storage')) continue; // bindings: the kit's own
    if (d.kind === 'var' && d.space === 'workgroup') {                                // workgroup memory: a region of W
      const t = d.toks, c = t.findIndex((x) => x.v === ':'), ty = t[c + 1].v;
      if (ty === 'array') { const el = t[c + 3].v; (el === 'f32' ? wg : wu)[d.name] = place(d.name, t[c + 5].v); }
      else wu[d.name] = place(d.name, '1');
      continue;
    }
    if ((d.kind === 'const' || d.kind === 'fn') && !(d.kind === 'fn' && d.entry)) suffixed.add(d.name);
    keep.push(d);
  }
  const storage = Object.fromEntries(Object.entries(STORAGE).map(([n, buf]) => [n, [buf, bases[n] ?? 0]]));
  const arrays = { ...storage, ...Object.fromEntries(Object.entries(wg).map(([n, o]) => [n, ['W', o]])) };
  // the body of every declaration kept, token by token
  const R = renamer({ arrays, wu, suffixed, i });
  const out = [];
  for (const d of keep) {
    const t = d.toks;
    let k = 0;
    if (d.kind === 'fn' && d.entry) {                                                 // the entry point: run_i(...)
      const f = t.findIndex((x) => x.v === 'fn'), open = f + 2, close = closing(t, open), params = [];
      for (let j = open + 1; j < close; j++) {
        if (t[j].v === '@') { j++; if (t[j + 1]?.v === '(') j = closing(t, j + 1); continue; }   // builtins: plain parameters
        if (t[j].t === 'id' && t[j + 1]?.v === ':') {
          let e = j + 2, depth = 0;
          for (; e < close; e++) { if (t[e].v === '<') depth++; else if (t[e].v === '>') depth--; else if (t[e].v === ',' && !depth) break; }
          params.push({ name: t[j].v, type: text(t.slice(j + 2, e)).trim() }); j = e;
        }
      }
      run = { name: `run_${i}`, params };
      out.push(`\nfn run_${i}(${params.map((p) => `${p.name}: ${p.type}`).join(', ')})`);
      k = close + 1;
    }
    out.push(R(t.slice(k)));
  }
  if (!run) throw new Error('kit: a kernel without an entry point');
  return { code: out.join(''), struct, run: run.name, params: run.params.map((p) => p.name), ...(template ? { wg: wgList } : { wf }) };
}

/**
 * Tokens written back with the kit's renames: an array of a shared buffer or of W at its region (buf[o + (k)]),
 * a u32 in W bit-cast in and out (W[o] = bitcast<f32>(v); bitcast<u32>(W[o])), VAR as 0u, Q as Q_i, the
 * module's own names with their suffix. Indices and right-hand sides are renamed the same way.
 */
function renamer({ arrays, wu, suffixed, i }) {
  const R = (t) => {
    const out = [];
    for (let k = 0; k < t.length; k++) {
      const x = t[k], name = isName(t, k) ? x.v : null;
      if (name === 'workgroupUniformLoad' && t[k + 2]?.v === '&' && wu[t[k + 3]?.v] != null && t[k + 4]?.v === ')') {
        out.push(`${x.pre}bitcast<u32>(workgroupUniformLoad(&W[${wu[t[k + 3].v]}u]))`); k += 4; continue;
      }
      if (name != null && wu[name] != null) {
        let at = `${wu[name]}u`, end = k;
        if (t[k + 1]?.v === '[') { end = closing(t, k + 1); at = `${wu[name]}u + (${R(t.slice(k + 2, end)).trim()})`; }
        if (t[end + 1]?.v === '=') {                                                   // a write: to the end of the statement
          let e = end + 2; while (t[e].v !== ';') { if ('([{'.includes(t[e].v)) e = closing(t, e); e++; }
          out.push(`${x.pre}W[${at}] = bitcast<f32>(${R(t.slice(end + 2, e)).trim()});`); k = e; continue;
        }
        out.push(`${x.pre}bitcast<u32>(W[${at}])`); k = end; continue;
      }
      if (name != null && arrays[name] && t[k + 1]?.v === '[') {
        const [buf, o] = arrays[name], end = closing(t, k + 1);
        out.push(`${x.pre}${buf}[${o}u + (${R(t.slice(k + 2, end)).trim()})]`); k = end; continue;
      }
      if (name === 'VAR') { out.push(`${x.pre}0u`); continue; }
      if (name === 'Q' && i != null) { out.push(`${x.pre}Q_${i}`); continue; }
      if (name != null && suffixed.has(name)) { out.push(`${x.pre}${name}_${i}`); continue; }
      out.push(x.pre + x.v);
    }
    return out.join('');
  };
  return R;
}

/**
 * The kit's kernel. voices: [{ spec, grid, bases, groups }] in workgroup order; a two-head drum (kick, tom) is
 * { modal: true, name, bases, groups: 1 }: its modal kernel (src/kick/wgsl.js) in one workgroup. Returns { code, groups } where
 * groups is the total workgroup count to dispatch.
 */
export function genWGSLKit(voices, WG, { subgroups = false } = {}) {
  const parts = voices.map((v, i) => rewrite(v.modal ? v.kind.wgsl({ subgroups, WG, kit: true }) : genWGSL(v.spec, v.grid, WG, { subgroups }), i, v.bases));
  return assembleKit(voices, parts, WG, subgroups);
}

/** The kit's kernel around its voices' rewritten kernels (parts: { code, struct, run, params, wf }). */
function assembleKit(voices, parts, WG, subgroups) {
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
export function genRetimeWGSLKit(spec, grid, bases, { template = false } = {}) {
  const decls = declarations(tokens(genRetimeWGSL(spec, grid, { template })));
  const arrays = Object.fromEntries(Object.entries({ st: 'rw', cr: 'rw', ix: 'rou' }).map(([n, buf]) => [n, [buf, bases[n]]]));
  const R = renamer({ arrays, wu: {}, suffixed: new Set(), i: null });
  const out = [];
  for (const d of decls) {
    if (d.kind === 'var' && (d.space === 'uniform' || d.space === 'storage')) {
      if (d.space === 'uniform') out.push(`${text(d.toks)}
@group(0) @binding(1) var<storage, read_write> rw: array<f32>;
@group(0) @binding(2) var<storage, read> rou: array<u32>;`);
      continue;   // its own storage bindings: the kit's shared ones (above)
    }
    out.push(d.kind === 'fn' ? R(d.toks) : text(d.toks));
  }
  return out.join('');
}

/* ------------------------------ templates (wgsl-template.js) ------------------------------ */

const TEMPLATE_BASES = Object.fromEntries(Object.keys(STORAGE).map((n) => [n, ph(`B_${n}`)]));
/** Which kind of kernel a grid instrument has (wgsl-template.js NUMBER_KEYS). */
export const gridKernelKind = (spec) => (spec.contact ? 'split' : spec.coupling ? 'coupled' : 'plain');

const kitPart = (p) => ({ code: p.code, struct: p.struct, params: p.params, wg: p.wg });
/** A grid instrument's kit-ready kernel as a template (its numbers, index and bases as placeholders). */
export const gridTemplate = (spec, subgroups) => kitPart(rewrite(genWGSL(spec, null, null, { subgroups, template: true }), ph('I'), TEMPLATE_BASES));
/** A modal kind's (the kick's, the strings') kit-ready kernel for WG threads as a template. */
export const modalTemplate = (kind, WG, subgroups) => kitPart(rewrite(kind.wgsl({ subgroups, WG, kit: true }), ph('I'), TEMPLATE_BASES));
/** A grid instrument's step-change pass in the kit as a template. */
export const retimeTemplate = (spec) => genRetimeWGSLKit(spec, null, TEMPLATE_BASES, { template: true });

/**
 * Every template the hosts need: { grid: { id: { kind, NA, kernel: [without subgroups, with], retime } },
 * modal: { kind: { WG: [without, with] } } } for the kit's workgroup sizes. The build writes it (build/kit-data.js:
 * dist/kit_wgsl.inc for the C++ host; the page's bundle gets it as globalThis.__RESONANT_WGSL__).
 */
export const KIT_WG = [256, 512];
export function kitTemplates(specs, kinds, WGs = KIT_WG) {
  const grid = {}, modal = {};
  for (const s of specs) {
    grid[s.id] = { name: s.name, kind: gridKernelKind(s), NA: s.coupling && !s.contact ? sumsPerStep(s) : 0,
      kernel: [false, true].map((sg) => gridTemplate(s, sg)), retime: retimeTemplate(s) };
  }
  for (const k of kinds) modal[k.name] = Object.fromEntries(WGs.map((WG) => [WG, [false, true].map((sg) => modalTemplate(k, WG, sg))]));
  return { math: MATH_WGSL, grid, modal };
}

// the templates: the build's (the page), else made from the generators on first use (and kept)
const made = new Map();
const builtTemplates = () => (globalThis.__RESONANT_WGSL_BUILT__ ? globalThis.__RESONANT_WGSL__ : null);
const once = (key, f) => { if (!made.has(key)) made.set(key, f()); return made.get(key); };
const gridT = (spec, sg) => builtTemplates()?.grid[spec.id]?.kernel[+sg] ?? once(`g:${spec.id}:${sg}`, () => gridTemplate(spec, sg));
const modalT = (kind, WG, sg) => builtTemplates()?.modal[kind.name]?.[WG]?.[+sg] ?? once(`m:${kind.name}:${WG}:${sg}`, () => modalTemplate(kind, WG, sg));
const retimeT = (spec) => builtTemplates()?.grid[spec.id]?.retime ?? once(`r:${spec.id}`, () => retimeTemplate(spec));

/** A grid instrument's kernel numbers for its grid (as wgsl-template.js kernelNumbers). */
export function gridNumbers(spec, grid, WG) {
  const kind = gridKernelKind(spec), NI = grid.ix.length;
  if (kind === 'split') { const { NI0, NI1 } = splitCounts(grid); return kernelNumbers(kind, { G: grid.G, NI, NI0, NI1, WG }); }
  return kernelNumbers(kind, { G: grid.G, NI, WG, NA: kind === 'coupled' ? sumsPerStep(spec) : 0 });
}

/** A template part filled in for voice i: its index, its bases, its numbers, its workgroup arrays' places. */
function fill(t, i, bases, numbers = {}) {
  const n = { ...numbers, I: i };
  for (const k of Object.keys(STORAGE)) n[`B_${k}`] = bases[k] ?? 0;
  let wf = 0;
  for (const [name, size] of t.wg) { n[`W_${name}`] = wf; wf += +expand(size, n); }
  return { code: expand(t.code, n), struct: expand(t.struct, n), run: `run_${i}`, params: t.params, wf };
}

/** The kit's kernel from the templates: the same text genWGSLKit writes (voices as there). */
export function kitFromTemplates(voices, WG, { subgroups = false } = {}) {
  const parts = voices.map((v, i) => (v.modal ? fill(modalT(v.kind, WG, subgroups), i, v.bases)
    : fill(gridT(v.spec, subgroups), i, v.bases, gridNumbers(v.spec, v.grid, WG))));
  return assembleKit(voices, parts, WG, subgroups);
}

/** A kit voice's step-change pass from its template: the same text genRetimeWGSLKit writes. */
export function retimeFromTemplate(spec, grid, bases) {
  const n = kernelNumbers('retime', { G: grid.G, NI: grid.ix.length });
  for (const k of Object.keys(STORAGE)) n[`B_${k}`] = bases[k] ?? 0;
  return expand(retimeT(spec), n);
}