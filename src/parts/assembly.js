/**
 * Assemblies: instruments made of modal parts joined by components, written once and compiled to C (the CPU's
 * WebAssembly) and WGSL (the GPU), as the grid instruments' update language is (src/lang).
 *
 *   parts       named ranges of one list of modes (a batter head, a resonant head; later strings, a body). Every
 *               mode advances with its own exact frequency and decay: u' = 2u - up - K1 u + K2 up + UDH f (K1 =
 *               2 - 2R cos wh, K2 = 1 - R^2, both small: kept apart from the 2 and the 1 so float32 keeps the pitch).
 *   components  what joins the parts and feeds them (src/parts/components.js): tension modulation, the air in a
 *               shell, the room, a beater or stick in contact, mics. Each brings state, parameters, arrays and
 *               code for the phases of a step, in a small neutral language both targets share (below); the few
 *               things that need each target's own shape (a sparse matrix product spread over a workgroup) bring
 *               code for each.
 *
 * One step (one sample), in phases, with sums over the modes between them:
 *   events  a stroke, a release, a pluck: at their sample within the batch, up to EV_MAX a batch (both targets)
 *   P1      per mode: contributions to sums (tension measures, volume velocities); then per-target extras (x1)
 *   S1      scalars on those sums (the room, the tension modulation's coefficients)
 *   P2      per mode: the explicit update ul with every explicit force; sums for the implicit solves
 *   S2      implicit solves (a contact's Newton iteration, the tension modulation's scalar)
 *   P3      per mode: the final value ul + implicit forces; sums of the new state (mics); extras (x3)
 *   S3      outputs (out_<name> for each of the assembly's outputs)
 *
 * The neutral language (parsed and checked by src/lang/neutral.js, which writes it as C or WGSL): `let x = e;` `var x = e;` `x = e;` `x += e;` (-=, *=), `if (c) { } else { }`, `repeat (N) {
 * ... break; }`, `once { }` (one thread on the GPU: writes to shared state); expressions with + - * / < > <= >=
 * == != && || ( ); floats written with a dot (1.0); sqrt abs max min pow floor, f(x) (to float), idx(x) (to an
 * index). Per-mode code reads and writes this mode's values as @NAME (u, up, K1, ...; @ul, @un: its explicit and
 * final new values) and any declared array as NAME[k]. Names must be declared: an assembly's counts, params,
 * states, arrays, sums and outputs, an event's arguments, and what earlier phases of the step declared at their
 * top level; whole numbers are indices, and mixing them with floats needs f(x) or idx(x).
 */

/* --------------------------- the neutral language --------------------------- */

import { compile } from '../lang/neutral.js';

/** Rewrite every name[idx] (brackets matched): f(idx) gives the replacement. */
export function reindex(s, name, f) {
  const re = new RegExp(`(?<![.\\w])${name}\\[`, 'g');
  let out = '', last = 0, m;
  while ((m = re.exec(s))) {
    let d = 1, j = m.index + m[0].length;
    for (; d && j < s.length; j++) d += s[j] === '[' ? 1 : s[j] === ']' ? -1 : 0;
    out += s.slice(last, m.index) + f(s.slice(m.index + m[0].length, j - 1));
    last = j; re.lastIndex = last;
  }
  return out + s.slice(last);
}
const modeRefs = (code, ref) => code.replace(/@(\w+)/g, (_m, n) => ref(n));

/* --------------------------- assembling --------------------------- */

export const MMAX = 2048;       // modes a GPU kernel holds by default (registers and workgroup memory)
export const EV_MAX = 16;       // events a batch, sorted by sample (same sample: in order)

/**
 * An assembly: def = { id, parts: [names], components: [component or (assembly) => component], outputs: [names],
 * out: neutral S3 code setting out_<name> }. A component (all fields optional):
 *   params     f32 parameters, set per batch          states   f32 scalars kept from batch to batch
 *   counts     u32 sizes (the model's)                perMode  { NAME: 'coef' | 'state' }: a value per mode
 *   arrays     [{ name, kind: 'coef' | 'state' | 'index', size: (counts) => n, next?: true (state not read back) }]
 *   forces     [{ name, weight, part }]: implicit point forces (F on the modes through weight), for the others to see
 *   p1, p2, p3 { acc: [sums], mode: { part | '*': code }, force: { part | '*': expr } (p2: explicit; p3: implicit),
 *                pre: { c, wgsl } (p2: per-mode code before the forces) }
 *   x1, x3     { c, wgsl }: per-target code after P1's and P3's mode loops (before their sums on the GPU)
 *   after1     { c, wgsl }: after P1's sums       s1, s2, s3: neutral scalar code
 *   events     { name: { args: [names, at most 4], s: code, acc: [sums], mode: { part: code }, s2: code } }
 *   p3.post    { part: code }: per mode, after the implicit forces, may change un_ (an implicit damping)
 *   workgroup  [{ name, n }] (GPU)                load, store: { wgsl }: per-thread state in and out (GPU)
 * Components that join the same event are run in order: their s, then all modes, then their s2.
 */
export function assemble(def) {
  const partial = { id: def.id, parts: def.parts, outputs: def.outputs, forces: [] };
  const comps = [];
  for (const c of def.components) { const x = typeof c === 'function' ? c(partial) : c; comps.push(x); partial.forces.push(...(x.forces ?? [])); }
  const uniq = (xs) => [...new Set(xs)];
  const all = (k) => uniq(comps.flatMap((c) => c[k] ?? []));
  const perMode = { K1: 'coef', K2: 'coef', UD: 'coef', UDH: 'coef', u: 'state', up: 'state' };
  for (const c of comps) for (const [k, v] of Object.entries(c.perMode ?? {})) if (perMode[k] !== 'state') perMode[k] = v;   // any component writing it makes it state
  const events = {};
  for (const c of comps) for (const [name, e] of Object.entries(c.events ?? {})) (events[name] ??= []).push(e);
  const a = {
    ...partial, out: def.out ?? '', components: comps, perMode,
    counts: uniq(['M', ...def.parts.map((_, i) => `e${i}`), ...all('counts')]),
    params: uniq(['h', ...all('params')]),
    states: all('states'),
    arrays: comps.flatMap((c) => c.arrays ?? []),
    events: Object.entries(events).map(([name, es]) => ({ name, list: es, args: uniq(es.flatMap((e) => e.args ?? [])) })),
    maxModes: def.maxModes ?? MMAX,
  };
  for (const e of a.events) if (e.args.length > 4) throw new Error(`${a.id}: event ${e.name} has more than 4 arguments`);
  a.arrayKind = Object.fromEntries(a.arrays.map((x) => [x.name, x.kind]));
  return a;
}

/**
 * A component's entry for a part ('*': every part), as neutral code; an entry may be { c, wgsl } when the targets
 * differ: that target's code is kept aside (X.raws) and stands in the neutral code as __raw(n).
 */
const partCode = (entry, part, X) => (entry ? [entry['*'], entry[part]].filter(Boolean).map((x) => {
  if (typeof x === 'string') return x;
  const code = x[X.t];
  return code ? `__raw(${X.raws.push(code) - 1})` : '';
}).filter(Boolean).join('\n') : '');
const accOf = (comps, ph) => [...new Set(comps.flatMap((c) => c[ph]?.acc ?? []))];
const scalars = (comps, ph) => comps.map((c) => c[ph]).filter((x) => typeof x === 'string').join('\n');
const target = (comps, ph, t, o) => comps.map((c) => c[ph]?.[t]).filter(Boolean).map((x) => (typeof x === 'function' ? x(o) : x)).join('\n');

/** The per-mode body of a phase for one part, in neutral code with @refs (both targets build their loops on it). */
function modeBody(a, phase, part, X) {
  const t = X;
  const cs = a.components, own = (ph) => cs.map((c) => partCode(c[ph]?.mode, part, t)).filter(Boolean).map((x) => `{\n${x}\n}`).join('\n');
  if (phase === 'p1') return own('p1');
  if (phase === 'p2') {
    const f = cs.map((c) => partCode(c.p2?.force, part, t)).filter(Boolean), pre = cs.map((c) => partCode(c.p2?.pre, part, t)).filter(Boolean).join('\n');
    return `${pre}\nvar f_ = ${f.length ? f.join(' + ') : '0.0'};\nlet ul_ = step2(@u, @up, @K1, @K2, @UDH*f_);\n@ul = ul_;\n${own('p2')}`;
  }
  if (phase === 'p3') {
    const f = cs.map((c) => partCode(c.p3?.force, part, t)).filter(Boolean);
    const post = cs.map((c) => partCode(c.p3?.post, part, t)).filter(Boolean).map((x) => `{\n${x}\n}`).join('\n');
    return `var un_ = @ul${f.length ? ' + ' + f.join(' + ') : ''};\n${post}\n${own('p3')}\n@up = @u; @u = un_;`;
  }
  throw new Error(phase);
}

/**
 * What an assembly's neutral code may name (src/lang/neutral.js): the counts and the sample t (indices), params
 * (fixed), states and every phase's sums (floats), the arrays, the outputs; X.raws: target code kept aside.
 */
function context(a, t) {
  const names = { t: { type: 'i', mut: false } };
  for (const n of a.counts) names[n] = { type: 'i', mut: false };
  for (const n of a.params) names[n] = { type: 'f', mut: false };
  for (const n of a.states) names[n] = 'f';
  for (const x of a.arrays) names[x.name] = x.kind === 'index' ? 'i[]' : 'f[]';
  for (const o of a.outputs) names[`out_${o}`] = 'f';
  for (const ph of ['p1', 'p2', 'p3']) for (const n of accOf(a.components, ph)) names[n] = 'f';
  for (const e of a.events) for (const x of e.list) for (const n of x.acc ?? []) names[n] = 'f';
  return { t, raws: [], names, refs: [...Object.keys(a.perMode), 'ul', 'un'] };
}
/** Neutral code at the step's top level (its declarations stay for what follows), or in a scope of its own. */
const scalar = (X, code, where, extra = null) => compile(code, { target: X.t, names: extra ? { ...X.names, ...extra } : X.names, keep: !extra, raws: X.raws, where, index: X.index });

/* --------------------------- C --------------------------- */

/**
 * The block a C run works on, in 32-bit words: counts and event times (u32), params and states (f32), each
 * array's offset (u32, words from the block's start), then the arrays. Outputs are arrays out_<name> of OUT_MAX.
 */
export const OUT_MAX = 4096;
export function cLayout(a) {
  const words = {}; let w = 0;
  words.ev = w; w += 2 * EV_MAX;           // per slot: sample (u32), kind (u32); then 4 args (f32) per slot
  words.eva = w; w += 4 * EV_MAX;
  for (const n of a.counts) words[n] = w++;
  for (const n of a.params) words[n] = w++;
  for (const n of a.states) words[n] = w++;
  const arrays = [...Object.keys(a.perMode), 'F_', ...a.arrays.map((x) => x.name), ...a.outputs.map((o) => `out_${o}`)];
  for (const n of arrays) words[`o_${n}`] = w++;
  return { words, header: (w + 3) & ~3, arrays };
}

export function emitC(a) {
  const X = context(a, 'c'), L = cLayout(a), W = L.words, cs = a.components;
  const decl = [
    ...a.counts.map((n) => `const unsigned ${n} = H[${W[n]}];`),
    `const unsigned *ev_ = H + ${W.ev}; const float *eva_ = Hf + ${W.eva};`,
    ...a.params.map((n) => `const float ${n} = Hf[${W[n]}];`),
    ...a.states.map((n) => `float ${n} = Hf[${W[n]}];`),
    ...[...Object.keys(a.perMode), 'F_'].map((n) => `float *__restrict ${n} = base + H[${W[`o_${n}`]}];`),
    ...a.arrays.map((x) => (x.kind === 'index' ? `const unsigned *__restrict ${x.name} = H + H[${W[`o_${x.name}`]}];` : x.kind === 'coef' ? `const float *__restrict ${x.name} = base + H[${W[`o_${x.name}`]}];` : `float *__restrict ${x.name} = base + H[${W[`o_${x.name}`]}];`)),
    ...a.outputs.map((o) => `float *out_${o}_ = base + H[${W[`o_out_${o}`]}];`),
  ];
  const ref = (n) => (n === 'ul' ? 'F_[i]' : n === 'un' ? 'un_' : `${n}[i]`);
  // per mode, a loop over each part's modes; names: what the code around it has declared
  const loops = (body, where, names = X.names) => a.parts.map((part, pi) => {
    const code = body(part);
    if (!code.trim()) return '';
    const c = compile(code, { target: 'c', names: { ...names, i: { type: 'i', mut: false } }, refs: X.refs, ref, raws: X.raws.map((r) => modeRefs(r, ref)), where: `${a.id} ${where} (${part})` });
    return `for (unsigned i = ${pi ? `e${pi - 1}` : '0'}; i < e${pi}; i++) {\n${c}\n}`;
  }).join('\n');
  const accs = (names) => names.map((n) => `float ${n} = 0;`).join(' ');
  // an event's code, in its own scope: its arguments, what its s declares (for its loop and s2)
  const evCode = (e, acc) => {
    const names = { ...X.names, ...Object.fromEntries(e.args.map((x) => [x, { type: 'f', mut: false }])) }, w = `${a.id} event ${e.name}`;
    const one = (code, where) => compile(code, { target: 'c', names, keep: true, raws: X.raws, where });
    return [one(e.list.map((x) => x.s ?? '').join('\n'), w), accs(acc), loops((part) => e.list.map((x) => partCode(x.mode, part, X)).filter(Boolean).join('\n'), `event ${e.name}`, names),
      one(e.list.map((x) => x.s2 ?? '').join('\n'), w)].join('\n');
  };
  const events = `for (unsigned k_ = 0; k_ < ${EV_MAX} && ev_[2*k_] <= t; k_++) {
  if (ev_[2*k_] != t) continue;
  const unsigned kind_ = ev_[2*k_ + 1]; const float *A_ = eva_ + 4*k_; (void)A_;
` + a.events.map((e, ki) => {
    const acc = [...new Set(e.list.flatMap((x) => x.acc ?? []))];
    return `${ki ? 'else ' : ''}if (kind_ == ${ki}) {
${e.args.map((x, j) => `const float ${x} = A_[${j}];`).join(' ')}
${evCode(e, acc)}
}`;
  }).join('\n') + '\n}';
  return `
/* ===== assembly ${a.id} (src/parts) ===== */
EXPORT void ${a.id}_run(unsigned *H, unsigned n) {
  float *Hf = (float *)H, *base = (float *)H;
  ${decl.join('\n  ')}
  ${decl.map((d) => `(void)${/(\w+) =/.exec(d)[1]};`).join(' ')}   /* not every target uses everything */
  for (unsigned t = 0; t < n; t++) {
${events}
${accs(accOf(cs, 'p1'))}
${loops((p) => modeBody(a, 'p1', p, X), 'P1')}
${target(cs, 'x1', 'c')}
${target(cs, 'after1', 'c')}
${scalar(X, scalars(cs, 's1'), `${a.id} S1`)}
${accs(accOf(cs, 'p2'))}
${loops((p) => modeBody(a, 'p2', p, X), 'P2')}
${scalar(X, scalars(cs, 's2'), `${a.id} S2`)}
${accs(accOf(cs, 'p3'))}
${loops((p) => modeBody(a, 'p3', p, X) + '\n@ul = 0.0;', 'P3')}
${target(cs, 'x3', 'c')}
${scalar(X, scalars(cs, 's3'), `${a.id} S3`)}
${scalar(X, a.out, `${a.id} out`)}
${a.outputs.map((o) => `out_${o}_[t] = out_${o};`).join(' ')}
  }
  for (unsigned i = 0; i < M; i++) { if (__builtin_fabsf(u[i]) < 1e-20f && __builtin_fabsf(up[i]) < 1e-20f) { u[i] = 0; up[i] = 0; } }
  ${a.states.map((n) => `Hf[${W[n]}] = ${n};`).join(' ')}
}
`;
}

/** C shared by every assembly: x^p for x > 0 without libm. */
export const ASSEMBLY_C = `
/* a mode's explicit step, in the order written: -ffast-math would fold it back into (2 - K1) u - (1 - K2) up,
   where float32 rounds away the small K1, K2 and with them the pitch of low modes (cents at 40 Hz) */
static inline __attribute__((unused)) float pa_step(float u, float up, float K1, float K2, float g) {
#pragma clang fp reassociate(off) contract(off)
  return ((u + (u - up)) - K1*u) + K2*up + g;
}
static inline __attribute__((unused)) float pa_max(float a, float b) { return a > b ? a : b; }   /* no libm: fmaxf may be a call */
static inline __attribute__((unused)) float pa_min(float a, float b) { return a < b ? a : b; }
static float pa_powf(float x, float p) {   /* x > 0; exp(p log x) by bit tricks + polynomials */
  union { float f; unsigned u; } v = { x };
  float e = (float)(int)((v.u >> 23) & 255u) - 127.0f;
  v.u = (v.u & 0x007fffffu) | 0x3f800000u;            /* mantissa in [1, 2) */
  float m = v.f, t = (m - 1.0f) / (m + 1.0f), t2 = t * t;
  float lg = 2.0f * t * (1.0f + t2 * (0.33333333f + t2 * (0.2f + t2 * (0.14285714f + t2 * 0.11111111f))));
  float y = p * (lg + e * 0.69314718f);               /* p * ln x */
  if (y < -80.0f) return 0.0f;
  if (y > 80.0f) y = 80.0f;
  float k = __builtin_floorf(y * 1.44269504f), f = y - k * 0.69314718f;
  float ex = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.04166667f + f * (0.00833333f + f * 0.00138889f)))));
  union { float f; unsigned u; } s; s.u = (unsigned)((int)k + 127) << 23;
  return ex * s.f;
}
`;

/* --------------------------- WGSL --------------------------- */


/**
 * The GPU's parameter block: u32 n, counts and event times, then f32 params, then u32 offsets of the arrays (in
 * their buffers: coef in md, index in ix, state in st). The state buffer: the states (f32), then per-mode state
 * arrays and state arrays, then the arrays marked next (written by the host, not read back).
 */
export function wgslLayout(a) {
  // first the event slots (16-byte rows: sample, kind; then the args), then the scalars
  const head = 6 * EV_MAX, u32 = ['n', ...a.counts];
  const f32 = [...a.params];
  const offs = [...Object.keys(a.perMode), ...a.arrays.map((x) => x.name)].map((n) => `o_${n}`);
  const words = head + Math.ceil((u32.length + f32.length + offs.length) / 4) * 4;
  return { head, u32, f32, offs, words, nWord: head, states: Object.fromEntries(a.states.map((s, i) => [s, i])), stateHeader: Math.ceil(a.states.length / 4) * 4 };
}

export function emitWGSL(a, { WG = 256, subgroups = false } = {}) {
  const X = context(a, 'wgsl'), O = { WG, subgroups }, L = wgslLayout(a), MX = a.maxModes, J = Math.ceil(MX / WG), RH = subgroups ? WG / 4 : WG, cs = a.components;
  const fields = [`ev: array<vec4<u32>, ${EV_MAX / 2}>`, `eva: array<vec4f, ${EV_MAX}>`, ...L.u32.map((n) => `${n}: u32`), ...L.f32.map((n) => `${n}: f32`), ...L.offs.map((n) => `${n}: u32`)];
  for (let i = fields.length - 2 + L.head; i < L.words; i++) fields.push(`pad${i}: u32`);
  const regs = [...Object.keys(a.perMode), 'F_'];
  const buf = { coef: 'md', state: 'st', index: 'ix' };
  const kind = Object.fromEntries(a.arrays.map((x) => [x.name, x.kind]));
  X.index = (n, k) => `${buf[kind[n]]}[Q.o_${n} + (${k})]`;
  const arrays = (code) => a.arrays.reduce((s, x) => reindex(s, x.name, (k) => X.index(x.name, k)), code);   // target code kept aside
  const ref = (n) => (n === 'ul' ? 'rg_F_[j]' : n === 'un' ? 'un_' : `rg_${n}[j]`);
  const loops = (body, where, names = X.names, tail = '') => {
    const br = a.parts.map((part, pi) => {
      const c = compile(body(part), { target: 'wgsl', names: { ...names, i: { type: 'i', mut: false } }, refs: X.refs, ref, index: X.index, raws: X.raws.map((r) => arrays(modeRefs(r, ref))), where: `${a.id} ${where} (${part})` });
      return `${pi ? 'else ' : ''}if (i < Q.e${pi}) {\n${c}${tail}\n}`;
    }).join(' ');
    return `for (var j = 0u; j < ${J}u; j++) {\n  let i = li + j*${WG}u;\n  if (i >= Q.M) { break; }\n  ${br}\n}`;
  };
  // sums: eight at a time through sum8 (a barrier even with none: it publishes workgroup writes)
  const reduce = (names) => {
    if (!names.length) return 'workgroupBarrier();';
    const out = [];
    for (let s = 0; s < names.length; s += 8) {
      const g = names.slice(s, s + 8), v = (o) => `vec4f(${[0, 1, 2, 3].map((k) => g[o + k] ?? '0.0').join(', ')})`;
      out.push(`{ let S_ = sum8(${v(0)}, ${v(4)}, li, sgi, sgs);\n${g.map((nm, k) => `${nm} = S_[${k >> 2}][${k & 3}];`).join(' ')} }`);
    }
    return out.join('\n');
  };
  const accs = (names) => names.map((n) => `var ${n} = 0.0;`).join(' ');
  const evCode = (e, acc) => {
    const names = { ...X.names, ...Object.fromEntries(e.args.map((x) => [x, { type: 'f', mut: false }])) }, w = `${a.id} event ${e.name}`;
    const one = (code) => compile(code, { target: 'wgsl', names, keep: true, raws: X.raws, index: X.index, where: w });
    return [one(e.list.map((x) => x.s ?? '').join('\n')), accs(acc), loops((part) => e.list.map((x) => partCode(x.mode, part, X)).filter(Boolean).join('\n'), `event ${e.name}`, names),
      acc.length ? reduce(acc) : '', one(e.list.map((x) => x.s2 ?? '').join('\n'))].join('\n');
  };
  // events: two slots a vec4 (sample, kind, sample, kind); all uniform, so their sums may barrier
  const events = `for (var k_ = 0u; k_ < ${EV_MAX}u; k_++) {
  let ek_ = Q.ev[k_ / 2u]; let at_ = select(ek_.x, ek_.z, (k_ & 1u) == 1u); let kind_ = select(ek_.y, ek_.w, (k_ & 1u) == 1u);
  if (at_ > t) { break; }
  if (at_ != t) { continue; }
  let A_ = Q.eva[k_];
` + a.events.map((e, ki) => {
    const acc = [...new Set(e.list.flatMap((x) => x.acc ?? []))];
    return `${ki ? 'else ' : ''}if (kind_ == ${ki}u) {
${e.args.map((x, j) => `let ${x} = A_[${j}];`).join(' ')}
${evCode(e, acc)}
}`;
  }).join('\n') + '\n}';
  const src = (n) => `${buf[a.perMode[n]]}[Q.o_${n} + i]`;
  const load = regs.map((n) => (n === 'F_' ? 'rg_F_[j] = 0.0;' : `rg_${n}[j] = ${src(n)};`)).join(' ');
  const zero = regs.map((n) => `rg_${n}[j] = 0.0;`).join(' ');
  const keep = Object.keys(a.perMode).filter((n) => a.perMode[n] === 'state');
  const a1 = accOf(cs, 'p1'), a2 = accOf(cs, 'p2'), a3 = accOf(cs, 'p3');
  return `${subgroups ? 'enable subgroups;\n' : ''}// assembly ${a.id} (src/parts)
struct Params { ${fields.join(', ')} };
@group(0) @binding(0) var<uniform> Q: Params;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> md: array<f32>;
@group(0) @binding(3) var<storage, read> ix: array<u32>;
@group(0) @binding(4) var<storage, read_write> tape: array<f32>;
var<workgroup> red: array<f32, ${8 * RH}>;
var<workgroup> ush: array<f32, ${MX}>;
${cs.flatMap((c) => c.workgroup ?? []).map((w) => `var<workgroup> ${w.name}: array<f32, ${w.n}>;`).join('\n')}
${sum8(subgroups, WG)}
fn step2(u: f32, up: f32, K1: f32, K2: f32, g: f32) -> f32 { return ((u + (u - up)) - K1*u) + K2*up + g; }

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) li: u32${subgroups ? ', @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32' : ''}) {
  ${subgroups ? '' : 'let sgi = 0u; let sgs = 1u;'}
  ${a.counts.map((n) => `let ${n} = Q.${n};`).join(' ')}
  ${a.params.map((n) => `let ${n} = Q.${n};`).join(' ')}
  ${a.states.map((n) => `var ${n} = st[${L.states[n]}];`).join(' ')}
  ${regs.map((n) => `var rg_${n}: array<f32, ${J}>;`).join(' ')}
  for (var j = 0u; j < ${J}u; j++) {
    let i = li + j*${WG}u;
    if (i < Q.M) { ${load} ush[i] = rg_u[j]; } else { ${zero} }
  }
  if (Q.n == 0xffffffffu) { st[0] = md[0] + f32(ix[0]); }   // never: keeps every binding in the layout, used or not
  ${target(cs, 'load', 'wgsl', O)}
  workgroupBarrier();
  for (var t = 0u; t < Q.n; t++) {
${events}
${accs(a1)}
${loops((p) => modeBody(a, 'p1', p, X), 'P1')}
${target(cs, 'x1', 'wgsl', O)}
${reduce(a1)}
${target(cs, 'after1', 'wgsl', O)}
${scalar(X, scalars(cs, 's1'), `${a.id} S1`)}
${accs(a2)}
${loops((p) => modeBody(a, 'p2', p, X), 'P2')}
${reduce(a2)}
${scalar(X, scalars(cs, 's2'), `${a.id} S2`)}
${accs(a3)}
${loops((p) => modeBody(a, 'p3', p, X), 'P3', X.names, '\nush[i] = un_;')}
${target(cs, 'x3', 'wgsl', O)}
${reduce(a3)}
${scalar(X, scalars(cs, 's3'), `${a.id} S3`)}
${scalar(X, a.out, `${a.id} out`)}
    if (li == 0u) { ${a.outputs.map((o, k) => `tape[${k ? `${k}u*Q.n + ` : ''}t] = out_${o};`).join(' ')} }
  }
  for (var j = 0u; j < ${J}u; j++) {
    let i = li + j*${WG}u;
    if (i < Q.M) { ${keep.map((n) => `st[Q.o_${n} + i] = rg_${n}[j];`).join(' ')} }
  }
  ${target(cs, 'store', 'wgsl', O)}
  if (li == 0u) { ${a.states.map((n) => `st[${L.states[n]}] = ${n};`).join(' ')} }
}
`;
}

/** A workgroup-wide sum of two vec4s; every thread gets it. Its barriers also publish workgroup writes before it. */
function sum8(sg, WG) {
  return sg ? `
fn sum8(a: vec4f, b: vec4f, li: u32, sgi: u32, sgs: u32) -> array<vec4f, 2> {
  let sa = subgroupAdd(a); let sb = subgroupAdd(b);
  if (sgi == 0u) { let o = 8u*(li / sgs); red[o] = sa.x; red[o + 1u] = sa.y; red[o + 2u] = sa.z; red[o + 3u] = sa.w; red[o + 4u] = sb.x; red[o + 5u] = sb.y; red[o + 6u] = sb.z; red[o + 7u] = sb.w; }
  workgroupBarrier();
  var ta = vec4f(0.0); var tb = vec4f(0.0);
  let ns = (${WG}u + sgs - 1u) / sgs;
  for (var s = 0u; s < ns; s++) { let o = 8u*s; ta += vec4f(red[o], red[o + 1u], red[o + 2u], red[o + 3u]); tb += vec4f(red[o + 4u], red[o + 5u], red[o + 6u], red[o + 7u]); }
  workgroupBarrier();
  return array<vec4f, 2>(ta, tb);
}` : `
fn sum8(a: vec4f, b: vec4f, li: u32, sgi: u32, sgs: u32) -> array<vec4f, 2> {
  for (var c = 0u; c < 4u; c++) { red[8u*li + c] = a[c]; red[8u*li + 4u + c] = b[c]; }
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) {
    if (li < s) { for (var c = 0u; c < 8u; c++) { red[8u*li + c] += red[8u*(li + s) + c]; } }
    workgroupBarrier();
  }
  let r = array<vec4f, 2>(vec4f(red[0], red[1], red[2], red[3]), vec4f(red[4], red[5], red[6], red[7]));
  workgroupBarrier();
  return r;
}`;
}

/* --------------------------- the host side: laying a model out --------------------------- */

/**
 * A model for an assembly: { counts: {name: n}, arrays: {name: typed array} (per-mode ones M long), params: {name:
 * value} (the model's own: the rest come per batch), init: {state: value} }.
 */

/** Where everything sits for the GPU, and the most any model needs (cap: the largest counts). */
export function gpuLayout(a, model, cap) {
  const L = wgslLayout(a), c = model.counts, off = {};
  const sizeOf = (x, cc) => x.size(cc);
  const md = [], ix = [];
  let nf = 0, ni = 0, ns = L.stateHeader;
  const perMode = Object.keys(a.perMode);
  for (const n of perMode.filter((n) => a.perMode[n] === 'coef')) { off[n] = nf; md.push([nf, model.arrays[n], c.M]); nf += c.M; }
  for (const x of a.arrays.filter((x) => x.kind === 'coef')) { off[x.name] = nf; md.push([nf, model.arrays[x.name], sizeOf(x, c)]); nf += sizeOf(x, c); }
  for (const x of a.arrays.filter((x) => x.kind === 'index')) { off[x.name] = ni; ix.push([ni, model.arrays[x.name], sizeOf(x, c)]); ni += sizeOf(x, c); }
  // the state: what is read back first (sized for the largest model, so its length never changes), then next
  const st = [];
  const capWords = (pred) => perMode.filter((n) => a.perMode[n] === 'state').length * cap.M + a.arrays.filter((x) => x.kind === 'state' && pred(x)).reduce((s, x) => s + x.size(cap), 0);
  for (const n of perMode.filter((n) => a.perMode[n] === 'state')) { off[n] = ns; st.push([ns, model.arrays[n], c.M]); ns += c.M; }
  for (const x of a.arrays.filter((x) => x.kind === 'state' && !x.next)) { off[x.name] = ns; st.push([ns, model.arrays[x.name], sizeOf(x, c)]); ns += sizeOf(x, c); }
  const read = Math.ceil((L.stateHeader + capWords((x) => !x.next)) / 12) * 12;   // read back as 3 NN
  ns = read;
  for (const x of a.arrays.filter((x) => x.kind === 'state' && x.next)) { off[x.name] = ns; st.push([ns, model.arrays[x.name], sizeOf(x, c)]); ns += sizeOf(x, c); }
  const capacity = {   // (at least the 4 words an empty buffer is given)
    st: read + a.arrays.filter((x) => x.kind === 'state' && x.next).reduce((s, x) => s + x.size(cap), 0),
    md: Math.max(4, perMode.filter((n) => a.perMode[n] === 'coef').length * cap.M + a.arrays.filter((x) => x.kind === 'coef').reduce((s, x) => s + x.size(cap), 0)),
    ix: Math.max(4, a.arrays.filter((x) => x.kind === 'index').reduce((s, x) => s + x.size(cap), 0)),
  };
  const floats = new Float32Array(Math.max(4, nf)), indices = new Uint32Array(Math.max(4, ni));
  for (const [o, v, n] of md) if (v) floats.set(v.subarray ? v.subarray(0, n) : v.slice(0, n), o);
  for (const [o, v, n] of ix) if (v) indices.set(v.subarray ? v.subarray(0, n) : v.slice(0, n), o);
  return { a, L, off, floats, indices, st, stateWords: Math.ceil(ns / 4) * 4, read, capacity, model };
}

/** A fresh GPU state for a laid-out model: the model's initial arrays and states. */
export function gpuState(lay) {
  const s = new Float32Array(lay.stateWords), m = lay.model;
  for (const [o, v, n] of lay.st) if (v) s.set(v.subarray ? v.subarray(0, n) : v.slice(0, n), o);
  for (const [k, v] of Object.entries(m.init ?? {})) s[lay.L.states[k]] = v;
  return s;
}

/**
 * A batch's events in slots: [{ name, at (sample), args: { name: value } }], at most EV_MAX, put in sample order
 * (same sample: as given). put(k, at, kind) and arg(k, j, v) write slot k.
 */
export function eventSlots(a, events, put, arg) {
  if (events.length > EV_MAX) throw new Error(`${a.id}: ${events.length} events in one batch, at most ${EV_MAX}`);
  const kinds = Object.fromEntries(a.events.map((e, i) => [e.name, i]));
  const sorted = events.map((e, i) => [e, i]).sort((x, y) => x[0].at - y[0].at || x[1] - y[1]).map(([e]) => e);
  for (let k = 0; k < EV_MAX; k++) {
    const e = sorted[k];
    if (!e) { put(k, 0xffffffff, 0); continue; }
    const kind = kinds[e.name];
    if (kind === undefined) throw new Error(`${a.id}: no event ${e.name}`);
    put(k, e.at, kind);
    a.events[kind].args.forEach((x, j) => arg(k, j, e.args?.[x] ?? 0));
  }
}

/** The GPU parameter block for one batch: n samples, params (the model's, then these), events. */
export function gpuParams(lay, n, params = {}, events = []) {
  const { L, a, model } = lay, buf = new ArrayBuffer(L.words * 4), u = new Uint32Array(buf), f = new Float32Array(buf);
  eventSlots(a, events, (k, at, kind) => { u[2 * k] = at; u[2 * k + 1] = kind; }, (k, j, v) => { f[2 * EV_MAX + 4 * k + j] = v; });
  const U = { n, ...model.counts }, o = L.head;
  L.u32.forEach((k, i) => { u[o + i] = U[k] ?? 0; });
  const P = { ...model.params, ...params };
  L.f32.forEach((k, i) => { f[o + L.u32.length + i] = P[k] ?? 0; });
  L.offs.forEach((k, i) => { u[o + L.u32.length + L.f32.length + i] = lay.off[k.slice(2)]; });
  return buf;
}
