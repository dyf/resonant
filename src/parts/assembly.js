/**
 * Assemblies: instruments made of modal parts joined by components, compiled to C (they play on the CPU alone: a step's
 * modes are too few, and wait on each other too often, for a GPU to gain on one thread).
 *
 *   parts       named ranges of one list of modes (a batter head, a resonant head; a string each). Every
 *               mode advances with its own exact frequency and decay: u' = 2u - up - K1 u + K2 up + UDH f (K1 =
 *               2 - 2R cos wh, K2 = 1 - R^2, both small: kept apart from the 2 and the 1 so float32 keeps the pitch).
 *   components  what joins the parts and feeds them (src/parts/components.js): tension modulation, the air in a
 *               shell, the room, a beater or stick in contact, mics. Each brings state, parameters, arrays and
 *               code for the phases of a step, in a small neutral language (below); the few things that need their
 *               own shape (a sparse matrix product) bring C.
 *
 * One step (one sample), in phases, with sums over the modes between them:
 *   events  a stroke, a release, a pluck: at their sample within the batch, up to EV_MAX a batch
 *   P1      per mode: contributions to sums (tension measures, volume velocities); then extras (x1)
 *   S1      scalars on those sums (the room, the tension modulation's coefficients)
 *   P2      per mode: the explicit update ul with every explicit force; sums for the implicit solves; extras (x2)
 *   S2      implicit solves (a contact's Newton iteration, the tension modulation's scalar)
 *   P3      per mode: the final value ul + implicit forces; sums of the new state (mics); extras (x3)
 *   S3      outputs (out_<name> for each of the assembly's outputs)
 *
 * The neutral language (parsed, checked and written as C by src/lang/neutral.js): `let x = e;` `var x = e;` `x = e;` `x += e;` (-=, *=), `if (c) { } else { }`, `repeat (N) {
 * ... break; }`; expressions with + - * / < > <= >=
 * == != && || ( ); floats written with a dot (1.0); sqrt abs max min pow floor, f(x) (to float), idx(x) (to an
 * index). Per-mode code reads and writes this mode's values as @NAME (u, up, K1, ...; @F: the force x1 has gathered on it;
 * @ul, @un: its explicit and
 * final new values) and any declared array as NAME[k]. Names must be declared: an assembly's counts, params,
 * states, arrays, sums and outputs, an event's arguments, and what earlier phases of the step declared at their
 * top level; whole numbers are indices, and mixing them with floats needs f(x) or idx(x). (It has loops too, for steps
 * that don't fit these phases: program.js.)
 */
import { compile } from '../lang/neutral.js';

/* --------------------------- assembling --------------------------- */

const MMAX = 2048;              // the most modes a model may have, unless its assembly says
export const EV_MAX = 16;       // events a batch, sorted by sample (same sample: in order)

/**
 * An assembly: def = { id, parts: [names], components: [component or (assembly) => component], outputs: [names],
 * out: neutral S3 code setting out_<name> }. A component (all fields optional):
 *   params     f32 parameters, set per batch          states   f32 scalars kept from batch to batch
 *   counts     u32 sizes (the model's)                perMode  { NAME: 'coef' | 'state' }: a value per mode
 *   arrays     [{ name, kind: 'coef' | 'state' | 'index', size: (counts) => n }]
 *   forces     [{ name, weight, part }]: implicit point forces (F on the modes through weight), for the others to see
 *   p1, p2, p3 { acc: [sums], mode: { part | '*': code }, force: { part | '*': expr } (p2: explicit; p3: implicit) }
 *   x1, x2, x3 C after P1's, P2's and P3's mode loops: x1 may add forces on the modes (F_), x2 to their explicit update (F_ too)
 *   s1, s2, s3 neutral scalar code
 *   events     { name: { args: [names, at most 4], s: code, acc: [sums], mode: { part: code }, s2: code } }
 *   p3.post    { part: code }: per mode, after the implicit forces, may change un_ (an implicit damping)
 *   helpers    C before the assembly's own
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
  return a;
}

/** A component's entry for a part ('*': every part), as neutral code. */
const partCode = (entry, part) => (entry ? [entry['*'], entry[part]].filter(Boolean).join('\n') : '');
const accOf = (comps, ph) => [...new Set(comps.flatMap((c) => c[ph]?.acc ?? []))];
const joined = (comps, ph) => comps.map((c) => c[ph]).filter(Boolean).join('\n');

/** The per-mode body of a phase for one part, in neutral code with @refs. */
function modeBody(a, phase, part) {
  const cs = a.components, own = (ph) => cs.map((c) => partCode(c[ph]?.mode, part)).filter(Boolean).map((x) => `{\n${x}\n}`).join('\n');
  if (phase === 'p1') return own('p1');
  if (phase === 'p2') {
    const f = cs.map((c) => partCode(c.p2?.force, part)).filter(Boolean);
    return `var f_ = ${f.length ? f.join(' + ') : '0.0'};\nlet ul_ = step2(@u, @up, @K1, @K2, @UDH*f_);\n@ul = ul_;\n${own('p2')}`;
  }
  if (phase === 'p3') {
    const f = cs.map((c) => partCode(c.p3?.force, part)).filter(Boolean);
    const post = cs.map((c) => partCode(c.p3?.post, part)).filter(Boolean).map((x) => `{\n${x}\n}`).join('\n');
    return `var un_ = @ul${f.length ? ' + ' + f.join(' + ') : ''};\n${post}\n${own('p3')}\n@up = @u; @u = un_;`;
  }
  throw new Error(phase);
}

/**
 * What an assembly's neutral code may name (src/lang/neutral.js): the counts and the sample t (indices), params
 * (fixed), states and every phase's sums (floats), the arrays, the outputs.
 */
function context(a) {
  const names = { t: { type: 'i', mut: false } };
  for (const n of a.counts) names[n] = { type: 'i', mut: false };
  for (const n of a.params) names[n] = { type: 'f', mut: false };
  for (const n of a.states) names[n] = 'f';
  for (const x of a.arrays) names[x.name] = x.kind === 'index' ? 'i[]' : 'f[]';
  for (const o of a.outputs) names[`out_${o}`] = 'f';
  for (const ph of ['p1', 'p2', 'p3']) for (const n of accOf(a.components, ph)) names[n] = 'f';
  for (const e of a.events) for (const x of e.list) for (const n of x.acc ?? []) names[n] = 'f';
  return { names, refs: [...Object.keys(a.perMode), 'F', 'ul', 'un'] };
}
/** Neutral code at the step's top level: its declarations stay for what follows. */
const scalar = (X, code, where) => compile(code, { target: 'c', names: X.names, keep: true, where });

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
  const X = context(a), L = cLayout(a), W = L.words, cs = a.components;
  const decl = [
    ...a.counts.map((n) => `const unsigned ${n} = H[${W[n]}];`),
    `const unsigned *ev_ = H + ${W.ev}; const float *eva_ = Hf + ${W.eva};`,
    ...a.params.map((n) => `const float ${n} = Hf[${W[n]}];`),
    ...a.states.map((n) => `float ${n} = Hf[${W[n]}];`),
    ...[...Object.keys(a.perMode), 'F_'].map((n) => `float *__restrict ${n} = base + H[${W[`o_${n}`]}];`),
    ...a.arrays.map((x) => (x.kind === 'index' ? `const unsigned *__restrict ${x.name} = H + H[${W[`o_${x.name}`]}];` : x.kind === 'coef' ? `const float *__restrict ${x.name} = base + H[${W[`o_${x.name}`]}];` : `float *__restrict ${x.name} = base + H[${W[`o_${x.name}`]}];`)),
    ...a.outputs.map((o) => `float *out_${o}_ = base + H[${W[`o_out_${o}`]}];`),
  ];
  const ref = (n) => (n === 'ul' || n === 'F' ? 'F_[i]' : n === 'un' ? 'un_' : `${n}[i]`);
  // per mode, a loop over each part's modes; names: what the code around it has declared
  const loops = (body, where, names = X.names) => a.parts.map((part, pi) => {
    const code = body(part);
    if (!code.trim()) return '';
    const c = compile(code, { target: 'c', names: { ...names, i: { type: 'i', mut: false } }, refs: X.refs, ref, where: `${a.id} ${where} (${part})` });
    return `for (unsigned i = ${pi ? `e${pi - 1}` : '0'}; i < e${pi}; i++) {\n${c}\n}`;
  }).join('\n');
  const accs = (names) => names.map((n) => `float ${n} = 0;`).join(' ');
  // an event's code, in its own scope: its arguments, what its s declares (for its loop and s2)
  const evCode = (e, acc) => {
    const names = { ...X.names, ...Object.fromEntries(e.args.map((x) => [x, { type: 'f', mut: false }])) }, w = `${a.id} event ${e.name}`;
    const one = (code, where) => compile(code, { target: 'c', names, keep: true, where });
    return [one(e.list.map((x) => x.s ?? '').join('\n'), w), accs(acc), loops((part) => e.list.map((x) => partCode(x.mode, part)).filter(Boolean).join('\n'), `event ${e.name}`, names),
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
${cs.map((c) => c.helpers ?? '').join('')}EXPORT void ${a.id}_run(unsigned *H, unsigned n) {
  float *Hf = (float *)H, *base = (float *)H;
  ${decl.join('\n  ')}
  ${decl.map((d) => `(void)${/(\w+) =/.exec(d)[1]};`).join(' ')}   /* not every step uses everything */
  for (unsigned t = 0; t < n; t++) {
${events}
${accs(accOf(cs, 'p1'))}
${loops((p) => modeBody(a, 'p1', p), 'P1')}
${joined(cs, 'x1')}
${scalar(X, joined(cs, 's1'), `${a.id} S1`)}
${accs(accOf(cs, 'p2'))}
${loops((p) => modeBody(a, 'p2', p), 'P2')}
${joined(cs, 'x2')}
${scalar(X, joined(cs, 's2'), `${a.id} S2`)}
${accs(accOf(cs, 'p3'))}
${loops((p) => modeBody(a, 'p3', p) + '\n@ul = 0.0;', 'P3')}
${joined(cs, 'x3')}
${scalar(X, joined(cs, 's3'), `${a.id} S3`)}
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
static inline __attribute__((unused)) double pa_maxd(double a, double b) { return a > b ? a : b; }
static inline __attribute__((unused)) double pa_mind(double a, double b) { return a < b ? a : b; }
static inline __attribute__((unused)) unsigned pa_maxi(unsigned a, unsigned b) { return a > b ? a : b; }
static inline __attribute__((unused)) unsigned pa_mini(unsigned a, unsigned b) { return a < b ? a : b; }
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
