/**
 * Programs: the instruments made of modes, each a whole step written as one piece in the neutral language
 * (src/lang/neutral.js), and compiled to C. The drums with two heads (src/drums/step.js), the bass and guitar
 * (src/strings/step.js) and the piano (src/piano/step.js) are. They play on the CPU alone: a step's modes are too few, and
 * wait on each other too often, for a GPU to gain on one thread.
 *
 *   program({ id, counts, params, states, arrays, outputs, events, c, before, step, after, maxModes })
 *     counts    [names]: whole numbers                 params    { name: 'f' | 'd' }, or [names] (all 'f'): fixed for a run
 *     states    as params: kept from run to run
 *     arrays    { name: 'f' | 'd' | 'i' | 'state f' | 'state d' }: the model's; only a state one may change
 *     outputs   [names]: the step sets out_<name>
 *     before    code run once at a run's start: what it declares lasts through the run
 *     step      code run every sample, t
 *     after     code run once at its end
 *
 * It becomes the C function id_run, and works on a block of numbers. There are two kinds of block:
 *
 *   Its host's (the piano: runtime/src/piano.cpp). A struct of the counts, params, states, a pointer to each array and to n floats
 *   for each output (cBlock). The host owns the arrays, and may change any of them between runs.
 *
 *   The runtime's own (the drums, the strings: runtime/include/resonant/program.hpp). Here an array says its size too, a count or a count and
 *   a number ('f M', 'i NC+1'), everything is a float or an index, and the runtime lays it all out in one run of words (cLayout), to
 *   be read and set by name. Only such a program may have these:
 *     events    { name: { args: [names, at most 4], code } }: what happens at a sample within a run (a stroke, a pluck), before
 *               that sample's step; up to EV_MAX a run
 *     maxModes  the most modes (M) a model may have
 *
 *   c         { name: { helpers, code } }: C, for what the language cannot say well: `call name;` in the step puts it there, where it
 *             sees every name the step does. The snare's wires are the only one.
 */
import { compile } from './neutral.js';

export const EV_MAX = 16;       // events a run, sorted by sample (same sample: in order)
export const OUT_MAX = 4096;    // samples a run, at most

function parse(name, t, id) {
  const m = /^(state )?([fdi])(?: (\w+?)(?:\+(\d+))?)?$/.exec(t);
  if (!m) throw new Error(`${id}: array ${name}: '${t}'`);
  return { name, state: !!m[1], t: m[2], size: m[3] ? { count: m[3], add: +(m[4] ?? 0) } : null };
}
const typed = (x = {}) => (Array.isArray(x) ? x.map((n) => [n, 'f']) : Object.entries(x));

export function program(def) {
  const id = def.id, arrays = Object.entries(def.arrays).map(([name, t]) => parse(name, t, id));
  const p = { before: '', after: '', c: {}, maxModes: 0, ...def, params: typed(def.params), states: typed(def.states), arrays,
    events: Object.entries(def.events ?? {}).map(([name, e]) => ({ name, args: e.args ?? [], code: e.code })), own: arrays.some((a) => a.size) };
  const names = [...p.counts, ...[...p.params, ...p.states].map(([n]) => n), ...arrays.map((a) => a.name)];
  const twice = names.find((n, i) => names.indexOf(n) !== i);
  if (twice) throw new Error(`${id}: ${twice} is declared twice`);
  if (p.own) {
    for (const a of arrays) if (!a.size || !p.counts.includes(a.size.count)) throw new Error(`${id}: array ${a.name} needs a size, a count of ${id}'s`);
    for (const [n, t] of [...p.params, ...p.states, ...arrays.map((a) => [a.name, a.t])]) if (t === 'd') throw new Error(`${id}: ${n}: the runtime's own block holds no precise numbers`);
  } else if (p.events.length) throw new Error(`${id}: events need the runtime's own block (arrays with sizes)`);
  for (const e of p.events) if (e.args.length > 4) throw new Error(`${id}: event ${e.name} has more than 4 arguments`);
  return p;
}

/** The code of a program, compiled: { before, step, after, events }. */
function code(p) {
  const names = { t: { type: 'i', mut: false }, n: { type: 'i', mut: false } };
  for (const c of p.counts) names[c] = { type: 'i', mut: false };
  for (const [c, t] of p.params) names[c] = { type: t, mut: false };
  for (const [c, t] of p.states) names[c] = t;
  for (const a of p.arrays) names[a.name] = { type: `${a.t}[]`, mut: a.state, model: true };
  const pieces = Object.fromEntries(Object.entries(p.c).map(([k, x]) => [k, x.code]));
  const one = (part, more) => compile(p[part], { names, pieces, where: `${p.id} ${part}`, ...more });
  const before = one('before', { keep: true });
  const events = p.events.map((e) => compile(e.code, { names: { ...names, ...Object.fromEntries(e.args.map((x) => [x, { type: 'f', mut: false }])) }, where: `${p.id} event ${e.name}` }));
  for (const o of p.outputs) names[`out_${o}`] = 'f';
  return { before, events, step: one('step', { names: { ...names } }), after: one('after', { names: { ...names } }) };
}

/* --------------------------- C --------------------------- */

const C = { f: 'float', d: 'double', i: 'unsigned' };
const helpers = (p) => Object.values(p.c).map((x) => x.helpers ?? '').join('');
/** A run's loop, and what is around it; out(o): where output o's sample goes. */
const body = (p, x, out, events = '') => `${x.before}
  for (unsigned t = 0; t < n; t++) {
${events}
${p.outputs.map((o) => `float out_${o} = 0;`).join(' ')}
${x.step}
${p.outputs.map((o) => `${out(o)}[t] = out_${o};`).join(' ')}
  }
${x.after}`;

export const emitProgramC = (p) => `
/* ===== program ${p.id} ===== */
${helpers(p)}${(p.own ? emitOwn : emitHosts)(p, code(p))}`;

/* ---- a block of its host's ---- */

/** The block's struct, for C and C++. */
export const cBlock = (p) => `typedef struct {
  unsigned ${p.counts.join(', ')};
  ${[...p.params, ...p.states].map(([n, t]) => `${C[t]} ${n};`).join(' ')}
  ${p.arrays.map((a) => `${a.state ? '' : 'const '}${C[a.t]} *${a.name};`).join(' ')}
  ${p.outputs.map((o) => `float *out_${o};`).join(' ')}
} ${p.id}_block;
`;

const emitHosts = (p, x) => `${cBlock(p)}/* (the arrays are parameters because clang heeds restrict only there) */
static __attribute__((noinline)) void ${p.id}_steps(${p.id}_block *D, unsigned n, ${p.arrays.map((a) => `${a.state ? '' : 'const '}${C[a.t]} *__restrict ${a.name}`).join(', ')}) {
  ${p.counts.map((c) => `const unsigned ${c} = D->${c};`).join(' ')}
  ${p.params.map(([c, t]) => `const ${C[t]} ${c} = D->${c};`).join(' ')}
  ${p.states.map(([c, t]) => `${C[t]} ${c} = D->${c};`).join(' ')}
${body(p, x, (o) => `D->out_${o}`)}
  ${p.states.map(([c]) => `D->${c} = ${c};`).join(' ')}
}
EXPORT void ${p.id}_run(${p.id}_block *D, unsigned n) { ${p.id}_steps(D, n, ${p.arrays.map((a) => `D->${a.name}`).join(', ')}); }
`;

/** The blocks and functions of the programs whose hosts own them, for the C++ runtime (dist/kit_programs.h). */
export const programsHeader = (list) => `/* generated by build/kit-data.js from src/lang/program.js: do not edit */
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
${list.map((p) => `${cBlock(p)}void ${p.id}_run(${p.id}_block *D, unsigned n);`).join('\n')}
#ifdef __cplusplus
}
#endif
`;

/* ---- a block of the runtime's own ---- */

/**
 * Where everything is in it, in 32-bit words: the events' samples and kinds (u32), then their arguments, 4 each (f32); the counts
 * (u32), params and states (f32); each array's offset (u32, words from the block's start); then the arrays, the outputs last
 * (out_<name>, OUT_MAX floats each). runtime/src/program.cpp does the same.
 */
export function cLayout(p) {
  const words = { ev: 0, eva: 2 * EV_MAX }; let w = 6 * EV_MAX;
  for (const n of [...p.counts, ...[...p.params, ...p.states].map(([s]) => s)]) words[n] = w++;
  const arrays = [...p.arrays.map((a) => a.name), ...p.outputs.map((o) => `out_${o}`)];
  for (const n of arrays) words[`o_${n}`] = w++;
  return { words, header: (w + 3) & ~3, arrays };
}

function emitOwn(p, x) {
  const W = cLayout(p).words;
  const events = !p.events.length ? '' : `for (unsigned k_ = 0; k_ < ${EV_MAX} && ev_[2*k_] <= t; k_++) {
  if (ev_[2*k_] != t) continue;
  const unsigned kind_ = ev_[2*k_ + 1]; const float *A_ = eva_ + 4*k_; (void)A_;
${p.events.map((e, k) => `if (kind_ == ${k}) {\n${e.args.map((a, j) => `const float ${a} = A_[${j}];`).join(' ')}\n${x.events[k]}\n}`).join(' else ')}
}`;
  return `EXPORT void ${p.id}_run(unsigned *H, unsigned n) {
  float *Hf = (float *)H;
  const unsigned *ev_ = H + ${W.ev}; const float *eva_ = Hf + ${W.eva}; (void)ev_; (void)eva_;
  ${p.counts.map((c) => `const unsigned ${c} = H[${W[c]}]; (void)${c};`).join(' ')}
  ${p.params.map(([c]) => `const float ${c} = Hf[${W[c]}];`).join(' ')}
  ${p.states.map(([c]) => `float ${c} = Hf[${W[c]}];`).join(' ')}
  ${p.arrays.map((a) => `${a.state ? '' : 'const '}${C[a.t]} *__restrict ${a.name} = ${a.t === 'i' ? 'H' : 'Hf'} + H[${W[`o_${a.name}`]}];`).join('\n  ')}
  ${p.outputs.map((o) => `float *out_${o}_ = Hf + H[${W[`o_out_${o}`]}];`).join(' ')}
${body(p, x, (o) => `out_${o}_`, events)}
  ${p.states.map(([c]) => `Hf[${W[c]}] = ${c};`).join(' ')}
}
`;
}

/** C the programs share: a mode's step, the least and the most of two, x^p for x > 0 without libm. */
export const PROGRAM_C = `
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
