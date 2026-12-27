/**
 * An instrument's controls turned into physics, written once in the instrument language (src/lang/lang.js) and
 * run by both runtimes: the step count (simulation steps per sample) and the parameters, as functions of the
 * controls and the rate. In double precision, with the portable exp, sin, cos and pow (src/engine/math.js), so the
 * page and the C++ engine get the same parameters to the bit: in JavaScript (controlOf, behind each spec's steps
 * and setParams) and in the C++ runtime (cppControl, compiled in through build/kit-data.js).
 *
 * spec.control = {
 *   inputs: { name: default },   the controls (ui.name) the bodies read, in order; a missing or null one takes
 *                                its default (null: the control's own default, spec.controls). A choice whose values
 *                                are words reads as its option's place in the list (0, 1, ...)
 *   steps: body,                 of the inputs, fs and R; ends in `return <steps>;` (rounded to a whole number)
 *   params: body,                of the inputs, fs, K and R; assigns every one of spec.params and extra once:
 *                                `$c2 = c * c;`
 *   (the bodies read the instrument's physical values too, spec.physics: src/lang/own.js)
 *   extra: [name],               more outputs, for the page only (the drum's wave speed, for its pitch)
 * }
 */
import { parse, emit } from './lang.js';
import { ownNames, ownValues } from './own.js';
import { exp, sin, cos, pow } from '../engine/math.js';

/** A setting as the number the physics reads: a choice's word is its option's place in the list. */
const numberOf = (spec, n, v) => {
  if (typeof v !== 'string') return v;
  const i = (spec.controls?.find((x) => x.id === n)?.options ?? []).findIndex(([w]) => w === v);
  return i < 0 ? undefined : i;
};

/** The inputs' defaults, in order: [[name, value]]. */
export function controlInputs(spec) {
  const c = spec.control;
  return Object.entries(c.inputs).map(([n, d]) => {
    const v = numberOf(spec, n, d ?? spec.controls?.find((x) => x.id === n)?.def);
    if (typeof v !== 'number') throw new Error(`${spec.name}: control input ${n} has no default`);
    return [n, v];
  });
}

/** The outputs in order: the parameters, then the extras. */
export const controlOutputs = (spec) => [...spec.params, ...(spec.control.extra ?? [])];

/** Parse and check an instrument's control bodies: { inputs, outputs, steps: ast, params: ast }. */
export function compileControl(spec) {
  const c = spec.control, where = (w) => `${spec.name} ${w}`;
  if (!c) throw new Error(`${spec.name}: no control`);
  const inputs = [...controlInputs(spec).map(([n]) => n), ...ownNames(spec)], outputs = controlOutputs(spec);
  for (const n of inputs) if (['fs', 'K', 'R'].includes(n)) throw new Error(`${spec.name}: an input may not be called ${n}`);
  const base = { params: [], fields: [], carries: [], helpers: {}, control: true };
  return {
    inputs, outputs,
    steps: parse(c.steps, { ...base, mode: 'helper', args: [...inputs, 'fs', 'R'], where: where('steps') }),
    params: parse(c.params, { ...base, mode: 'output', outputs, args: [...inputs, 'fs', 'K', 'R'], where: where('params') }),
  };
}

/** The body of a JavaScript function (of exp, sin, cos, pow) that returns { steps(in, fs, R), params(in, fs, K, R) }. */
export function jsSource(spec) {
  const c = compileControl(spec), unpack = c.inputs.map((n, i) => `const ${n} = I[${i}];`).join(' ');
  const body = (ast, extra = {}) => emit(ast, 'js', { control: true, indent: '  ', ...extra });
  return `return {
steps(I, fs, R) {
  ${unpack}
${body(c.steps)}
},
params(I, fs, K, R) {
  ${unpack}
  const P = {};
${body(c.params, { output: (n) => `P.${n}` })}
  return P;
},
};`;
}

/** See src/lang/geometry.js: the page's bundles get the source precompiled (__RESONANT_CONTROL__). */
const sourceOf = (spec) => (globalThis.__RESONANT_CONTROL_BUILT__ ? globalThis.__RESONANT_CONTROL__[spec.id] : jsSource(spec));

const cache = new WeakMap();
/**
 * The controls as JavaScript: { steps(ui, fs, R) -> whole number, setParams(ui, fs, K, R) -> { name: value } }.
 * Compiled once per spec.
 */
export function controlOf(spec) {
  if (cache.has(spec)) return cache.get(spec);
  const made = new Function('exp', 'sin', 'cos', 'pow', sourceOf(spec))(exp, sin, cos, pow);
  const defaults = controlInputs(spec);
  const inputs = (ui) => [...defaults.map(([n, d]) => numberOf(spec, n, ui?.[n]) ?? d), ...ownValues(spec, ui)];
  const out = {
    steps: (ui, fs, R) => made.steps(inputs(ui), fs, R),
    setParams: (ui, fs, K, R) => made.params(inputs(ui), fs, K, R),
  };
  cache.set(spec, out);
  return out;
}

/** C identifiers for an instrument's control functions. */
export const cppControlName = (spec, kind) => `ctl_${spec.id}_${kind}`;

/**
 * Every instrument's controls as C++ functions, for the runtime:
 *   double steps(const double *in, double fs, double R)
 *   void params(const double *in, double fs, double K, double R, double *out)   out: the outputs in order
 */
export function cppControl(specs) {
  return specs.map((spec) => {
    const c = compileControl(spec), at = new Map(c.outputs.map((n, i) => [n, i]));
    const unpack = c.inputs.map((n, i) => `  [[maybe_unused]] const double ${n} = in[${i}];`).join('\n');
    const body = (ast, extra = {}) => emit(ast, 'cpp', { control: true, indent: '  ', ...extra });
    return `/* ${spec.name} */
static double ${cppControlName(spec, 'steps')}(const double *in, [[maybe_unused]] double fs, [[maybe_unused]] double R) {
${unpack}
${body(c.steps)}
}
static void ${cppControlName(spec, 'params')}(const double *in, [[maybe_unused]] double fs, [[maybe_unused]] double K, [[maybe_unused]] double R, double *out) {
${unpack}
${body(c.params, { output: (n) => `out[${at.get(n)}]` })}
}`;
  }).join('\n\n');
}
