/**
 * An instrument's geometry, written once in the instrument language (src/lang/lang.js) and run by both runtimes:
 * the outline (which cells are inside) and the per-cell fields, as functions of the cell's place x, y in
 * instrument radii (y down). They run when a grid is built, in double precision: in JavaScript (geometryOf, for
 * src/engine/grid.js) and in the C++ runtime (cppGeometry, compiled in through build/kit-data.js).
 *
 * spec.geometry = {
 *   helpers: [{ name, args, body }],   functions of floats the bodies below may call (not each other)
 *   mask: body | { variant: body },    ends in `return <inside?>;` (variants: by ui.shape, the first by default)
 *   fields: { name: body | { variant: body } },   one per spec.fields, each ending in `return <value>;` (by the same
 *                                      variants as the mask)
 * }
 * The mask's and the fields' bodies read the instrument's physical values too (spec.physics: src/lang/own.js).
 */
import { parse, emit } from './lang.js';
import { ownNames, ownValues } from './own.js';

/** A number as a float literal of the language (2 -> '2.0'). */
export const lit = (v) => { const s = String(v); return /[.eE]/.test(s) ? s : `${s}.0`; };

/**
 * A fixed pseudo-random number in [0, 1) for a place (in radii): the language's spot(x, y). The C++ runtime has
 * the same (runtime/include/resonant/geometry.hpp).
 */
export function spot(x, y) {
  let h = Math.imul(Math.round(x * 4096) | 0, 73856093) ^ Math.imul(Math.round(y * 4096) | 0, 19349663);
  h = Math.imul(h ^ (h >>> 16), 0x45d9f3b); h = Math.imul(h ^ (h >>> 16), 0x45d9f3b); h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

/**
 * The language's hypot(x, y): sqrt(x*x + y*y), whose every step IEEE rounds exactly, so it is the same to the bit
 * in every JavaScript engine and C library (Math.hypot and std::hypot are not: they differ in the last bit, and a
 * cell exactly on an outline, 45² + 24² = 51², fell inside in one and outside in the other).
 */
export const hypot = (x, y) => Math.sqrt(x * x + y * y);

const variantsOf = (mask) => (typeof mask === 'string' ? { default: mask } : mask);

/** Parse and check an instrument's geometry: { helpers, masks: {variant: ast}, fields: {name: ast} }. */
export function compileGeometry(spec) {
  const g = spec.geometry, where = (w) => `${spec.name} ${w}`;
  if (!g) throw new Error(`${spec.name}: no geometry`);
  const missing = spec.fields.filter((f) => !(f in (g.fields ?? {})));
  if (missing.length) throw new Error(`${spec.name}: no geometry for field ${missing.join(', ')}`);
  const base = { params: [], fields: [], carries: [], geometry: true, mode: 'helper' };
  const helpers = (g.helpers ?? []).map((h) => ({ ...h, ast: parse(h.body, { ...base, helpers: {}, args: h.args, where: where(`geometry helper ${h.name}`) }) }));
  const known = Object.fromEntries(helpers.map((h) => [h.name, h.args.length]));
  const body = (src, w) => parse(src, { ...base, helpers: known, args: ['x', 'y', ...ownNames(spec)], where: where(w) });
  return {
    helpers,
    masks: Object.fromEntries(Object.entries(variantsOf(g.mask)).map(([v, src]) => [v, body(src, `mask ${v}`)])),
    fields: Object.fromEntries(spec.fields.map((f) => {
      const vs = variantsOf(g.fields[f]);
      if (!vs.default && Object.keys(vs).join() !== Object.keys(variantsOf(g.mask)).join()) throw new Error(`${spec.name}: field ${f} must have the mask's variants`);
      return [f, Object.fromEntries(Object.entries(vs).map(([v, src]) => [v, body(src, `field ${f}${v === 'default' ? '' : ` ${v}`}`)]))];
    })),
  };
}

/** The body of a JavaScript function (of spot, hypot) that returns { masks: {variant: fn}, fields: {name: fn} }. */
export function jsSource(spec) {
  const c = compileGeometry(spec), place = ['x', 'y', ...ownNames(spec)];
  const fn = (args, ast) => `function (${args.join(', ')}) {\n${emit(ast, 'js', { helperPrefix: 'h_', indent: '  ' })}\n}`;
  return `${c.helpers.map((h) => `const h_${h.name} = ${fn(h.args, h.ast)};`).join('\n')}
return {
  masks: { ${Object.entries(c.masks).map(([v, a]) => `${JSON.stringify(v)}: ${fn(place, a)}`).join(',\n')} },
  fields: { ${Object.entries(c.fields).map(([f, vs]) => `${JSON.stringify(f)}: { ${Object.entries(vs).map(([v, a]) => `${JSON.stringify(v)}: ${fn(place, a)}`).join(',\n')} }`).join(',\n')} },
};`;
}

/**
 * The page's bundles get every instrument's jsSource from the build (build/build.js defines
 * globalThis.__RESONANT_GEOMETRY__ as { id: source }, and __RESONANT_GEOMETRY_BUILT__ as true, which esbuild folds),
 * so they don't carry the language's compiler; elsewhere it compiles on first use.
 */
const sourceOf = (spec) => (globalThis.__RESONANT_GEOMETRY_BUILT__ ? globalThis.__RESONANT_GEOMETRY__[spec.id] : jsSource(spec));

const cache = new WeakMap();
/**
 * The geometry as JavaScript functions: { mask(x, y, ui) -> inside?, fields: { name(x, y, ui) -> value } }.
 * Compiled once per spec.
 */
export function geometryOf(spec) {
  if (cache.has(spec)) return cache.get(spec);
  const made = new Function('spot', 'hypot', sourceOf(spec))(spot, hypot);
  const first = Object.keys(made.masks)[0];
  const pick = (vs) => (x, y, ui = {}) => (vs[ui.shape] ?? vs[first] ?? vs.default)(x, y, ...ownValues(spec, ui));
  const out = { mask: pick(made.masks), fields: Object.fromEntries(Object.entries(made.fields).map(([f, vs]) => [f, pick(vs)])), variants: Object.keys(made.masks) };
  cache.set(spec, out);
  return out;
}

/** C identifiers for an instrument's geometry functions. */
export const cppName = (spec, kind, name, variant = 'default') => `geo_${spec.id}_${kind}_${name}${variant === 'default' ? '' : `_${variant}`}`;

/** The geometry of every instrument as C++ functions (double (*)(double x, double y, const double *own)), for the runtime. */
export function cppGeometry(specs) {
  return specs.map((spec) => {
    const c = compileGeometry(spec), pre = `geo_${spec.id}_h_`;
    const place = (name, ast) => `static double ${name}([[maybe_unused]] double x, [[maybe_unused]] double y, [[maybe_unused]] const double *own) {\n${ownNames(spec).map((n, i) => `  [[maybe_unused]] const double ${n} = own[${i}];\n`).join('')}${emit(ast, 'cpp', { helperPrefix: pre, indent: '  ' })}\n}`;
    const fn = (name, args, ast) => `static double ${name}(${args.map((a) => `[[maybe_unused]] double ${a}`).join(', ')}) {\n${emit(ast, 'cpp', { helperPrefix: pre, indent: '  ' })}\n}`;
    return [
      `/* ${spec.name} */`,
      ...c.helpers.map((h) => fn(pre + h.name, h.args, h.ast)),
      ...Object.entries(c.masks).map(([v, a]) => place(cppName(spec, 'mask', v), a)),
      ...Object.entries(c.fields).flatMap(([f, vs]) => Object.entries(vs).map(([v, a]) => place(cppName(spec, 'field', f, v), a))),
    ].join('\n');
  }).join('\n\n');
}
