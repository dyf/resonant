/**
 * Laws: the physics round the plates that both of the grids' kernels, the C and the GPU's WGSL, work out the same way.
 * Each is written once, in the instrument language (src/lang/lang.js), and put into both where it is needed; what is round
 * it is where each kernel keeps its numbers. Here: the pedal's rod, a push on the plate, the finger, and the series behind
 * sin and exp. The others are beside what they belong to: the stick's and the microphone's in stick.js, the contact's in
 * contact.js, the air's in air.js, the crash's in coupling.js.
 *
 * Three things the two kernels do by different methods, each quick where it runs and slow on the other: the curved plate's
 * smooth part (shell.js), the microphone's sums (stick.js) and the stretching's push on a cell (coupling.js). Each says why
 * there. test/runtime/gpu.test.js compares the kernels sample by sample, those three with a case of their own.
 */
import { parse, emit } from '../lang/lang.js';

/**
 * A law's text by backend: law(...)('c') or ('wgsl'). args: the names it reads; vars: the variables it sets; params: the
 * parameters it reads ($name). What it declares stays declared after it. where: its name in errors.
 */
export function law(where, { args = [], vars = [], params = [] }, src) {
  const ast = parse(src, { mode: 'law', where, args, vars, params, fields: [], carries: [] });
  const text = { c: emit(ast, 'c'), wgsl: emit(ast, 'wgsl', { precise: true }) };
  return (lang) => text[lang];
}
/** A law of one value, as a function: lawFn(...)(lang, name, how) is its text (how: what C declares it as). */
export function lawFn(where, args, src) {
  const ast = parse(src, { mode: 'helper', where, args, params: [], fields: [], carries: [] });
  return (lang, name, { how = 'static inline', first = '' } = {}) => (lang === 'c'
    ? `${how} float ${name}(${args.map((a) => `float ${a}`).join(', ')}) {${first}\n${emit(ast, 'c', { indent: '  ' })}\n}`
    : `fn ${name}(${args.map((a) => `${a}: f32`).join(', ')}) -> f32 {${first}\n${emit(ast, 'wgsl', { indent: '  ', precise: true })}\n}`);
}

/** The pedal's rod at step fs of a batch, on its way to aT: its position (actZ), its acceleration and its speed, a step. */
export const ROD = law('the rod', { args: ['fs'], params: ['ah', 'az0', 'av0', 'aT', 'aw'] }, `
  let at = fs*$ah; let aA = $az0 - $aT; let aB = $av0 + $aw*aA; let ae = exp(-$aw*at);
  let actZ = $aT + (aA + aB*at)*ae;
  let actA = ae*($aw*$aw*(aA + aB*at) - 2.0*$aw*aB)*$ah*$ah;
  let actV = ae*(aB - $aw*(aA + aB*at))*$ah;`);

/** A push that swells and fades over `last` steps from step `start` on (ph: how far through it), as strong as amp. */
export const PUSH = law('a push', { args: ['fs', 'start', 'last', 'amp'], vars: ['push'] }, `
  let ph = (fs - start)/max(last, 1.0);
  if (ph >= 0.0 && ph < 1.0) { let q = sin(3.14159265*ph); push = amp*q*q; }`);

/** The finger's force: its press and its rub, each gliding through the batch (fr: how far through it). */
export const FINGER = law('the finger', { args: ['fr', 'noise'], vars: ['fF'], params: ['pl0', 'pl1', 'rb0', 'rb1'] }, `
  fF = $pl0 + ($pl1 - $pl0)*fr + ($rb0 + ($rb1 - $rb0)*fr)*noise;`);

/** sin x for x within a quarter turn of 0, and 2^f for f from 0 to 1 (WGSL promises its own sin to 2^-11 only, and C has none here). */
export const SIN_SERIES = law('sin', { args: ['x'] }, `
  let x2 = x*x; let y = x*(1.0 - x2*(0.16666667 - x2*(0.0083333310 - x2*(0.00019840874 - x2*2.7525562e-6))));`);
export const EXP_SERIES = law('exp', { args: ['f'] }, `
  let p = 1.0 + f*(0.6931472 + f*(0.2402265 + f*(0.0555041 + f*(0.0096181 + f*0.0013334))));`);
