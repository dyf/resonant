/**
 * WGSL pieces shared by the three kernel generators (wgsl.js: genWGSL, genWGSLCoupled; wgsl-split.js).
 * Each returns WGSL source text.
 */
import { emit } from '../lang/lang.js';
import { layout } from './params.js';
import { VK_EPS, RELAX } from './coupling.js';
import { SHELL_SHAPES } from './shell.js';

/**
 * Floats of the 'red' workgroup array for NA sums at once: one partial per subgroup and sum, and at least one slot
 * per thread, which the path without subgroups writes before folding.
 */
export const redFloats = (NA, WG) => Math.max(NA * Math.max(WG / 4, 32), WG);
/** The most sums at once: stretching crash 3 (two SAV dot products and sum q^2), a shell its smooth shapes, von Karman its stress modes + 2. */
export const sumsPerStep = (spec) => (spec.shell ? SHELL_SHAPES : spec.coupling.kind === 'stretch' ? 3 : spec.coupling.airyModes + 2);

/** Bindings every kernel declares (8, the split kernels' exchange, is added by them). */
export const BINDINGS_WGSL = `@group(0) @binding(0) var<uniform> Q: Params;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> fld: array<f32>;
@group(0) @binding(3) var<storage, read_write> tape: array<f32>;
@group(0) @binding(4) var<storage, read> ix: array<u32>;
@group(0) @binding(5) var<storage, read_write> cr: array<f32>;
@group(0) @binding(6) var<storage, read> psi: array<f32>;
@group(0) @binding(7) var<storage, read_write> cp: array<f32>;`;

/** The parameter block (engine/params.js layout): four hits, then the named words. */
export function paramsStruct(spec) {
  const fields = layout(spec).names.map((n, i) => `${n}: ${i < 4 ? 'u32' : 'f32'}`).join(', ');
  return `struct Params { hit: array<vec4f, 4>, ht: array<vec4f, 4>, ${fields} };`;
}

/** sin and exp with the C engine's methods (WGSL only promises sin to 2^-11, which the plate coupling notices), and the finger's noise. */
export const MATH_WGSL = `
fn sin_acc(x0: f32) -> f32 {
  var x = x0 - round(x0 * 0.159154943) * 6.28318531;
  if (x > 1.57079633) { x = 3.14159265 - x; } else if (x < -1.57079633) { x = -3.14159265 - x; }
  let x2 = x * x;
  return x * (1.0 - x2 * (0.16666667 - x2 * (0.0083333310 - x2 * (0.00019840874 - x2 * 2.7525562e-6))));
}
fn exp_acc(x0: f32) -> f32 {
  if (x0 < -80.0) { return 0.0; }
  let x = min(x0, 80.0);
  let t = x * 1.44269504; let fi = floor(t); let f = t - fi;
  let p = 1.0 + f * (0.6931472 + f * (0.2402265 + f * (0.0555041 + f * (0.0096181 + f * 0.0013334))));
  return p * bitcast<f32>(u32(i32(fi) + 127) << 23u);
}
fn hsh(x: u32) -> f32 {
  var h = x * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u; h = (h >> 22u) ^ h;
  return f32(h) / 4294967295.0 * 2.0 - 1.0;
}`;

/** The stretching crash's slope terms (A: displacement in workgroup memory, row length G; mask bits MB). */
export const STRETCH_WGSL = stretchWGSL();
/** metal: MT holds the cells that stretch, not all those inside (src/engine/coupling.js cStretch). */
/**
 * The cells a stretching plate's step reads, each read once and kept in registers: a workgroup's memory is what its threads
 * wait for. near(m)(dx, dy): the register's name in slot m, undefined for a cell further off. nearWGSL: the reads.
 */
const NEAR = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [2, 0], [-2, 0], [0, 2], [0, -2], [1, 1], [-1, 1], [1, -1], [-1, -1]];
const nearName = (m, dx, dy) => `at_${dx}_${dy}${m}`.replace(/-/g, 'm');
export const near = (m) => (dx, dy) => (NEAR.some(([x, y]) => x === dx && y === dy) ? nearName(m, dx, dy) : undefined);
export const nearWGSL = (m, k) => NEAR.map(([x, y]) => `let ${nearName(m, x, y)} = A[${k}${y ? ` ${y < 0 ? '-' : '+'} ${Math.abs(y)}u*G` : ''}${x ? ` ${x < 0 ? '-' : '+'} ${Math.abs(x)}u` : ''}];`).join(' ');
/** The masks of a cell k and its four neighbours, bits of one word: 0-4 what stretches (k, right, left, below, above), 5-8 inside (those four). */
const FOUR = [[1, 0], [-1, 0], [0, 1], [0, -1]];
export const MASK_WGSL = `fn bit(w: u32, i: u32) -> f32 { return f32((w >> i) & 1u); }`;
export const maskWGSL = (metal, k) => `(u32(${metal ? 'metal' : 'inside'}(${k})) | ${['+ 1u', '- 1u', '+ G', '- G'].map((o, i) => `(u32(${metal ? 'metal' : 'inside'}(${k} ${o})) << ${i + 1}u) | (u32(inside(${k} ${o})) << ${i + 5}u)`).join(' | ')})`;
/** gv, the stretching's push on slot m's cell (two_r: that plate's), and q, its |grad u|^2 / 2; mask: maskWGSL's word. */
export function stretchCellWGSL(m, two_r, mask) {
  const u = near(m), s = (x, y, i) => {   // (sq, at a cell of the five)
    const at = (dx, dy) => u(x + dx, y + dy);
    return `let gx${i} = 0.5 * (${at(1, 0)} - ${at(-1, 0)}); let gy${i} = 0.5 * (${at(0, 1)} - ${at(0, -1)}); let q${i} = bit(${mask}, ${i}u) * 0.5 * (gx${i} * gx${i} + gy${i} * gy${i});`;
  };
  return `${[[0, 0], ...FOUR].map(([x, y], i) => s(x, y, i)).join('\n        ')}
        gv${m} = ${two_r} * (0.5 * (q1 * gx1 - q2 * gx2) + 0.5 * (q3 * gy3 - q4 * gy4)); let q = q0;`;
}
export function stretchWGSL(metal, two) {
  // two: a second plate's cells this far behind the first's, with the same masks
  const own = two ? `let n = select(k, k - ${two}, k >= ${two}); ` : '', arg = two ? 'k' : 'n';
  return `fn inside(${arg}: u32) -> f32 { ${own}return f32((MB[n >> 5u] >> (n & 31u)) & 1u); }${metal ? `
fn metal(${arg}: u32) -> f32 { ${own}return f32((MT[n >> 5u] >> (n & 31u)) & 1u); }` : ''}
fn sq(n: u32) -> f32 { let gx = 0.5 * (A[n + 1u] - A[n - 1u]); let gy = 0.5 * (A[n + G] - A[n - G]); return ${metal ? 'metal' : 'inside'}(n) * 0.5 * (gx * gx + gy * gy); }
fn sqx(n: u32) -> f32 { return sq(n) * 0.5 * (A[n + 1u] - A[n - 1u]); }
fn sqy(n: u32) -> f32 { return sq(n) * 0.5 * (A[n + G] - A[n - G]); }`;
}

/** The instrument's helper functions, prefixed h_. */
export const helpersWGSL = (prog) => prog.helpers.map((h) =>
  `fn h_${h.name}(${h.args.map((a) => `${a}: f32`).join(', ')}) -> f32 {\n${emit(h.ast, 'wgsl', { indent: '  ' })}\n}`).join('\n');

/**
 * Per step, before the cells: the four hits' force envelopes (hf0..3, hitOn), the rod (actZ, actA) and the
 * finger's force (fF). s: the step in this batch.
 */
export const STEP_INPUTS_WGSL = stepInputsWGSL();
/** The same with the hits' forces from elsewhere (a stick's: src/engine/stick.js). */
export function stepInputsWGSL(force) {
  return `
    let fs = f32(s); var hitOn = false;
    ${force ?? [0, 1, 2, 3].map((h) => `var hf${h} = 0.0; { let t = Q.ht[${h}]; let ph = (fs - t.x) / max(t.y, 1.0); if (ph >= 0.0 && ph < 1.0) { let q = sin_acc(3.14159265 * ph); hf${h} = Q.hit[${h}].w * q * q; hitOn = true; } }`).join('\n    ')}
    let fr = fs / f32(Q.steps);
    let at = fs * Q.ah; let aA = Q.az0 - Q.aT; let aB = Q.av0 + Q.aw * aA; let ae = exp_acc(-Q.aw * at);
    let actZ = Q.aT + (aA + aB * at) * ae;   // actuator (hi-hat rod) position and acceleration per step^2
    let actA = ae * (Q.aw * Q.aw * (aA + aB * at) - 2.0 * Q.aw * aB) * Q.ah * Q.ah;
    let actV = ae * (aB - Q.aw * (aA + aB * at)) * Q.ah;   // and its step
    var fF = 0.0;
    if (fingerOn) { fF = mix(Q.pl0, Q.pl1, fr) + mix(Q.rb0, Q.rb1, fr) * hsh(Q.seed + s); }`;
}

/** Per cell: hitF, fingerDamp, fingerForce at the cell whose global index is kg (row length row). */
export const cellForcesWGSL = (kg, row) => `
      var hitF = 0.0; var fingerDamp = 0.0; var fingerForce = 0.0;
      if (fingerOn || hitOn) {
        let q = vec2f(f32(${kg} % ${row}) + 0.5, f32(${kg} / ${row}) + 0.5);
        if (fingerOn) {
          let fd = q - vec2f(Q.fx, Q.fy);
          let fg = exp_acc(-dot(fd, fd) / (2.0 * Q.frad * Q.frad));
          fingerDamp = Q.fdamp * fg; fingerForce = fF * fg;
        }
        ${[0, 1, 2, 3].map((h) => `if (hf${h} != 0.0) { let dd = q - Q.hit[${h}].xy; hitF += hf${h} * exp_acc(-dot(dd, dd) / (2.0 * Q.hit[${h}].z * Q.hit[${h}].z)); }`).join('\n        ')}
      }`;

export const FINGER_ON_WGSL = 'let fingerOn = Q.fdamp > 0.0 || Q.pl0 != 0.0 || Q.pl1 != 0.0 || Q.rb0 != 0.0 || Q.rb1 != 0.0;';

/**
 * Workgroup-wide sums of R per-thread values in private array v, results into out (every thread), through the
 * workgroup array 'red' (redFloats in wgsl.js). With subgroups: one partial per subgroup, then summed inside each
 * subgroup; without: every thread's value, folded to 32 partials, then summed by every thread. NSG: the subgroups'
 * stride in 'red', max(WG / 4, 32) (a number, or a template's placeholder: wgsl-template.js).
 */
export function reduceWGSL(subgroups, NSG) {
  return (R, v, out) => subgroups ? `{
      let nsg = WG / sgs; let sg = li / sgs;
      for (var a = 0u; a < ${R}u; a++) { let t = subgroupAdd(${v}[a]); if (sgi == 0u) { red[a * ${NSG}u + sg] = t; } }
      workgroupBarrier();
      for (var a = 0u; a < ${R}u; a++) { var t = 0.0; for (var q = sgi; q < nsg; q += sgs) { t += red[a * ${NSG}u + q]; } ${out}[a] = subgroupAdd(t); }
    }` : `{
      let seg = WG / 32u;
      for (var a = 0u; a < ${R}u; a++) {
        red[li] = ${v}[a];
        workgroupBarrier();
        if (li < 32u) { var t = 0.0; for (var q = 0u; q < seg; q++) { t += red[li * seg + q]; } red[li * seg] = t; }
        workgroupBarrier();
        var t = 0.0; for (var q = 0u; q < 32u; q++) { t += red[q * seg]; } ${out}[a] = t;
        workgroupBarrier();
      }
    }`;
}

/**
 * The stretching crash's SAV variable at the start of a step (one per workgroup: a plate): the target from the
 * previous state's sum of q^2 (Q2), the restart when the strength changed, the relaxation cap.
 */
export const stretchStepWGSL = (VK) => `if (vkOn) {
      let tgt = sqrt(2.0 * (0.5 * ${VK} * Q2 + ${VK_EPS}));
      two_r = -${VK} / tgt;
      if (s == 0u && resync) { r = tgt; }
      r = min(r, ${RELAX.toFixed(1)} * tgt);
    }`;

/** After the step's sums (qt: g.x, g.D.g, sum q^2): the Sherman-Morrison correction and the SAV update. */
export const savUpdateWGSL = `
      let gy = qt[0] - r * qt[1]; let beta = gy / (4.0 + qt[1]);
      corr = r + beta;
      r = max(0.0, r + 0.5 * (gy - beta * qt[1]));   // r >= 0: clamping only removes energy`;
