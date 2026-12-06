import { compileInstrument, emit, fieldId, offsetExpr } from '../lang/lang.js';
import { layout } from './params.js';
import { wgslCouplingFns, VK_EPS, RELAX } from './coupling.js';

/**
 * GPU backend. One workgroup holds the whole grid (current + previous
 * displacement) in workgroup memory and runs every step of a batch, syncing
 * once per step. Each thread owns up to CPT inside cells; their fields and
 * carried values live in registers for the whole batch.
 *
 * Bindings: 0 params (uniform), 1 state [u | u_prev | energy | coupling], 2 fields,
 * 3 mic tape, 4 inside-cell index list, 5 carried values, 6 in-plane stress
 * modes, 7 coupling scratch (the last two only for instruments with a plate
 * coupling, which get their own kernel: genWGSLCoupled below).
 * Override VAR (benchmarks only): 2 = skip the maths, 3 = skip the syncs.
 */
export const WG_BINDINGS = ['uniform', 'storage', 'read-only-storage', 'storage', 'read-only-storage', 'storage', 'read-only-storage', 'storage', 'storage'];   // 8: split kernels' exchange

/**
 * Floats of the 'red' workgroup array for NA sums at once: one partial per subgroup and sum, and at least one slot
 * per thread, which the path without subgroups writes before folding (smaller, and those writes went out of bounds).
 */
export const redFloats = (NA, WG) => Math.max(NA * Math.max(WG / 4, 32), WG);
/** Sums per step: stretching crash 3 (two SAV dot products and sum q^2), von Karman its stress modes + 2. */
export const sumsPerStep = (spec) => (spec.coupling.kind === 'stretch' ? 3 : spec.coupling.airyModes + 2);
/** Workgroup floats the kernel needs besides the grid itself. */
export const reductionFloats = (spec, WG) => (spec.coupling ? redFloats(sumsPerStep(spec), WG) + 1 : 0);

/**
 * A small pass run between batches when the step length changes (ratio = old
 * step / new step): keep each cell's velocity by moving its previous value, and
 * update carried Laplacians of the previous step to match (they are linear in it).
 * Same state layout for both kernels: [u | u_prev | ...], carries per inside cell.
 */
export function genRetimeWGSL(spec, grid) {
  const lapPrev = spec.carries.map((c, ci) => {
    const m = spec.modal?.carries?.[c];
    if (!m || m.op !== 'L' || m.of !== 'prev') return '';   // a carry of the current step is unchanged
    return `{ let lc = st[k - 1u] + st[k + 1u] + st[k - ${grid.G}u] + st[k + ${grid.G}u] - 4.0 * cur; let i = ${ci}u * NI + n; cr[i] = a * lc + cr[i] / ratio; }`;
  }).join('\n    ');
  return `
struct RT { ratio: f32, p0: f32, p1: f32, p2: f32 }
@group(0) @binding(0) var<uniform> R: RT;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> ix: array<u32>;
@group(0) @binding(3) var<storage, read_write> cr: array<f32>;
const NN = ${grid.NN}u; const NI = ${grid.ix.length}u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = g.x;
  if (n >= NI) { return; }
  let ratio = R.ratio; let a = 1.0 - 1.0 / ratio;
  let k = ix[n]; let cur = st[k];
  st[NN + k] = cur - (cur - st[NN + k]) / ratio;   // only the previous half is written; neighbours read the current half
  ${lapPrev}
  _ = cr[0];
}`;
}

export function genWGSL(spec, grid, WG, opts = {}) {
  if (spec.coupling) return genWGSLCoupled(spec, grid, WG, opts);
  const prog = compileInstrument(spec);
  const NN = grid.NN, NI = grid.ix.length, CPN = Math.ceil(NN / WG), CPT = Math.ceil(NI / WG);
  const lay = layout(spec), slots = [...Array(CPT).keys()];
  const qFields = lay.names.map((n, i) => `${n}: ${i < 4 ? 'u32' : 'f32'}`).join(', ');

  const decl = slots.map((m) => [
    `var k${m} = NN; var e${m} = 0.0;`,
    ...spec.carries.map((c) => `var c_${c}${m} = 0.0;`),
    ...prog.fieldRefs.map((f) => `var ${fieldId(f.name, f.dx, f.dy)}${m} = 0.0;`),
  ].join(' ')).join('\n  ');

  const load = slots.map((m) => `{
    let n = li + ${m}u * WG;
    if (n < NI) {
      let k = ix[n]; k${m} = k; e${m} = st[2u*NN + k];
      ${spec.carries.map((c, ci) => `c_${c}${m} = cr[${ci}u*NI + n];`).join(' ')}
      ${prog.fieldRefs.map((f) => `${fieldId(f.name, f.dx, f.dy)}${m} = fld[${spec.fields.indexOf(f.name)}u*NN + k${offsetExpr(f.dx, f.dy)}];`).join('\n      ')}
    }
  }`).join('\n  ');

  const save = slots.map((m) => `{
    let n = li + ${m}u * WG;
    if (n < NI) { st[2u*NN + k${m}] = e${m}; ${spec.carries.map((c, ci) => `cr[${ci}u*NI + n] = c_${c}${m};`).join(' ')} }
  }`).join('\n  ');

  const cell = (m) => `
    if (k${m} < NN && VAR != 2u) {
      let k = k${m};
      var hitF = 0.0; var fingerDamp = 0.0; var fingerForce = 0.0;
      if (fingerOn || hitOn) {
        let q = vec2f(f32(k % G) + 0.5, f32(k / G) + 0.5);
        if (fingerOn) {
          let fd = q - vec2f(Q.fx, Q.fy);
          let fg = exp_acc(-dot(fd, fd) / (2.0 * Q.frad * Q.frad));
          fingerDamp = Q.fdamp * fg; fingerForce = fF * fg;
        }
        ${[0, 1, 2, 3].map((h) => `if (hf${h} != 0.0) { let dd = q - Q.hit[${h}].xy; hitF += hf${h} * exp_acc(-dot(dd, dd) / (2.0 * Q.hit[${h}].z * Q.hit[${h}].z)); }`).join('\n        ')}
      }
      var un = 0.0;
${emit(prog.update, 'wgsl', { slot: m, helperPrefix: 'h_', indent: '      ' })}
      A[V + k] = un;
      e${m} = max(abs(un), e${m} * Q.edec);
      if (k == Q.mk) {
        acc += A[U + k] + 0.5 * (A[U + k - 1u] + A[U + k + 1u] + A[U + k - G] + A[U + k + G]);
        if (last) { tape[oi] = acc / (3.0 * f32(Q.K)); acc = 0.0; }
      }
    }`;

  const helpers = prog.helpers.map((h) =>
    `fn h_${h.name}(${h.args.map((a) => `${a}: f32`).join(', ')}) -> f32 {\n${emit(h.ast, 'wgsl', { indent: '  ' })}\n}`).join('\n');

  return `// ${spec.name}: ${grid.G}x${grid.G} grid, ${NI} cells, ${WG} threads
struct Params { hit: array<vec4f, 4>, ht: array<vec4f, 4>, ${qFields} };
@group(0) @binding(0) var<uniform> Q: Params;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> fld: array<f32>;
@group(0) @binding(3) var<storage, read_write> tape: array<f32>;
@group(0) @binding(4) var<storage, read> ix: array<u32>;
@group(0) @binding(5) var<storage, read_write> cr: array<f32>;
@group(0) @binding(6) var<storage, read> psi: array<f32>;
@group(0) @binding(7) var<storage, read_write> cp: array<f32>;
override VAR: u32 = 0u;
const G: u32 = ${grid.G}u; const NN: u32 = ${NN}u; const CPN: u32 = ${CPN}u; const WG: u32 = ${WG}u; const NI: u32 = ${NI}u;
var<workgroup> A: array<f32, ${2 * NN}>;


// sin with the C engine's polynomial: WGSL only promises sin to 2^-11, which the plate coupling notices
fn sin_acc(x0: f32) -> f32 {
  var x = x0 - round(x0 * 0.159154943) * 6.28318531;
  if (x > 1.57079633) { x = 3.14159265 - x; } else if (x < -1.57079633) { x = -3.14159265 - x; }
  let x2 = x * x;
  return x * (1.0 - x2 * (0.16666667 - x2 * (0.0083333310 - x2 * (0.00019840874 - x2 * 2.7525562e-6))));
}
// exp with the C engine's method (exponent bits + polynomial), for the same reason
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
}
${helpers}

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) li: u32) {
  ${decl}
  for (var m = 0u; m < CPN; m++) { let k = li + WG * m; if (k < NN) { A[k] = st[k]; A[NN + k] = st[NN + k]; } }
  ${load}
  workgroupBarrier();
  var cu = 0u; var acc = 0.0; var oi = 0u;
  let fingerOn = Q.fdamp > 0.0 || Q.pl0 != 0.0 || Q.pl1 != 0.0 || Q.rb0 != 0.0 || Q.rb1 != 0.0;
  for (var s = 0u; s < Q.steps; s++) {
    let fs = f32(s); var hitOn = false;
    ${[0, 1, 2, 3].map((h) => `var hf${h} = 0.0; { let t = Q.ht[${h}]; let ph = (fs - t.x) / max(t.y, 1.0); if (ph >= 0.0 && ph < 1.0) { let q = sin_acc(3.14159265 * ph); hf${h} = Q.hit[${h}].w * q * q; hitOn = true; } }`).join('\n    ')}
    let fr = fs / f32(Q.steps);
    let at = fs * Q.ah; let aA = Q.az0 - Q.aT; let aB = Q.av0 + Q.aw * aA; let ae = exp_acc(-Q.aw * at);
    let actZ = Q.aT + (aA + aB * at) * ae;   // actuator (hi-hat rod) position and acceleration per step^2
    let actA = ae * (Q.aw * Q.aw * (aA + aB * at) - 2.0 * Q.aw * aB) * Q.ah * Q.ah;
    var fF = 0.0;
    if (fingerOn) { fF = mix(Q.pl0, Q.pl1, fr) + mix(Q.rb0, Q.rb1, fr) * hsh(Q.seed + s); }
    let U = cu * NN; let V = (1u - cu) * NN; let last = s % Q.K == Q.K - 1u;
    ${slots.map(cell).join('')}
    if (last) { oi++; }
    if (VAR != 3u) { workgroupBarrier(); }
    cu = 1u - cu;
  }
  workgroupBarrier();
  for (var m = 0u; m < CPN; m++) { let k = li + WG * m; if (k < NN) { st[k] = A[cu * NN + k]; st[NN + k] = A[(1u - cu) * NN + k]; } }
  ${save}
}
`;
}

/**
 * Kernel for instruments with the von Karman plate coupling (src/engine/coupling.js).
 * Same physics per cell; differences from genWGSL: the previous displacement
 * lives in registers (only the cell itself reads it), so workgroup memory holds
 * one grid plus reduction space; each step makes two workgroup-wide sums (the
 * stress-mode amplitudes, then the two dot products of the SAV solve) and stores
 * S-weighted second differences in storage for the neighbours' force stencil.
 * Uses subgroup operations for the sums when the device has them.
 */
/**
 * Contact force between two facing cells (both backends use this exact iteration):
 * F = max(0, K d^1.5 (1 + lam d') + visc d') (instrument parameters named by spec.contact), d the overlap after the push, d' its growth this step; the
 * cells move apart by c F (c = the two cells' force-to-displacement factors), so F is
 * solved implicitly: Newton with bisection, a fixed 16 iterations.
 *   s: separation the step predicts without contact; dcur: overlap now; returns F >= 0.
 */
export const contactSolve = (lang, CT) => {
  // Implicit contact: the overlap d after the step solves g(d) = d - d0 + c*phi(d) = 0, with
  // phi(d) = K d^1.5 (1 + lam (d - dcur)) + visc (d - dcur) the force law. g is increasing and convex in d, so Newton
  // from d0 (the no-force overlap) comes down onto the root without overshooting: a fixed 4 steps, no branches, is
  // within 1e-4 of the exact force at the stiffness we use (always a touch under it) (and the same count everywhere keeps a GPU warp together).
  const K = `Q.${CT.K}`, L = `Q.${CT.lam}`, CV = `Q.${CT.visc}`, w = lang === 'wgsl';
  const sq = w ? 'sqrt' : 'sqrtf', mx = w ? 'max' : 'fmaxf', f = (x) => (w ? x : `${x}f`), v = w ? 'var' : 'float', l = w ? 'let' : 'const float';
  const body = `
  ${l} d0 = -s;
  if (d0 <= ${f('0.0')}) { return ${f('0.0')}; }
  // the force law grows with the overlap, so with no force it is largest: if that is not pushing, F = 0
  if (${K} * d0 * ${sq}(d0) * ${mx}(${f('1.0')} + ${L} * (d0 - dcur), ${f('0.0')}) + ${CV} * (d0 - dcur) <= ${f('0.0')}) { return ${f('0.0')}; }
  ${v} d = d0;
  for (${w ? 'var it = 0' : 'int it = 0'}; it < 4; it++) {
    ${l} rd = ${sq}(d); ${l} dm = ${mx}(${f('1.0')} + ${L} * (d - dcur), ${f('0.0')});
    ${l} ph = ${K} * d * rd * dm + ${CV} * (d - dcur);
    ${l} on = ${w ? `select(0.0, 1.0, ph > 0.0)` : '(ph > 0.0f ? 1.0f : 0.0f)'};
    ${l} g = d - d0 + c * on * ph;
    ${l} dg = ${f('1.0')} + c * on * (${K} * (${f('1.5')} * rd * dm + d * rd * ${L}) + ${CV});
    d = ${mx}(d - g / dg, ${f('0.0')});
  }
  return ${mx}((d0 - d) / c, ${f('0.0')});`;
  if (w) return `fn contactF(s: f32, dcur: f32, c: f32) -> f32 {${body}\n}`;
  return `static float contactF(float s, float dcur, float c) {${body}\n}`;
};
const contactWGSL = (CT) => contactSolve('wgsl', CT);

export function genWGSLCoupled(spec, grid, WG, { subgroups = false } = {}) {
  const prog = compileInstrument(spec);
  const NN = grid.NN, NI = grid.ix.length, CPN = Math.ceil(NN / WG), CPT = Math.ceil(NI / WG);
  const ST = spec.coupling.kind === 'stretch';          // local stretching (no stress modes): one sum per step
  const NA = sumsPerStep(spec), VK = `Q.${spec.coupling.strength}`;
  const lay = layout(spec), slots = [...Array(CPT).keys()];
  // contact between facing cells (src/instruments/hihat.js): the cell with a finite gap meets the one OFF cells on
  const CT = spec.contact, OFF = CT ? CT.offset(grid) : 0, GAPI = CT ? spec.fields.indexOf(CT.field) : -1;
  if (CT && spec.coupling.kind !== 'stretch') throw new Error('contact needs the stretching coupling (its inside-cell mask)');
  const qFields = lay.names.map((n, i) => `${n}: ${i < 4 ? 'u32' : 'f32'}`).join(', ');
  const NSG = Math.max(WG / 4, 32), RED = redFloats(NA, WG);

  const decl = slots.map((m) => [
    `var k${m} = NN; var e${m} = 0.0; var pv${m} = 0.0; var cu${m} = 0.0; var un${m} = 0.0; var ud${m} = 1.0; var gv${m} = 0.0; var q1_${m} = 0.0; var q2_${m} = 0.0; var q3_${m} = 0.0;`,
    CT ? `var gp${m} = 1e9; var pc${m} = 0.0;` : '',
    ...spec.carries.map((c) => `var c_${c}${m} = 0.0;`),
    ...prog.fieldRefs.map((f) => `var ${fieldId(f.name, f.dx, f.dy)}${m} = 0.0;`),
  ].join(' ')).join('\n  ');

  const load = slots.map((m) => `{
    let n = li + ${m}u * WG;
    if (n < NI) {
      let k = ix[n]; k${m} = k; e${m} = st[2u*NN + k]; pv${m} = st[NN + k];${CT ? ` gp${m} = fld[${GAPI}u*NN + k];` : ''}
      ${spec.carries.map((c, ci) => `c_${c}${m} = cr[${ci}u*NI + n];`).join(' ')}
      ${prog.fieldRefs.map((f) => `${fieldId(f.name, f.dx, f.dy)}${m} = fld[${spec.fields.indexOf(f.name)}u*NN + k${offsetExpr(f.dx, f.dy)}];`).join('\n      ')}
    }
  }`).join('\n  ');

  const save = slots.map((m) => `{
    let n = li + ${m}u * WG;
    if (n < NI) { st[NN + k${m}] = pv${m}; st[2u*NN + k${m}] = e${m}; ${spec.carries.map((c, ci) => `cr[${ci}u*NI + n] = c_${c}${m};`).join(' ')} }
  }`).join('\n  ');

  // workgroup-wide sums of R per-thread values held in private array 'v', results into 'out' (all threads)
  const reduce = (R, v, out) => subgroups ? `{
      let nsg = WG / sgs; let sg = li / sgs;
      for (var a = 0u; a < ${R}u; a++) { let t = subgroupAdd(${v}[a]); if (sgi == 0u) { red[a * ${NSG}u + sg] = t; } }
      workgroupBarrier();
      // second level, inside each subgroup: lane l adds partials l, l + sgs, ... and the subgroup sums those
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

  const stressCell = (m) => `
      if (k${m} < NN) {
        let k = k${m}; let xx = sxx(k); let yy = syy(k); let xy = sxy(k);
        q1_${m} = xx; q2_${m} = yy; q3_${m} = xy;
        let N = 2.0 * (xx * yy - xy * xy); let n = li + ${m}u * WG;
        for (var a = 0u; a < na; a++) { gp[a] += psi[a * NI + n] * N; }
      }`;
  const weightCell = (m) => `
      if (k${m} < NN) {
        let k = k${m}; let n = li + ${m}u * WG;
        var S = 0.0; for (var a = 0u; a < na; a++) { S += gs[a] * psi[a * NI + n]; }
        cp[k] = q1_${m} * S; cp[NN + k] = q2_${m} * S; cp[2u*NN + k] = q3_${m} * S;
      }`;
  const cell = (m) => `
    if (k${m} < NN) {
      let k = k${m}; cu${m} = A[k];${CT ? ` if (gp${m} < 1e8) { pc${m} = A[k + ${OFF}u]; }` : ''}
      var hitF = 0.0; var fingerDamp = 0.0; var fingerForce = 0.0;
      if (fingerOn || hitOn) {
        let q = vec2f(f32(k % G) + 0.5, f32(k / G) + 0.5);
        if (fingerOn) {
          let fd = q - vec2f(Q.fx, Q.fy);
          let fg = exp_acc(-dot(fd, fd) / (2.0 * Q.frad * Q.frad));
          fingerDamp = Q.fdamp * fg; fingerForce = fF * fg;
        }
        ${[0, 1, 2, 3].map((h) => `if (hf${h} != 0.0) { let dd = q - Q.hit[${h}].xy; hitF += hf${h} * exp_acc(-dot(dd, dd) / (2.0 * Q.hit[${h}].z * Q.hit[${h}].z)); }`).join('\n        ')}
      }
      var un = 0.0; var ud = 1.0;
${emit(prog.update, 'wgsl', { slot: m, helperPrefix: 'h_', indent: '      ', prev: 'pv' })}
      un${m} = un; ud${m} = ud;
      if (vkOn) {
        ${ST ? `gv${m} = two_r * (0.5 * (sqx(k + 1u) - sqx(k - 1u)) + 0.5 * (sqy(k + G) - sqy(k - G)));
        let gx = 0.5 * (A[k + 1u] - A[k - 1u]); let gy = 0.5 * (A[k + G] - A[k - G]); let q = 0.5 * (gx * gx + gy * gy);
        qs[2] += q * q;` : `gv${m} = two_r * (cyy(0u, k) + cxx(NN, k) - 2.0 * cxy(2u*NN, k));`}
        ${CT ? '' : `qs[0] += gv${m} * (un - pv${m}); `}qs[1] += ud * gv${m} * gv${m};
      }
      if (k == Q.mk) {
        acc += A[k] + 0.5 * (A[k - 1u] + A[k + 1u] + A[k - G] + A[k + G]);
        if (last) { tape[oi] = acc / (3.0 * f32(Q.K)); acc = 0.0; }
      }
    }`;
  const write = (m) => `
    if (k${m} < NN) { let k = k${m}; let un = un${m} - ud${m} * gv${m} * corr; pv${m} = cu${m}; A[k] = un; e${m} = max(abs(un), e${m} * Q.edec); }`;
  // contact: stage every predicted displacement in A, press the facing pairs apart, read back
  const contactPhase = !CT ? '' : `
    workgroupBarrier();
    ${slots.map((m) => `if (k${m} < NN) { A[k${m}] = un${m}; }`).join(' ')}
    workgroupBarrier();
    ${slots.map((m) => `if (k${m} < NN && gp${m} < 1e8 && inside(k${m} + ${OFF}u) > 0.5) {
      let k = k${m}; let kb = k + ${OFF}u;
      // the air squeezed between them: damps their relative motion, strongly once they are close (~1/gap^3)
      let hs = max(gp${m} + actZ + A[k] - A[kb], Q.${CT.squeezeMin}); let eta = min(0.5, Q.${CT.squeeze} / (hs * hs * hs));
      let sqd = 0.5 * eta * ((A[k] - cu${m}) - (A[kb] - pc${m})); A[k] -= sqd; A[kb] += sqd;
      let F = contactF(gp${m} + actZ + A[k] - A[kb], -(gp${m} + actZ + cu${m} - pc${m}), 2.0 * ud${m});
      if (F > 0.0) {
        let at = A[k] + ud${m} * F; let ab = A[kb] - ud${m} * F;
        A[k] = at - Q.${CT.friction} * (at - cu${m}); A[kb] = ab - Q.${CT.friction} * (ab - pc${m});   // rubbing loss where they touch
      }
    }`).join('\n    ')}
    workgroupBarrier();
    ${slots.map((m) => `if (k${m} < NN) { un${m} = A[k${m}]; if (vkOn) { qs[0] += gv${m} * (un${m} - pv${m}); } }`).join(' ')}`;

  // von Karman only: stress-mode amplitudes from the displacement, then the stress-weighted fields
  const stressPhase = ST ? '' : `    if (vkOn) {
      // zeroed explicitly: a compiler seen in testing hoisted these out of the loop without re-zeroing
      var gp: array<f32, ${NA}>; var gs: array<f32, ${NA}>;
      for (var a = 0u; a < ${NA}u; a++) { gp[a] = 0.0; gs[a] = 0.0; }
      ${slots.map(stressCell).join('')}
      ${reduce(NA, 'gp', 'gs')}
      var V = 0.0; for (var a = 0u; a < na; a++) { V += gs[a] * gs[a]; gs[a] *= ${VK}; }
      V *= 0.5 * ${VK};
      two_r = 2.0 / sqrt(2.0 * (V + ${VK_EPS}));
      if (s == 0u && resync) { r = sqrt(2.0 * (V + ${VK_EPS})); }
      r = min(r, ${RELAX.toFixed(1)} * sqrt(2.0 * (V + ${VK_EPS})));   // relaxation (see coupling.js)
      ${slots.map(weightCell).join('')}
      storageBarrier(); workgroupBarrier();
    }
`;

  const helpers = prog.helpers.map((h) =>
    `fn h_${h.name}(${h.args.map((a) => `${a}: f32`).join(', ')}) -> f32 {\n${emit(h.ast, 'wgsl', { indent: '  ' })}\n}`).join('\n');

  return `${subgroups ? 'enable subgroups;\n' : ''}// ${spec.name} with plate coupling: ${grid.G}x${grid.G} grid, ${NI} cells, ${WG} threads${subgroups ? ', subgroups' : ''}
struct Params { hit: array<vec4f, 4>, ht: array<vec4f, 4>, ${qFields} };
@group(0) @binding(0) var<uniform> Q: Params;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> fld: array<f32>;
@group(0) @binding(3) var<storage, read_write> tape: array<f32>;
@group(0) @binding(4) var<storage, read> ix: array<u32>;
@group(0) @binding(5) var<storage, read_write> cr: array<f32>;
@group(0) @binding(6) var<storage, read> psi: array<f32>;
@group(0) @binding(7) var<storage, read_write> cp: array<f32>;
override VAR: u32 = 0u;
const G: u32 = ${grid.G}u; const NN: u32 = ${NN}u; const CPN: u32 = ${CPN}u; const WG: u32 = ${WG}u; const NI: u32 = ${NI}u;
var<workgroup> A: array<f32, ${NN}>;
var<workgroup> red: array<f32, ${RED}>;
var<workgroup> wna: u32;
${ST ? `var<workgroup> MB: array<u32, ${Math.ceil(NN / 32)}>;   // inside-cell mask, one bit per cell (from psi)` : ''}


// sin with the C engine's polynomial: WGSL only promises sin to 2^-11, which the plate coupling notices
fn sin_acc(x0: f32) -> f32 {
  var x = x0 - round(x0 * 0.159154943) * 6.28318531;
  if (x > 1.57079633) { x = 3.14159265 - x; } else if (x < -1.57079633) { x = -3.14159265 - x; }
  let x2 = x * x;
  return x * (1.0 - x2 * (0.16666667 - x2 * (0.0083333310 - x2 * (0.00019840874 - x2 * 2.7525562e-6))));
}
// exp with the C engine's method (exponent bits + polynomial), for the same reason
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
}
${ST ? `// local stretching: q = |slope|^2 / 2 (central differences), and q times each slope component, zero outside (mask in psi)
fn inside(n: u32) -> f32 { return f32((MB[n >> 5u] >> (n & 31u)) & 1u); }
fn sq(n: u32) -> f32 { let gx = 0.5 * (A[n + 1u] - A[n - 1u]); let gy = 0.5 * (A[n + G] - A[n - G]); return inside(n) * 0.5 * (gx * gx + gy * gy); }
fn sqx(n: u32) -> f32 { return sq(n) * 0.5 * (A[n + 1u] - A[n - 1u]); }
fn sqy(n: u32) -> f32 { return sq(n) * 0.5 * (A[n + G] - A[n - G]); }` : wgslCouplingFns()}
${helpers}
${CT ? contactWGSL(CT) : ''}

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) li: u32${subgroups ? ', @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32' : ''}) {
  ${decl}
  for (var m = 0u; m < CPN; m++) { let k = li + WG * m; if (k < NN) { A[k] = st[k]; } }
  if (li == 0u) { wna = u32(st[3u*NN + 1u]); }${ST ? `
  if (li < ${Math.ceil(NN / 32)}u) { var b = 0u; for (var i = 0u; i < 32u; i++) { let n = li * 32u + i; if (n < NN && psi[n] > 0.0) { b |= 1u << i; } } MB[li] = b; }` : ''}
  ${load}
  let na = workgroupUniformLoad(&wna);
  var r = st[3u*NN];
  if (li == 0u) { wna = select(0u, 1u, st[3u*NN + 2u] != ${VK}); }
  let resync = workgroupUniformLoad(&wna) == 1u;   // the strength changed since r was set: restart r from V
  var acc = 0.0; var oi = 0u;
  let fingerOn = Q.fdamp > 0.0 || Q.pl0 != 0.0 || Q.pl1 != 0.0 || Q.rb0 != 0.0 || Q.rb1 != 0.0;
  let vkOn = ${VK} > 0.0 && na > 0u;${ST ? `
  var Q2 = st[3u*NN + 3u];   // sum of q^2 for the latest state (the energy V that scales g lags one step)
  if (vkOn && resync) {      // restarting r (strength changed, or a handover): V of the current state, as the CPU does
    var z0: array<f32, 3>; var z1: array<f32, 3>; z0[0] = 0.0; z0[1] = 0.0; z0[2] = 0.0; z1[0] = 0.0; z1[1] = 0.0; z1[2] = 0.0;
    ${slots.map((m) => `if (k${m} < NN) { let q = sq(k${m}); z0[0] += q * q; }`).join(' ')}
    ${reduce(1, 'z0', 'z1')}
    Q2 = z1[0];
    workgroupBarrier();
  }` : ''}
  for (var s = 0u; s < Q.steps; s++) {
    let fs = f32(s); var hitOn = false;
    ${[0, 1, 2, 3].map((h) => `var hf${h} = 0.0; { let t = Q.ht[${h}]; let ph = (fs - t.x) / max(t.y, 1.0); if (ph >= 0.0 && ph < 1.0) { let q = sin_acc(3.14159265 * ph); hf${h} = Q.hit[${h}].w * q * q; hitOn = true; } }`).join('\n    ')}
    let fr = fs / f32(Q.steps);
    let at = fs * Q.ah; let aA = Q.az0 - Q.aT; let aB = Q.av0 + Q.aw * aA; let ae = exp_acc(-Q.aw * at);
    let actZ = Q.aT + (aA + aB * at) * ae;   // actuator (hi-hat rod) position and acceleration per step^2
    let actA = ae * (Q.aw * Q.aw * (aA + aB * at) - 2.0 * Q.aw * aB) * Q.ah * Q.ah;
    var fF = 0.0;
    if (fingerOn) { fF = mix(Q.pl0, Q.pl1, fr) + mix(Q.rb0, Q.rb1, fr) * hsh(Q.seed + s); }
    let last = s % Q.K == Q.K - 1u;
    let U = 0u;
    var two_r = 0.0;
    ${ST ? '' : stressPhase}
    ${ST ? `if (vkOn) {
      let tgt = sqrt(2.0 * (0.5 * ${VK} * Q2 + ${VK_EPS}));
      two_r = -${VK} / tgt;
      if (s == 0u && resync) { r = tgt; }
      r = min(r, ${RELAX.toFixed(1)} * tgt);
    }` : ''}
    var qs: array<f32, 3>; var qt: array<f32, 3>;
    qs[0] = 0.0; qs[1] = 0.0; qs[2] = 0.0; qt[0] = 0.0; qt[1] = 0.0; qt[2] = 0.0;
    ${slots.map(cell).join('')}${contactPhase}
    var corr = 0.0;
    if (vkOn) {
      ${reduce(ST ? 3 : 2, 'qs', 'qt')}${ST ? `
      Q2 = qt[2];` : ''}
      let gy = qt[0] - r * qt[1]; let beta = gy / (4.0 + qt[1]);
      corr = r + beta;
      r = max(0.0, r + 0.5 * (gy - beta * qt[1]));   // r >= 0: clamping only removes energy
    } else { workgroupBarrier(); }
    ${slots.map(write).join('')}
    if (last) { oi++; }
    workgroupBarrier();
  }
  for (var m = 0u; m < CPN; m++) { let k = li + WG * m; if (k < NN) { st[k] = A[k]; } }
  ${save}
  if (li == 0u) { st[3u*NN] = r; st[3u*NN + 2u] = ${VK};${ST ? ' st[3u*NN + 3u] = Q2;' : ''} }
}
`;
}
