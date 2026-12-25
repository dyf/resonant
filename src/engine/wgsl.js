import { compileInstrument, emit, fieldId, offsetExpr } from '../lang/lang.js';
import { wgslCouplingFns, VK_EPS, RELAX } from './coupling.js';
import { wgslStick, SHELL_WAS, SHELL_INVERSE } from './stick.js';
import { wgslShell } from './shell.js';
import { genWGSLSplit } from './wgsl-split.js';
import { kernelNumbers, templateNumbers, perSlot } from './wgsl-template.js';
import { sumsPerStep, BINDINGS_WGSL, paramsStruct, MATH_WGSL, stretchWGSL, helpersWGSL, STEP_INPUTS_WGSL, stepInputsWGSL, cellForcesWGSL, FINGER_ON_WGSL, reduceWGSL, stretchStepWGSL, savUpdateWGSL } from './wgsl-common.js';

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

/**
 * A small pass run between batches when the step length changes (ratio = old
 * step / new step): keep each cell's velocity by moving its previous value, and
 * update carried Laplacians of the previous step to match (they are linear in it).
 * Same state layout for both kernels: [u | u_prev | ...], carries per inside cell.
 */
export function genRetimeWGSL(spec, grid, { template = false } = {}) {
  const n = template ? templateNumbers('retime') : kernelNumbers('retime', { G: grid.G, NI: grid.ix.length });
  const lapPrev = spec.carries.map((c, ci) => {
    if (c === 'dw') return `cr[${ci}u * NI + n] /= ratio;`;   // by how much a step a shell's smooth part grows
    if (c !== 'lp') return '';   // the Laplacian a step ago; a carry of the current step is unchanged
    return `{ let lc = st[k - 1u] + st[k + 1u] + st[k - ${n.G}u] + st[k + ${n.G}u] - 4.0 * cur; let i = ${ci}u * NI + n; cr[i] = a * lc + cr[i] / ratio; }`;
  }).join('\n    ');
  return `
struct RT { ratio: f32, p0: f32, p1: f32, p2: f32 }
@group(0) @binding(0) var<uniform> R: RT;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> ix: array<u32>;
@group(0) @binding(3) var<storage, read_write> cr: array<f32>;
const NN = ${n.NN}u; const NI = ${n.NI}u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = g.x;
  if (n >= NI) { return; }
  let ratio = R.ratio; let a = 1.0 - 1.0 / ratio;
  let k = ix[n]; let cur = st[k];
  st[NN + k] = cur - (cur - st[NN + k]) / ratio;   // only the previous half is written; neighbours read the current half
  ${lapPrev}
  ${spec.stick ? wgslStick(spec).retime : ''}
  _ = cr[0];
}`;
}

/** The kernel for an instrument: plates in contact (wgsl-split.js), a plate coupling (genWGSLCoupled), or plain. */
export function genWGSL(spec, grid, WG, opts = {}) {
  if (spec.contact) return genWGSLSplit(spec, grid, WG, opts);
  if (spec.coupling) return genWGSLCoupled(spec, grid, WG, opts);
  const prog = compileInstrument(spec);
  const n = opts.template ? templateNumbers('plain') : kernelNumbers('plain', { G: grid.G, NI: grid.ix.length, WG });

  const decl = perSlot(n, (m) => [
    `var k${m} = NN; var e${m} = 0.0;`,
    ...spec.carries.map((c) => `var c_${c}${m} = 0.0;`),
    ...prog.fieldRefs.map((f) => `var ${fieldId(f.name, f.dx, f.dy)}${m} = 0.0;`),
  ].join(' '), '\n  ');

  const load = perSlot(n, (m) => `{
    let n = li + ${m}u * WG;
    if (n < NI) {
      let k = ix[n]; k${m} = k; e${m} = st[2u*NN + k];
      ${spec.carries.map((c, ci) => `c_${c}${m} = cr[${ci}u*NI + n];`).join(' ')}
      ${prog.fieldRefs.map((f) => `${fieldId(f.name, f.dx, f.dy)}${m} = fld[${spec.fields.indexOf(f.name)}u*NN + k${offsetExpr(f.dx, f.dy)}];`).join('\n      ')}
    }
  }`, '\n  ');

  const save = perSlot(n, (m) => `{
    let n = li + ${m}u * WG;
    if (n < NI) { st[2u*NN + k${m}] = e${m}; ${spec.carries.map((c, ci) => `cr[${ci}u*NI + n] = c_${c}${m};`).join(' ')} }
  }`, '\n  ');

  const cell = (m) => `
    if (k${m} < NN && VAR != 2u) {
      let k = k${m};${cellForcesWGSL('k', 'G')}
      var un = 0.0;
${emit(prog.update, 'wgsl', { slot: m, helperPrefix: 'h_', indent: '      ', ramps: spec.ramps })}
      A[V + k] = un;
      e${m} = max(abs(un), e${m} * Q.edec);
      if (k == Q.mk) {
        acc += A[U + k] + 0.5 * (A[U + k - 1u] + A[U + k + 1u] + A[U + k - G] + A[U + k + G]);
        if (last) { tape[oi] = acc / (3.0 * f32(Q.K)); acc = 0.0; }
      }
    }`;

  return `// ${spec.name}: ${n.G}x${n.G} grid, ${n.NI} cells, ${n.WG} threads
${paramsStruct(spec)}
${BINDINGS_WGSL}
override VAR: u32 = 0u;
const G: u32 = ${n.G}u; const NN: u32 = ${n.NN}u; const CPN: u32 = ${n.CPN}u; const WG: u32 = ${n.WG}u; const NI: u32 = ${n.NI}u;
var<workgroup> A: array<f32, ${n.A}>;
${MATH_WGSL}
${helpersWGSL(prog)}

@compute @workgroup_size(${n.WG})
fn main(@builtin(local_invocation_index) li: u32) {
  ${decl}
  for (var m = 0u; m < CPN; m++) { let k = li + WG * m; if (k < NN) { A[k] = st[k]; A[NN + k] = st[NN + k]; } }
  ${load}
  workgroupBarrier();
  var cu = 0u; var acc = 0.0; var oi = 0u;
  ${FINGER_ON_WGSL}
  for (var s = 0u; s < Q.steps; s++) {${STEP_INPUTS_WGSL}
    let U = cu * NN; let V = (1u - cu) * NN; let last = s % Q.K == Q.K - 1u;
    ${perSlot(n, cell, '')}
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
 * Kernel for instruments with a plate coupling (src/engine/coupling.js): the von Karman stress modes, or the
 * stretching crash. Same physics per cell as genWGSL; the differences: the previous displacement lives in
 * registers (only the cell itself reads it), so workgroup memory holds one grid plus reduction space; each step
 * makes workgroup-wide sums (von Karman: the stress-mode amplitudes, then the SAV solve's dot products; stretching:
 * the dot products and sum q^2 together) and, for von Karman, stores S-weighted second differences in storage for
 * the neighbours' force stencil. Uses subgroup operations for the sums when the device has them.
 * Plates in contact (spec.contact) use genWGSLSplit instead (wgsl-split.js).
 */
export function genWGSLCoupled(spec, grid, WG, { subgroups = false, template = false } = {}) {
  if (spec.contact) throw new Error('plates in contact need the split kernel (wgsl-split.js)');
  const prog = compileInstrument(spec);
  const ST = spec.coupling.kind === 'stretch';          // local stretching (no stress modes): one sum per step
  const NA = sumsPerStep(spec), VK = `Q.${spec.coupling.strength}`;
  const n = template ? templateNumbers('coupled') : kernelNumbers('coupled', { G: grid.G, NI: grid.ix.length, WG, NA });
  const reduce = reduceWGSL(subgroups, n.NSG), stick = wgslStick(spec);
  const shell = wgslShell(spec, { was: SHELL_WAS, inverse: SHELL_INVERSE, subgroups, reduce, perSlot: (f, sep) => perSlot(n, f, sep), NSG: n.NSG });

  const decl = perSlot(n, (m) => [
    `var k${m} = IDLE; var e${m} = 0.0; var pv${m} = 0.0; var cu${m} = 0.0; var un${m} = 0.0; var ud${m} = 1.0; var gv${m} = 0.0; var q1_${m} = 0.0; var q2_${m} = 0.0; var q3_${m} = 0.0;`,
    ...spec.carries.map((c) => `var c_${c}${m} = 0.0;`),
    ...prog.fieldRefs.map((f) => `var ${fieldId(f.name, f.dx, f.dy)}${m} = 0.0;`),
  ].join(' '), '\n  ');

  const load = perSlot(n, (m) => `{
    let n = li + ${m}u * WG;
    if (n < NI) {
      let k = ix[n]; k${m} = k; e${m} = st[2u*NN + k]; pv${m} = st[NN + k];
      ${spec.carries.map((c, ci) => `c_${c}${m} = cr[${ci}u*NI + n];`).join(' ')}
    }
  }`, '\n  ');

  const save = perSlot(n, (m) => `{
    let n = li + ${m}u * WG;
    if (n < NI) { st[NN + k${m}] = pv${m}; st[2u*NN + k${m}] = e${m}; ${spec.carries.map((c, ci) => `cr[${ci}u*NI + n] = c_${c}${m};`).join(' ')} }
  }`, '\n  ');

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
      let k = k${m}; cu${m} = A[k]; ${prog.fieldRefs.map((f) => `let ${fieldId(f.name, f.dx, f.dy)}${m} = fld[${spec.fields.indexOf(f.name)}u*NN + k${offsetExpr(f.dx, f.dy)}];`).join(' ')}${cellForcesWGSL('k', 'G')}
      var un = 0.0; var ud = 1.0;
${emit(prog.update, 'wgsl', { slot: m, helperPrefix: 'h_', indent: '      ', prev: 'pv', ramps: spec.ramps })}
      un${m} = select(0.0, un, k != IDLE); ud${m} = ud;
      if (vkOn) {
        ${ST ? `gv${m} = two_r * (0.5 * (sqx(k + 1u) - sqx(k - 1u)) + 0.5 * (sqy(k + G) - sqy(k - G)));
        let gx = 0.5 * (A[k + 1u] - A[k - 1u]); let gy = 0.5 * (A[k + G] - A[k - G]); let q = ${spec.coupling.metal ? 'metal(k) * ' : ''}0.5 * (gx * gx + gy * gy);
        qs[2] += q * q;` : `gv${m} = two_r * (cyy(0u, k) + cxx(NN, k) - 2.0 * cxy(2u*NN, k));`}
        qs[0] += gv${m} * (un - pv${m}); qs[1] += ud * gv${m} * gv${m};
      }
      ${stick ? '' : `if (k == Q.mk) {
        acc += A[k] + 0.5 * (A[k - 1u] + A[k + 1u] + A[k - G] + A[k + G]);
        if (last) { tape[oi] = acc / (3.0 * f32(Q.K)); acc = 0.0; }
      }`}
    }`;
  const write = (m) => `
    if (k${m} < NN) { let k = k${m}; let un = select(0.0, un${m} - ud${m} * gv${m} * corr, k != IDLE); pv${m} = cu${m}; A[k] = un; e${m} = max(abs(un), e${m} * Q.edec); }`;

  // von Karman only: stress-mode amplitudes from the displacement, then the stress-weighted fields
  const stressPhase = `    if (vkOn) {
      // zeroed explicitly: a compiler seen in testing hoisted these out of the loop without re-zeroing
      var gp: array<f32, ${NA}>; var gs: array<f32, ${NA}>;
      for (var a = 0u; a < ${NA}u; a++) { gp[a] = 0.0; gs[a] = 0.0; }
      ${perSlot(n, stressCell, '')}
      ${reduce(NA, 'gp', 'gs')}
      var V = 0.0; for (var a = 0u; a < na; a++) { V += gs[a] * gs[a]; gs[a] *= ${VK}; }
      V *= 0.5 * ${VK};
      two_r = 2.0 / sqrt(2.0 * (V + ${VK_EPS}));
      if (s == 0u && resync) { r = sqrt(2.0 * (V + ${VK_EPS})); }
      r = min(r, ${RELAX.toFixed(1)} * sqrt(2.0 * (V + ${VK_EPS})));   // relaxation (see coupling.js)
      ${perSlot(n, weightCell, '')}
      storageBarrier(); workgroupBarrier();
    }
`;

  return `${subgroups ? 'enable subgroups;\n' : ''}// ${spec.name} with plate coupling: ${n.G}x${n.G} grid, ${n.NI} cells, ${n.WG} threads${subgroups ? ', subgroups' : ''}
${paramsStruct(spec)}
${BINDINGS_WGSL}
override VAR: u32 = 0u;
const G: u32 = ${n.G}u; const NN: u32 = ${n.NN}u; const CPN: u32 = ${n.CPN}u; const WG: u32 = ${n.WG}u; const NI: u32 = ${n.NI}u;
// the cell a thread's slot works when the cells run out: a corner, outside every outline, kept at 0. (Skipping the slot
// splits a subgroup, and NVIDIA's driver 621 then loses the barrier that follows: that subgroup runs a step behind.)
const IDLE: u32 = 2u*G + 2u;
var<workgroup> A: array<f32, ${n.NN}>;
var<workgroup> red: array<f32, ${n.RED}>;
var<workgroup> wna: u32;
${ST ? `var<workgroup> MB: array<u32, ${n.MBN}>;   // inside-cell mask, one bit per cell (from psi)${spec.coupling.metal ? `
var<workgroup> MT: array<u32, ${n.MBN}>;   // and of the cells that stretch: not the ring outside a free rim` : ''}` : ''}
${MATH_WGSL}
${ST ? stretchWGSL(spec.coupling.metal) : wgslCouplingFns()}
${stick ? stick.decl : ''}
${shell ? shell.decl : ''}
${helpersWGSL(prog)}

@compute @workgroup_size(${n.WG})
fn main(@builtin(local_invocation_index) li: u32${subgroups ? ', @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32' : ''}) {
  ${decl}
  for (var m = 0u; m < CPN; m++) { let k = li + WG * m; if (k < NN) { A[k] = st[k]; } }
  if (li == 0u) { wna = u32(st[3u*NN + 1u]); }${ST ? `
  if (li < ${n.MBN}u) { var b = 0u; for (var i = 0u; i < 32u; i++) { let n = li * 32u + i; if (n < NN && psi[n] > 0.0) { b |= 1u << i; } } MB[li] = b; }${spec.coupling.metal ? `
  if (li < ${n.MBN}u) { var b = 0u; for (var i = 0u; i < 32u; i++) { let n = li * 32u + i; if (n < NN && fld[${spec.fields.indexOf(spec.coupling.metal)}u * NN + n] > 0.0) { b |= 1u << i; } } MT[li] = b; }` : ''}` : ''}
  ${load}
  let na = workgroupUniformLoad(&wna);
  var r = st[3u*NN];
  if (li == 0u) { wna = select(0u, 1u, st[3u*NN + 2u] != ${VK}); }
  let resync = workgroupUniformLoad(&wna) == 1u;   // the strength changed since r was set: restart r from V
  var acc = 0.0; var oi = 0u;
  ${FINGER_ON_WGSL}
  let vkOn = ${VK} > 0.0 && na > 0u;${ST ? `
  var Q2 = st[3u*NN + 3u];   // sum of q^2 for the latest state (the energy V that scales g lags one step)
  if (vkOn && resync) {      // restarting r (strength changed, or a handover): V of the current state, as the CPU does
    var z0: array<f32, 3>; var z1: array<f32, 3>; z0[0] = 0.0; z0[1] = 0.0; z0[2] = 0.0; z1[0] = 0.0; z1[1] = 0.0; z1[2] = 0.0;
    ${perSlot(n, (m) => `if (k${m} < NN) { let q = sq(k${m}); z0[0] += q * q; }`, ' ')}
    ${reduce(1, 'z0', 'z1')}
    Q2 = z1[0];
    workgroupBarrier();
  }` : ''}${stick ? stick.start : ''}
  for (var s = 0u; s < Q.steps; s++) {${stick ? stepInputsWGSL(stick.force) + (shell ? shell.pre : '') + stick.hear(perSlot(n, (m) => `if (k${m} < NN) { cp[row * HW + k${m}] = (A[k${m}] - pv${m}) / (48000.0 * Q.ah); }`, ' ')) : STEP_INPUTS_WGSL}
    let last = s % Q.K == Q.K - 1u;
    let U = 0u;
    var two_r = 0.0;
    ${ST ? stretchStepWGSL(VK) : stressPhase}
    var qs: array<f32, 3>; var qt: array<f32, 3>;
    qs[0] = 0.0; qs[1] = 0.0; qs[2] = 0.0; qt[0] = 0.0; qt[1] = 0.0; qt[2] = 0.0;
    ${perSlot(n, cell, '')}
    var corr = 0.0;
    if (vkOn) {
      ${reduce(ST ? 3 : 2, 'qs', 'qt')}${ST ? `
      Q2 = qt[2];` : ''}${savUpdateWGSL}
    } else { workgroupBarrier(); }
    ${perSlot(n, write, '')}
    if (last) { oi++; }
    workgroupBarrier();
  }
  for (var m = 0u; m < CPN; m++) { let k = li + WG * m; if (k < NN) { st[k] = A[k]; } }
  ${save}
  if (li == 0u) { st[3u*NN] = r; st[3u*NN + 2u] = ${VK};${ST ? ' st[3u*NN + 3u] = Q2;' : ''}${stick ? ` ${stick.store}` : ''} }
}
`;
}
