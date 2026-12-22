/**
 * GPU kernel for two plates in contact (the hi-hat): one workgroup per plate.
 *
 * The grid is the instrument's side-by-side grid (top plate in the left half,
 * bottom in the right; the facing cell is OFF = G/2 to the right). Each
 * workgroup keeps only its own half, a GW wide window (GW = G/2, rows from
 * G/4 - SPLIT_PAD, GW + 2 SPLIT_PAD of them), in workgroup memory, so each plate gets the resolution one whole
 * workgroup would give a single cymbal.
 *
 * Each step: update every cell (as genWGSLCoupled, stretching crash, one SAV
 * variable per plate), then the cells that face each other swap their
 * predicted displacement through GPU memory: write, a spin barrier on an
 * atomic counter (both workgroups must be resident at once, which WebGPU
 * doesn't promise but every desktop GPU gives two workgroups), read, and
 * both workgroups apply the same pair update (squeeze film, contact, rubbing;
 * pairUpdate) from the same numbers, each keeping its own side. Values are
 * exchanged as atomics, so they are coherent between workgroups; the exchange
 * area alternates between two halves by step parity, so one barrier per step
 * is enough. The counter is reset before every dispatch (gpu.js).
 *
 * Bindings as genWGSLCoupled, plus 8: the exchange (atomic u32):
 *   [0] barrier counter, then per parity: un and cu for every cell (2 NN).
 * The pair's force factor is 1/(1 + s0) on both sides (the finger's local damping is left out), as in C.
 * The C engine computes the same thing in one pass (engine/c.js, contact).
 */
import { compileInstrument, emit, fieldId } from '../lang/lang.js';
import { contactSolve, shutShare } from './contact.js';
import { kernelNumbers, templateNumbers, perSlot, SPLIT_PAD } from './wgsl-template.js';
import { redFloats, BINDINGS_WGSL, paramsStruct, MATH_WGSL, STRETCH_WGSL, helpersWGSL, STEP_INPUTS_WGSL, cellForcesWGSL, FINGER_ON_WGSL, reduceWGSL, stretchStepWGSL, savUpdateWGSL } from './wgsl-common.js';

export const splitCounts = (grid) => {
  const half = grid.G / 2, top = [], bot = [];
  for (const k of grid.ix) ((k % grid.G) < half ? top : bot).push(k);
  return { order: Uint32Array.from(top.concat(bot)), NI0: top.length, NI1: bot.length };
};
/** Workgroup floats a split kernel needs: the window, the reduction, the mask bits. */
export const splitFloats = (G, WG) => (G / 2) * (G / 2 + 2 * SPLIT_PAD) * (1 + 1 / 32) + redFloats(3, WG) + 8;

export function genWGSLSplit(spec, grid, WG, { subgroups = false, template = false } = {}) {
  const prog = compileInstrument(spec), CT = spec.contact;
  if (spec.coupling?.kind !== 'stretch' || !CT) throw new Error('split kernels are for plates in contact with the stretching crash');
  let n;
  if (template) n = templateNumbers('split');
  else {
    const { NI0, NI1 } = splitCounts(grid);
    n = kernelNumbers('split', { G: grid.G, NI: grid.ix.length, NI0, NI1, WG });
    if (CT.offset(grid) !== n.OFF) throw new Error(`${spec.id}: the facing cells must be half the grid apart (the kernel templates say so)`);
  }
  const GAPI = spec.fields.indexOf(CT.field), VK = `Q.${spec.coupling.strength}`;
  const reduce = reduceWGSL(subgroups, n.NSG);
  // fields are read from the global grid: offsets use the global row stride
  const offG = (dx, dy) => `${dy ? `${dy > 0 ? '+' : '-'}${Math.abs(dy)}u*GG` : ''}${dx ? `${dx > 0 ? '+' : '-'}${Math.abs(dx)}u` : ''}`;
  const Q = (n) => `Q.${n}`;

  const decl = perSlot(n, (m) => [
    `var k${m} = NW; var kg${m} = NN; var pr${m} = 0u; var e${m} = 0.0; var pv${m} = 0.0; var cu${m} = 0.0; var un${m} = 0.0; var ud${m} = 1.0; var gv${m} = 0.0; var gp${m} = 1e9;`,
    ...spec.carries.map((c) => `var c_${c}${m} = 0.0;`),
    ...prog.fieldRefs.map((f) => `var ${fieldId(f.name, f.dx, f.dy)}${m} = 0.0;`),
  ].join(' '), '\n  ');

  // pr: 1 = top cell facing an inside bottom cell, 2 = bottom cell faced by a top one
  const load = perSlot(n, (m) => `{
    let n = li + ${m}u * WG;
    if (n < cnt) {
      let kg = ix[base + n]; kg${m} = kg; k${m} = loc(kg, I0); e${m} = st[2u*NN + kg]; pv${m} = st[NN + kg];
      if (p == 0u) { gp${m} = fld[${GAPI}u*NN + kg]; if (gp${m} < 1e8 && psi[kg + ${n.OFF}u] > 0.0) { pr${m} = 1u; } }
      else if (kg >= ${n.OFF}u) { gp${m} = fld[${GAPI}u*NN + kg - ${n.OFF}u]; if (gp${m} < 1e8 && psi[kg - ${n.OFF}u] > 0.0) { pr${m} = 2u; } }
      ${spec.carries.map((c, ci) => `c_${c}${m} = cr[${ci}u*NI + base + n];`).join(' ')}
      ${prog.fieldRefs.map((f) => `${fieldId(f.name, f.dx, f.dy)}${m} = fld[${spec.fields.indexOf(f.name)}u*NN + kg${offG(f.dx, f.dy)}];`).join('\n      ')}
    }
  }`, '\n  ');

  const save = perSlot(n, (m) => `{
    let n = li + ${m}u * WG;
    if (n < cnt) { st[NN + kg${m}] = pv${m}; st[2u*NN + kg${m}] = e${m}; ${spec.carries.map((c, ci) => `cr[${ci}u*NI + base + n] = c_${c}${m};`).join(' ')} }
  }`, '\n  ');

  const cell = (m) => `
    if (k${m} < NW) {
      let k = k${m}; let kg = kg${m}; cu${m} = A[k];${cellForcesWGSL('kg', 'GG')}
      var un = 0.0; var ud = 1.0;
${emit(prog.update, 'wgsl', { slot: m, helperPrefix: 'h_', indent: '      ', prev: 'pv', ramps: spec.ramps })}
      un${m} = un; ud${m} = ud;
      if (vkOn) {
        gv${m} = two_r * (0.5 * (sqx(k + 1u) - sqx(k - 1u)) + 0.5 * (sqy(k + G) - sqy(k - G)));
        let gx = 0.5 * (A[k + 1u] - A[k - 1u]); let gy = 0.5 * (A[k + G] - A[k - G]); let q = 0.5 * (gx * gx + gy * gy);
        qs[2] += q * q; qs[1] += ud * gv${m} * gv${m};
      }
      if (kg == Q.mk) {
        acc += A[k] + 0.5 * (A[k - 1u] + A[k + 1u] + A[k - G] + A[k + G]);
        if (last) { tape[oi] = acc / (3.0 * f32(Q.K)); acc = 0.0; }
      }
    }`;

  // swap the facing cells' predictions with the other workgroup
  // (skipped for a whole batch when the page knows the cymbals are too far apart to touch: Q.cx = 0)
  const exchange = `
    if (Q.cx > 0.5) {
    let X0 = 4u + (s & 1u) * 2u * NN; let udc = 1.0 / (1.0 + Q.s0);
    ${perSlot(n, (m) => `if (pr${m} != 0u) { atomicStore(&xb[X0 + kg${m}], bitcast<u32>(un${m})); atomicStore(&xb[X0 + NN + kg${m}], bitcast<u32>(cu${m})); }`, '\n    ')}
    storageBarrier(); workgroupBarrier();
    if (li == 0u) {
      atomicAdd(&xb[0], 1u);
      // WebGPU doesn't promise the two workgroups run at the same time (a software GPU may run them in turn): if
      // the other never comes, give up waiting for the rest of this batch (xb[1]) rather than hold up the GPU
      var spin = 0u;
      loop {
        if (atomicLoad(&xb[0]) >= 2u * (s + 1u) || atomicLoad(&xb[1]) != 0u) { break; }
        spin++; if (spin > 20000000u) { atomicStore(&xb[1], 1u); break; }
      }
    }
    workgroupBarrier(); storageBarrier();
    ${perSlot(n, (m) => `if (pr${m} != 0u) {   // one call site per slot (top or bottom of the pair): half the code, fewer registers
      let isT = pr${m} == 1u; let ko = select(kg${m} - ${n.OFF}u, kg${m} + ${n.OFF}u, isT);
      let po = bitcast<f32>(atomicLoad(&xb[X0 + ko])); let pc = bitcast<f32>(atomicLoad(&xb[X0 + NN + ko]));
      let r2 = pairUpdate(select(po, un${m}, isT), select(un${m}, po, isT), select(pc, cu${m}, isT), select(cu${m}, pc, isT), gp${m}, udc, actZ);
      un${m} = select(r2.y, r2.x, isT);
    }`, '\n    ')}
    }
    ${perSlot(n, (m) => `if (k${m} < NW && vkOn) { qs[0] += gv${m} * (un${m} - pv${m}); }`, ' ')}`;

  const write = (m) => `
    if (k${m} < NW) { let k = k${m}; let un = un${m} - ud${m} * gv${m} * corr; pv${m} = cu${m}; A[k] = un; e${m} = max(abs(un), e${m} * Q.edec); }`;

  return `${subgroups ? 'enable subgroups;\n' : ''}// ${spec.name}: two plates in contact, one workgroup each: ${n.GG}x${n.GG} grid, ${n.G}x${n.G} windows, ${n.NI0}+${n.NI1} cells, ${n.WG} threads${subgroups ? ', subgroups' : ''}
${paramsStruct(spec)}
${BINDINGS_WGSL}
@group(0) @binding(8) var<storage, read_write> xb: array<atomic<u32>>;
override VAR: u32 = 0u;
const GG: u32 = ${n.GG}u; const G: u32 = ${n.G}u; const NN: u32 = ${n.NN}u; const NW: u32 = ${n.NW}u; const J0: u32 = ${n.J0}u;
const WG: u32 = ${n.WG}u; const NI: u32 = ${n.NI}u; const NI0: u32 = ${n.NI0}u; const NI1: u32 = ${n.NI1}u;
var<workgroup> A: array<f32, ${n.NW}>;
var<workgroup> red: array<f32, ${n.RED}>;
var<workgroup> wna: u32;
var<workgroup> MB: array<u32, ${n.MBN}>;   // inside-cell mask of the window, one bit per cell

fn loc(kg: u32, I0: u32) -> u32 { return (kg / GG - J0) * G + (kg % GG - I0); }
${MATH_WGSL}
${STRETCH_WGSL}
${contactSolve('wgsl', CT)}
// one facing pair, top value t and bottom b (predicted), ct, cb (now): squeeze film, contact, rubbing (as engine/c.js)
fn pairUpdate(ut: f32, ub: f32, ct: f32, cb: f32, gp: f32, ud: f32, actZ: f32) -> vec2f {
  var t = ut; var b = ub;
  let shut = ${shutShare('wgsl', CT)}; let loose = 1.0 - shut;   // shut: held stiffer, no film, no rubbing (contact.js)
  let hs = max(gp + actZ + t - b, ${Q(CT.squeezeMin)}); let eta = min(0.5, ${Q(CT.squeeze)} * loose / (hs * hs * hs));
  let sqd = 0.5 * eta * ((t - ct) - (b - cb)); t -= sqd; b += sqd;
  let F = contactF(gp + actZ + t - b, -(gp + actZ + ct - cb), 2.0 * ud, ${Q(CT.K)} * (1.0 + ${(CT.shutK - 1).toFixed(1)} * shut), ${Q(CT.visc)} * loose);
  if (F > 0.0) {
    let at = t + ud * F; let ab = b - ud * F;
    let rub = ${Q(CT.friction)} * loose; t = at - rub * (at - ct); b = ab - rub * (ab - cb);
  }
  return vec2f(t, b);
}
${helpersWGSL(prog)}

@compute @workgroup_size(${n.WG})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u${subgroups ? ', @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32' : ''}) {
  let p = wid.x; let I0 = p * G; let base = select(0u, NI0, p == 1u); let cnt = select(NI0, NI1, p == 1u);
  let SB = 3u*NN + 4u*p;          // this plate's coupling state: r, na, strength r was set for, sum q^2
  ${decl}
  for (var l = li; l < NW; l += WG) { A[l] = st[(l / G + J0) * GG + (l % G) + I0]; }
  if (li == 0u) { wna = u32(st[SB + 1u]); }
  if (li < ${n.MBN}u) { var b = 0u; for (var i = 0u; i < 32u; i++) { let l = li * 32u + i; if (l < NW && psi[(l / G + J0) * GG + (l % G) + I0] > 0.0) { b |= 1u << i; } } MB[li] = b; }
  ${load}
  let na = workgroupUniformLoad(&wna);
  var r = st[SB];
  if (li == 0u) { wna = select(0u, 1u, st[SB + 2u] != ${VK}); }
  let resync = workgroupUniformLoad(&wna) == 1u;
  var acc = 0.0; var oi = 0u;
  ${FINGER_ON_WGSL}
  let vkOn = ${VK} > 0.0 && na > 0u;
  var Q2 = st[SB + 3u];
  if (vkOn && resync) {
    var z0: array<f32, 3>; var z1: array<f32, 3>; z0[0] = 0.0; z0[1] = 0.0; z0[2] = 0.0; z1[0] = 0.0; z1[1] = 0.0; z1[2] = 0.0;
    ${perSlot(n, (m) => `if (k${m} < NW) { let q = sq(k${m}); z0[0] += q * q; }`, ' ')}
    ${reduce(1, 'z0', 'z1')}
    Q2 = z1[0];
    workgroupBarrier();
  }
  for (var s = 0u; s < Q.steps; s++) {${STEP_INPUTS_WGSL}
    let last = s % Q.K == Q.K - 1u;
    let U = 0u;
    var two_r = 0.0;
    ${stretchStepWGSL(VK)}
    var qs: array<f32, 3>; var qt: array<f32, 3>;
    qs[0] = 0.0; qs[1] = 0.0; qs[2] = 0.0; qt[0] = 0.0; qt[1] = 0.0; qt[2] = 0.0;
    ${perSlot(n, cell, '')}
    ${exchange}
    var corr = 0.0;
    if (vkOn) {
      ${reduce(3, 'qs', 'qt')}
      Q2 = qt[2];${savUpdateWGSL}
    } else { workgroupBarrier(); }
    ${perSlot(n, write, '')}
    if (last) { oi++; }
    workgroupBarrier();
  }
  for (var l = li; l < NW; l += WG) { st[(l / G + J0) * GG + (l % G) + I0] = A[l]; }
  ${save}
  if (li == 0u) { st[SB] = r; st[SB + 2u] = ${VK}; st[SB + 3u] = Q2; }
}
`;
}
