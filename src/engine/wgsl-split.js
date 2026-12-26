/**
 * GPU kernel for two plates face to face (the hi-hat): one workgroup per plate.
 *
 * The grid is the instrument's side-by-side grid (top plate in the left half, bottom in the right; the facing cell is
 * OFF = G/2 to the right). Each workgroup keeps only its own half in workgroup memory, a window G/2 wide (wgsl-template.js
 * splitWindow), so each plate gets the resolution one whole workgroup would give a single cymbal.
 *
 * A step is genWGSLCoupled's (the stretching crash, one SAV variable per plate; a curved plate's smooth part) up to each
 * cell's prediction. Then the facing cells swap where they are and what they predict through GPU memory: write, a spin
 * barrier on an atomic counter (both workgroups must be resident at once, which WebGPU doesn't promise but every desktop
 * GPU gives two workgroups), read. From the same numbers both work out the air between the plates (src/engine/air.js: the
 * whole layer in each, its pressure and the gap in workgroup memory, the speeds through a cell's four faces kept by the
 * cell, so a face is worked out twice) and the contact, each keeping its own side. Values are exchanged as atomics, so
 * they are coherent between workgroups; the exchange area alternates between two halves by step parity, so one barrier per
 * step is enough. The counter is reset before every dispatch (runtime/src/gpu.cpp). The top plate's workgroup has the
 * sticks and the microphone (src/engine/stick.js).
 *
 * Bindings as genWGSLCoupled, plus 8: the exchange (atomic u32):
 *   [0] barrier counter, then per parity: un and cu for every cell (2 NN).
 * Behind the carries in cr, AIR_KEPT more words a cell: the air's pressure, its speed through the left, right, upper and lower
 * face, and what left at the rim. The pair's force factor is 1/(1 + s0) on both sides (the finger's local damping is
 * left out), as in C. The C engine computes the same thing in one pass (engine/c.js).
 */
import { compileInstrument, emit, fieldId } from '../lang/lang.js';
import { contactSolve } from './contact.js';
import { AIR } from './air.js';
import { wgslStick, SHELL_WAS, SHELL_INVERSE } from './stick.js';
import { wgslShell, SHELL_SHAPES } from './shell.js';
import { kernelNumbers, templateNumbers, perSlot, splitWindow } from './wgsl-template.js';
import { redFloats, BINDINGS_WGSL, paramsStruct, MATH_WGSL, stretchWGSL, helpersWGSL, stepInputsWGSL, cellForcesWGSL, FINGER_ON_WGSL, reduceWGSL, stretchStepWGSL, savUpdateWGSL } from './wgsl-common.js';

export const AIR_KEPT = 6;
const f = (v) => { const s = `${Number(v.toPrecision(9))}`; return /[.e]/.test(s) ? s : `${s}.0`; };

export const splitCounts = (grid) => {
  const half = grid.G / 2, top = [], bot = [];
  for (const k of grid.ix) ((k % grid.G) < half ? top : bot).push(k);
  return { order: Uint32Array.from(top.concat(bot)), NI0: top.length, NI1: bot.length };
};
/** Workgroup floats a split kernel needs: the window and its two masks, the pressure, the gap, the sums, the sticks and the microphone's. */
export const splitFloats = (G, WG) => { const { NW, AW } = splitWindow(G); return NW + 2 * Math.ceil(NW / 32) + AW + Math.max(AW, redFloats(SHELL_SHAPES, WG)) + redFloats(3, WG) + 460; };

export function genWGSLSplit(spec, grid, WG, { subgroups = false, template = false } = {}) {
  const prog = compileInstrument(spec), CT = spec.contact, S = spec.air;
  if (spec.coupling?.kind !== 'stretch' || !CT || !S || !spec.stick || !spec.shell || !spec.plate) throw new Error('split kernels are for two curved plates in contact, air between them, struck by a stick, with the stretching crash');
  let n;
  if (template) n = templateNumbers('split');
  else {
    const { NI0, NI1 } = splitCounts(grid);
    n = kernelNumbers('split', { G: grid.G, NI: grid.ix.length, NI0, NI1, WG });
    if (CT.offset(grid) !== n.OFF) throw new Error(`${spec.id}: the facing cells must be half the grid apart (the kernel templates say so)`);
  }
  const VK = `Q.${spec.coupling.strength}`, metal = spec.coupling.metal, NC = spec.carries.length;
  const each = (g, sep = '') => perSlot(n, g, sep);
  const reduce = reduceWGSL(subgroups, n.NSG), stick = wgslStick(spec);
  // the shell's sums go where the gap is kept, which nothing needs between a step's contact and the next exchange
  const shell = wgslShell(spec, { was: SHELL_WAS, inverse: SHELL_INVERSE, subgroups, reduce, perSlot: each, NSG: n.NSG });
  const shellPre = shell.pre.replaceAll('red[', 'H[');
  // fields are read from the global grid: offsets use the global row stride
  const offG = (dx, dy) => `${dy ? `${dy > 0 ? '+' : '-'}${Math.abs(dy)}u*GG` : ''}${dx ? `${dx > 0 ? '+' : '-'}${Math.abs(dx)}u` : ''}`;

  const decl = each((m) => [
    `var k${m} = IDLE; var kg${m} = 0u; var gp${m} = 1e9; var e${m} = 0.0; var pv${m} = 0.0; var cu${m} = 0.0; var un${m} = 0.0; var ud${m} = 1.0; var gv${m} = 0.0;`,
    `var oc${m} = 0.0; var op${m} = 0.0; var on${m} = 0.0; var ap${m} = 0.0; var vl${m} = 0.0; var vr${m} = 0.0; var vu${m} = 0.0; var vd${m} = 0.0; var bl${m} = 0.0;`,
    ...spec.carries.map((c) => `var c_${c}${m} = 0.0;`),
  ].join(' '), '\n  ');
  const kept = ['ap', 'vl', 'vr', 'vu', 'vd', 'bl'];

  // oc, op, on: the facing cell now, a step ago, and predicted. An idle slot's cell is a corner of the window: kg is its own there
  const load = each((m) => `{
    let n = li + ${m}u * WG; kg${m} = J0 * GG + 2u * GG + 2u + I0;
    if (n < cnt) {
      let kg = ix[base + n]; kg${m} = kg; k${m} = loc(kg, I0); e${m} = st[2u*NN + kg]; pv${m} = st[NN + kg];
      gp${m} = fld[${spec.fields.indexOf(S.gap)}u*NN + kg - I0]; op${m} = st[NN + kg + OFF - 2u * I0];
      ${spec.carries.map((c, ci) => `c_${c}${m} = cr[${ci}u*NI + base + n];`).join(' ')}
      ${kept.map((c, ci) => `${c}${m} = cr[${NC + ci}u*NI + base + n];`).join(' ')}
      P[air(k${m})] = ap${m};
    }
  }`, '\n  ');

  const save = each((m) => `{
    let n = li + ${m}u * WG;
    if (n < cnt) { st[NN + kg${m}] = pv${m}; st[2u*NN + kg${m}] = e${m};
      ${spec.carries.map((c, ci) => `cr[${ci}u*NI + base + n] = c_${c}${m};`).join(' ')}
      ${kept.map((c, ci) => `cr[${NC + ci}u*NI + base + n] = ${c}${m};`).join(' ')} }
  }`, '\n  ');

  const cell = (m) => `
    if (k${m} < NW) {
      let k = k${m}; let kg = kg${m}; cu${m} = A[k]; let airP = 0.0;
      ${prog.fieldRefs.map((r) => `let ${fieldId(r.name, r.dx, r.dy)}${m} = fld[${spec.fields.indexOf(r.name)}u*NN + kg${offG(r.dx, r.dy)}];`).join(' ')}${cellForcesWGSL('kg', 'GG')}
      var un = 0.0; var ud = 1.0;
${emit(prog.update, 'wgsl', { slot: m, helperPrefix: 'h_', indent: '      ', prev: 'pv', ramps: spec.ramps })}
      un${m} = select(0.0, un, k != IDLE); ud${m} = ud;
      if (vkOn) {
        gv${m} = two_r * (0.5 * (sqx(k + 1u) - sqx(k - 1u)) + 0.5 * (sqy(k + G) - sqy(k - G)));
        let gx = 0.5 * (A[k + 1u] - A[k - 1u]); let gy = 0.5 * (A[k + G] - A[k - G]); let q = ${metal ? 'metal(k) * ' : ''}0.5 * (gx * gx + gy * gy);
        qs[2] += q * q; qs[1] += ud * gv${m} * gv${m};
      }
    }`;

  // swap the facing cells' places and predictions with the other workgroup
  const exchange = `
    { let X0 = 4u + (s & 1u) * 2u * NN;
    ${each((m) => `{ atomicStore(&xb[X0 + kg${m}], bitcast<u32>(select(HELD, un${m}, ud${m} > 0.0))); atomicStore(&xb[X0 + NN + kg${m}], bitcast<u32>(cu${m})); }`, '\n    ')}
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
    ${each((m) => `{ let ko = kg${m} + OFF - 2u * I0; on${m} = bitcast<f32>(atomicLoad(&xb[X0 + ko])); oc${m} = bitcast<f32>(atomicLoad(&xb[X0 + NN + ko])); }`, '\n    ')}
    }`;

  // the air between them, then the contact. dir: which way this plate's motion opens the gap
  const gap = (m) => `H[air(k${m})] = max((gp${m} + actZ + dir * (cu${m} - oc${m})) * aUnit, ${f(AIR.least)});`;
  const airCell = (m) => `
    { let k = k${m}; let a = air(k); let h = H[a]; let p0 = ap${m};
      // (past the kept part's edge an index comes round to the other rim: what is outside counts as 0)
      let mr = inside(k + 1u); let ml = inside(k - 1u); let md = inside(k + G); let mu = inside(k - G);
      let fr = face(vr${m}, mr * P[a + 1u] - p0, h, H[a + 1u], mr); let fl = face(vl${m}, p0 - ml * P[a - 1u], h, H[a - 1u], ml);
      let fd = face(vd${m}, md * P[a + AW] - p0, h, H[a + AW], md); let fu = face(vu${m}, p0 - mu * P[a - AW], h, H[a - AW], mu);
      vr${m} = fr.x; vl${m} = fl.x; vd${m} = fd.x; vu${m} = fu.x;
      let shut = (dir * ((cu${m} - pv${m}) - (oc${m} - op${m})) + actV) * aRate;
      let ins = select(0.0, 1.0, k != IDLE);
      ap${m} = ins * max(p0 - aStiff / h * ((fr.y - fl.y + fd.y - fu.y) * aCells + shut), ${f(AIR.floor)});
      if (last) { bl${m} = Q.${S.blow} * ins * ((1.0 - mr) * fr.y - (1.0 - ml) * fl.y + (1.0 - md) * fd.y - (1.0 - mu) * fu.y); }
      let push = dir * Q.${S.force} * ap${m};
      if (ud${m} > 0.0) { un${m} += push; }
      if (gp${m} < ${f(CT.within ?? 1e8)}) {
        let ot = select(on${m} - push, 0.0, on${m} == HELD);   // (the other's air is the same, the other way)
        let F = contactF(gp${m} + actZ + dir * (un${m} - ot), -(gp${m} + actZ + dir * (cu${m} - oc${m})), 2.0 * udc, Q.${CT.K}, Q.${CT.visc});
        if (F > 0.0) { let t = un${m} + dir * udc * F; un${m} = t - Q.${CT.friction} * (t - cu${m}); }
      }
      op${m} = oc${m};
      if (vkOn) { qs[0] += gv${m} * (un${m} - pv${m}); }
    }`;

  const write = (m) => `
    { let k = k${m}; let un = select(0.0, un${m} - ud${m} * gv${m} * corr, k != IDLE); pv${m} = cu${m}; A[k] = un; P[air(k)] = ap${m}; e${m} = max(abs(un), e${m} * Q.edec); }`;

  // the top plate's: each cell's speed with the facing one's, their mean, half their difference, and what left at the rim
  const speeds = each((m) => `{ let c = row * HW + k${m} - PAD * G; let x = cu${m} - pv${m} + select(0.0, actV, k${m} != IDLE); let y = oc${m} - op${m}; let per = 1.0 / (48000.0 * Q.ah);
        cp[c] = 0.5 * (x + y) * per; cp[c + EN + EN / 4u] = 0.5 * (x - y) * per; cp[c + 2u * EN + EN / 4u] = bl${m} * per; }`, ' ');

  const bits = (name, test) => `if (li < ${n.MBN}u) { var b = 0u; for (var i = 0u; i < 32u; i++) { let l = li * 32u + i; if (l < NW && ${test} > 0.0) { b |= 1u << i; } } ${name}[li] = b; }`;
  const at = '(l / G + J0) * GG + (l % G) + I0';
  return `${subgroups ? 'enable subgroups;\n' : ''}// ${spec.name}: two plates face to face, one workgroup each: ${n.GG}x${n.GG} grid, windows ${n.G} wide, ${n.NI0}+${n.NI1} cells, ${n.WG} threads${subgroups ? ', subgroups' : ''}
${paramsStruct(spec)}
${BINDINGS_WGSL}
@group(0) @binding(8) var<storage, read_write> xb: array<atomic<u32>>;
override VAR: u32 = 0u;
const GG: u32 = ${n.GG}u; const G: u32 = ${n.G}u; const NN: u32 = ${n.NN}u; const NW: u32 = ${n.NW}u; const J0: u32 = ${n.J0}u; const OFF: u32 = ${n.OFF}u;
const WG: u32 = ${n.WG}u; const NI: u32 = ${n.NI}u; const NI0: u32 = ${n.NI0}u; const NI1: u32 = ${n.NI1}u;
const PAD: u32 = ${n.PAD}u; const CROP: u32 = ${n.CROP}u; const AW: u32 = G - 2u * CROP; const ROWS: u32 = G + 2u * PAD;
// the cell a thread's slot works when the cells run out: a corner, outside every outline, kept at 0 (as genWGSLCoupled's)
const IDLE: u32 = 2u*G + 2u;
const HELD: f32 = 1e30;   // what a cell held fast sends for its prediction
var<workgroup> A: array<f32, ${n.NW}>;
var<workgroup> P: array<f32, ${n.AW}>;    // the air's pressure (0 outside)
var<workgroup> H: array<f32, ${n.HN}>;    // the gap (m); between steps, room for sums
var<workgroup> red: array<f32, ${n.RED}>;
var<workgroup> wna: u32;
var<workgroup> MB: array<u32, ${n.MBN}>;   // inside-cell mask of the window, one bit per cell${metal ? `
var<workgroup> MT: array<u32, ${n.MBN}>;   // and of the cells that stretch: not the ring outside a free rim` : ''}

fn loc(kg: u32, I0: u32) -> u32 { return (kg / GG - J0) * G + (kg % GG - I0); }
fn air(k: u32) -> u32 { return (k / G - CROP) * AW + (k % G - CROP); }
${MATH_WGSL}
${stretchWGSL(metal)}
${contactSolve('wgsl', CT)}
${stick.decl}
${shell.decl}
// the air's speed through a face after a step, and times the gap there. dp: the pressure's rise along it; hk: the gap in
// the cell, hn in the next, which is one (mn: 1) or the room outside (0)
fn face(was: f32, dp: f32, hk: f32, hn: f32, mn: f32) -> vec2f {
  let half = 0.5 * Q.${S.cell} + Q.${S.slit}; let he = select(hk, 0.5 * (hk + hn), mn > 0.0);
  let go = Q.ah / (${f(AIR.density)} * select(half, Q.${S.cell}, mn > 0.0));
  let v = (was - dp * go) / (1.0 + Q.ah * ${f(12 * AIR.viscosity / AIR.density)} / (he * he) + (1.0 - mn) * (0.5 * Q.ah / half) * abs(was));
  return vec2f(v, v * he);
}
${helpersWGSL(prog)}

@compute @workgroup_size(${n.WG})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u${subgroups ? ', @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32' : ''}) {
  let p = wid.x; let I0 = p * G; let base = select(0u, NI0, p == 1u); let cnt = select(NI0, NI1, p == 1u);
  let SB = 3u*NN + 4u*p;          // this plate's coupling state: r, na, strength r was set for, sum q^2
  let dir = select(1.0, -1.0, p == 1u);
  let aUnit = ${f(1e-3 / S.unit)}; let aCells = 1.0 / Q.${S.cell}; let aStiff = Q.ah * ${f(AIR.stiff)}; let aRate = aUnit / Q.ah; let udc = 1.0 / (1.0 + Q.s0);
  ${decl}
  for (var l = li; l < NW; l += WG) { A[l] = st[${at}]; }
  for (var l = li; l < ${n.AW}u; l += WG) { P[l] = 0.0; }
  if (li == 0u) { wna = u32(st[SB + 1u]); }
  ${bits('MB', `psi[${at}]`)}${metal ? `
  ${bits('MT', `fld[${spec.fields.indexOf(metal)}u * NN + ${at}]`)}` : ''}
  workgroupBarrier();
  ${load}
  let na = workgroupUniformLoad(&wna);
  var r = st[SB];
  if (li == 0u) { wna = select(0u, 1u, st[SB + 2u] != ${VK}); }
  let resync = workgroupUniformLoad(&wna) == 1u;
  var oi = 0u;
  ${FINGER_ON_WGSL}
  let vkOn = ${VK} > 0.0 && na > 0u;
  var Q2 = st[SB + 3u];
  if (vkOn && resync) {
    var z0: array<f32, 3>; var z1: array<f32, 3>; z0[0] = 0.0; z0[1] = 0.0; z0[2] = 0.0; z1[0] = 0.0; z1[1] = 0.0; z1[2] = 0.0;
    ${each((m) => `{ let q = sq(k${m}); z0[0] += q * q; }`, ' ')}
    ${reduce(1, 'z0', 'z1')}
    Q2 = z1[0];
    workgroupBarrier();
  }${stick.start}
  for (var s = 0u; s < Q.steps; s++) {${stepInputsWGSL(stick.force)}${shellPre}
    let last = s % Q.K == Q.K - 1u;
    let U = 0u;
    var two_r = 0.0;
    ${stretchStepWGSL(VK)}
    var qs: array<f32, 3>; var qt: array<f32, 3>;
    qs[0] = 0.0; qs[1] = 0.0; qs[2] = 0.0; qt[0] = 0.0; qt[1] = 0.0; qt[2] = 0.0;
    ${each(cell)}
    ${exchange}
    if (p == 0u) {${stick.hear(speeds)}
    }
    ${each(gap, ' ')}
    workgroupBarrier();
    ${each(airCell)}
    var corr = 0.0;
    if (vkOn) {
      ${reduce(3, 'qs', 'qt')}
      Q2 = qt[2];${savUpdateWGSL}
    } else { workgroupBarrier(); }
    ${each(write)}
    if (last) { oi++; }
    workgroupBarrier();
  }
  for (var l = li; l < NW; l += WG) { st[${at}] = A[l]; }
  ${save}
  if (li == 0u) { st[SB] = r; st[SB + 2u] = ${VK}; st[SB + 3u] = Q2; if (p == 0u) { ${stick.store} } }
}
`;
}
