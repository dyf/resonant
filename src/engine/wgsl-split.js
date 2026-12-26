/**
 * GPU kernel for two plates face to face (the hi-hat), both in one workgroup.
 *
 * The grid is the instrument's side-by-side grid (top plate in the left half, bottom in the right; the facing cell is
 * OFF = G/2 to the right). The workgroup keeps a window round each (wgsl-template.js splitWindow), the bottom one's NW words
 * behind the top one's, and each thread works facing pairs of cells: a slot is a pair, its top cell's registers named t,
 * its bottom one's b. (With a workgroup for each plate, as this was, they met through the GPU's memory every step: a third
 * of the time, however it was done.)
 *
 * A step: the air between them (src/engine/air.js; its pressure in workgroup memory, its speed through the four faces of a
 * cell kept by the cell, so each face is worked out twice), then genWGSLCoupled's for each plate (the stretching crash, one
 * SAV variable per plate; the curved plate's smooth part), and the contact between the predictions before the sums. The
 * microphone and the sticks, which land on the top plate, are src/engine/stick.js.
 *
 * Bindings as genWGSLCoupled. Behind the carries in cr, AIR_KEPT more words a cell (the top ones' used): the air's pressure,
 * its speed through the left, right, upper and lower face, and what left at the rim. The pair's force factor is 1/(1 + s0) on
 * both sides (the finger's local damping is left out), as in C. The C engine computes the same thing (engine/c.js).
 */
import { compileInstrument, emit, fieldId } from '../lang/lang.js';
import { contactSolve } from './contact.js';
import { AIR } from './air.js';
import { wgslStick, SHELL_WAS, SHELL_INVERSE } from './stick.js';
import { wgslShellPair } from './shell.js';
import { kernelNumbers, templateNumbers, perSlot } from './wgsl-template.js';
import { BINDINGS_WGSL, paramsStruct, MATH_WGSL, stretchWGSL, near, nearWGSL, maskWGSL, MASK_WGSL, stretchCellWGSL, helpersWGSL, stepInputsWGSL, cellForcesWGSL, FINGER_ON_WGSL, reduceWGSL, stretchStepWGSL, savUpdateWGSL } from './wgsl-common.js';

export const AIR_KEPT = 6;
const f = (v) => { const s = `${Number(v.toPrecision(9))}`; return /[.e]/.test(s) ? s : `${s}.0`; };

export const splitCounts = (grid) => {
  const half = grid.G / 2, top = [], bot = [];
  for (const k of grid.ix) ((k % grid.G) < half ? top : bot).push(k);
  return { order: Uint32Array.from(top.concat(bot)), NI0: top.length, NI1: bot.length };
};
/** Workgroup floats a split kernel needs: the windows and their masks, the pressure, the sums, the sticks and the microphone's. */
export const splitFloats = (G, WG) => { const n = kernelNumbers('split', { G, WG }); return 2 * n.NW + 2 * n.MBN + n.HN + n.RED + 490; };

export function genWGSLSplit(spec, grid, WG, { subgroups = false, template = false } = {}) {
  const prog = compileInstrument(spec), CT = spec.contact, S = spec.air;
  if (spec.coupling?.kind !== 'stretch' || !spec.coupling.metal || !CT || !S || !spec.stick || !spec.shell || !spec.plate) throw new Error('split kernels are for two curved plates in contact, air between them, struck by a stick, with the stretching crash');
  let n;
  if (template) n = templateNumbers('split');
  else {
    const { NI0, NI1 } = splitCounts(grid);
    n = kernelNumbers('split', { G: grid.G, NI: grid.ix.length, NI0, WG });
    if (CT.offset(grid) !== n.OFF || NI0 !== NI1) throw new Error(`${spec.id}: the facing cells must be half the grid apart (the kernel templates say so)`);
  }
  const VK = `Q.${spec.coupling.strength}`, NC = spec.carries.length, gapAt = `fld[${spec.fields.indexOf(S.gap)}u*NN + kg`;
  const each = (g, sep = '') => perSlot(n, g, sep), both = (g, sep = '') => each((m) => g(`${m}t`, 0) + sep + g(`${m}b`, 1), sep);
  const reduce = reduceWGSL(subgroups, n.NSG), stick = wgslStick(spec);
  // each plate's own SAV words, named _t and _b
  const own = (code, w) => code.replace(/\b(r|Q2|two_r|corr)\b/g, w ? '$1_b' : '$1_t').replace(/qt\[(\d)\]/g, (_, i) => `qt[${+i + 3 * w}]`);
  const plates = (code) => own(code, 0) + own(code, 1);
  // fields are read from the global grid: offsets use the global row stride
  const offG = (dx, dy) => `${dy ? `${dy > 0 ? '+' : '-'}${Math.abs(dy)}u*GG` : ''}${dx ? `${dx > 0 ? '+' : '-'}${Math.abs(dx)}u` : ''}`;
  const kept = ['ap', 'vl', 'vr', 'vu', 'vd', 'bl'], faces = [['r', '+ 1u', 1, 0], ['l', '- 1u', -1, 0], ['d', '+ G', 0, 1], ['u', '- G', 0, -1]];
  // how much further apart than at rest slot m's plates are, at a neighbour
  const open = (m, x, y) => `${near(`${m}t`)(x, y)} - ${near(`${m}b`)(x, y)}`;

  const decl = `${each((m) => [`var gp${m} = 1e9;`, ...faces.map(([a]) => `var g${a}${m} = 1e9;`), ...kept.map((c) => `var ${c}${m} = 0.0;`), `var at${m} = IDLE | (air(IDLE) << 16u);`].join(' '), '\n  ')}
  ${both((m, w) => [`var e${m} = 0.0; var pv${m} = 0.0; var un${m} = 0.0; var gv${m} = 0.0;`,
    ...spec.carries.map((c) => `var c_${c}${m} = 0.0;`)].join(' '), '\n  ')}`;

  const load = each((m) => `{
    let n = li + ${m}u * WG;
    if (n < NI0) {
      let kg = ix[n]; let k = (kg / GG - J0) * G + kg % GG;
      gp${m} = ${gapAt}]; gr${m} = ${gapAt} + 1u]; gl${m} = ${gapAt} - 1u]; gd${m} = ${gapAt} + GG]; gu${m} = ${gapAt} - GG];
      ${kept.map((c, ci) => `${c}${m} = cr[${NC + ci}u*NI + n];`).join(' ')}
      ${[0, 1].map((w) => { const q = `${m}${w ? 'b' : 't'}`, at = w ? 'kg + OFF' : 'kg', i = w ? 'NI0 + n' : 'n'; return `e${q} = st[2u*NN + ${at}]; pv${q} = st[NN + ${at}]; ${spec.carries.map((c, ci) => `c_${c}${q} = cr[${ci}u*NI + ${i}];`).join(' ')}`; }).join('\n      ')}
      at${m} = k | (air(k) << 16u); P[air(k)] = ap${m};
    }
  }`, '\n  ');
  const save = each((m) => `{
    let n = li + ${m}u * WG;
    if (n < NI0) {
      ${kept.map((c, ci) => `cr[${NC + ci}u*NI + n] = ${c}${m};`).join(' ')}
      ${[0, 1].map((w) => { const q = `${m}${w ? 'b' : 't'}`, i = w ? 'NI0 + n' : 'n'; return `st[NN + kg${q}] = pv${q}; st[2u*NN + kg${q}] = e${q}; ${spec.carries.map((c, ci) => `cr[${ci}u*NI + ${i}] = c_${c}${q};`).join(' ')}`; }).join('\n      ')}
    }
  }`, '\n  ');

  // the gap (m) at a cell of the top plate's window whose rest gap is g
  const airCell = (m) => `
    { let a = pa${m}; let p0 = ap${m}; let h = gapNow(gp${m}, actZ, ${open(m, 0, 0)});
      // (past the kept part's edge an index comes round to the other rim: what is outside counts as 0)
      ${faces.map(([a], i) => `let m${a} = bit(mask${m}, ${i + 5}u);`).join(' ')}
      ${faces.map(([a, o, x, y]) => { const q = `m${a} * P[a ${o.replace('G', 'AW')}]`; return `let f${a} = face(v${a}${m}, ${a === 'r' || a === 'd' ? `${q} - p0` : `p0 - ${q}`}, h, gapNow(g${a}${m}, actZ, ${open(m, x, y)}), m${a}); v${a}${m} = f${a}.x;`; }).join('\n      ')}
      let shut = ((${near(`${m}t`)(0, 0)} - pv${m}t) - (${near(`${m}b`)(0, 0)} - pv${m}b) + actV) * aRate; let ins = select(0.0, 1.0, k${m}t != IDLE);
      ap${m} = ins * max(p0 - aStiff / h * ((fr.y - fl.y + fd.y - fu.y) * aCells + shut), ${f(AIR.floor)});
      if (last) { bl${m} = Q.${S.blow} * ins * ((1.0 - mr) * fr.y - (1.0 - ml) * fl.y + (1.0 - md) * fd.y - (1.0 - mu) * fu.y); }
    }`;
  const cell = (m, w) => `
    {
      let k = k${m}; let kg = kg${m}; let airP = ${w ? '-' : ''}Q.${S.force} * ap${m.slice(0, -1)};
      ${prog.fieldRefs.map((r) => `let ${fieldId(r.name, r.dx, r.dy)}${m} = fld[${spec.fields.indexOf(r.name)}u*NN + kg${offG(r.dx, r.dy)}];`).join(' ')}${cellForcesWGSL('kg', 'GG')}
      var un = 0.0; var ud = 1.0;
${emit(prog.update, 'wgsl', { slot: m, helperPrefix: 'h_', indent: '      ', prev: 'pv', ramps: spec.ramps, near: near(m) })}
      un${m} = select(0.0, un, k != IDLE${w ? ' + NW' : ''}); ud${m} = ud;
      if (vkOn) {
        ${stretchCellWGSL(m, `two_r_${w ? 'b' : 't'}`, `mask${m.slice(0, -1)}`)}
        qs[${2 + 3 * w}] += q * q; qs[${1 + 3 * w}] += ud * gv${m} * gv${m};
      }
    }`;
  const contact = (m) => `
    if (gp${m} < ${f(CT.within ?? 1e8)}) {
      let F = contactF(gp${m} + actZ + un${m}t - un${m}b, -(gp${m} + actZ + ${open(m, 0, 0)}), 2.0 * udc, Q.${CT.K}, Q.${CT.visc});
      if (F > 0.0) { let t = un${m}t + udc * F; let b = un${m}b - udc * F; un${m}t = t - Q.${CT.friction} * (t - ${near(`${m}t`)(0, 0)}); un${m}b = b - Q.${CT.friction} * (b - ${near(`${m}b`)(0, 0)}); }
    }
    if (vkOn) { qs[0] += gv${m}t * (un${m}t - pv${m}t); qs[3] += gv${m}b * (un${m}b - pv${m}b); gv${m}t *= ud${m}t; gv${m}b *= ud${m}b; }`;
  const write = (m, w) => `
    { let k = k${m}; let un = select(0.0, un${m} - gv${m} * corr_${w ? 'b' : 't'}, k != IDLE${w ? ' + NW' : ''}); pv${m} = A[k]; A[k] = un; e${m} = max(abs(un), e${m} * Q.edec); }`;
  const pressure = each((m) => `P[pa${m}] = ap${m};`, ' ');

  // each cell's speed with the facing one's: their mean, half their difference, and what left at the rim
  const speeds = each((m) => `{ let c = row * HW + k${m}t - PAD * G; let x = A[k${m}t] - pv${m}t + select(0.0, actV, k${m}t != IDLE); let y = A[k${m}b] - pv${m}b; let per = 1.0 / (48000.0 * Q.ah);
        cp[c] = 0.5 * (x + y) * per; cp[c + EN + EN / 4u] = 0.5 * (x - y) * per; cp[c + 2u * EN + EN / 4u] = bl${m} * per; }`, ' ');

  const bits = (name, test) => `if (li < ${n.MBN}u) { var b = 0u; for (var i = 0u; i < 32u; i++) { let l = li * 32u + i; if (l < NW && ${test} > 0.0) { b |= 1u << i; } } ${name}[li] = b; }`;
  const at = '(l / G + J0) * GG + l % G';
  return `${subgroups ? 'enable subgroups;\n' : ''}// ${spec.name}: two plates face to face: ${n.GG}x${n.GG} grid, windows ${n.G} wide, ${n.NI0} pairs of cells, ${n.WG} threads${subgroups ? ', subgroups' : ''}
${paramsStruct(spec)}
${BINDINGS_WGSL}
override VAR: u32 = 0u;
const GG: u32 = ${n.GG}u; const G: u32 = ${n.G}u; const NN: u32 = ${n.NN}u; const NW: u32 = ${n.NW}u; const J0: u32 = ${n.J0}u; const OFF: u32 = ${n.OFF}u;
const WG: u32 = ${n.WG}u; const NI: u32 = ${n.NI}u; const NI0: u32 = ${n.NI0}u;
const PAD: u32 = ${n.PAD}u; const CROP: u32 = ${n.CROP}u; const AW: u32 = G - 2u * CROP; const ROWS: u32 = G + 2u * PAD;
// the cell a thread's slot works when the cells run out: a corner, outside every outline, kept at 0 (as genWGSLCoupled's)
const IDLE: u32 = 2u*G + 2u;
var<workgroup> A: array<f32, ${n.A}>;
var<workgroup> P: array<f32, ${n.HN}>;     // the air's pressure; at a sample's start, room for sums
var<workgroup> red: array<f32, ${n.RED}>;
var<workgroup> wna: u32;
var<workgroup> MB: array<u32, ${n.MBN}>;   // inside-cell mask of a window (both have the same), one bit per cell
var<workgroup> MT: array<u32, ${n.MBN}>;   // and of the cells that stretch: not the ring outside a free rim

fn air(k: u32) -> u32 { return (k / G - CROP) * AW + (k % G - CROP); }
${MATH_WGSL}
${stretchWGSL(true, 'NW')}
${MASK_WGSL}
${contactSolve('wgsl', CT)}
${stick.decl}
${wgslShellPair.decl}
fn gapNow(g: f32, actZ: f32, open: f32) -> f32 { return max((g + actZ + open) * ${f(1e-3 / S.unit)}, ${f(AIR.least)}); }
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
fn main(@builtin(local_invocation_index) li: u32${subgroups ? ', @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32' : ''}) {
  let aCells = 1.0 / Q.${S.cell}; let aStiff = Q.ah * ${f(AIR.stiff)}; let aRate = ${f(1e-3 / S.unit)} / Q.ah; let udc = 1.0 / (1.0 + Q.s0);
  ${decl}
  for (var l = li; l < NW; l += WG) { A[l] = st[${at}]; A[l + NW] = st[${at} + OFF]; }
  for (var l = li; l < ${n.HN}u; l += WG) { P[l] = 0.0; }
  if (li == 0u) { wna = u32(st[3u*NN + 1u]); }
  ${bits('MB', `psi[${at}]`)}
  ${bits('MT', `fld[${spec.fields.indexOf(spec.coupling.metal)}u * NN + ${at}]`)}
  workgroupBarrier();
  ${load}
  ${each((m) => `let k${m}t = at${m} & 0xffffu; let k${m}b = k${m}t + NW; let pa${m} = at${m} >> 16u; let kg${m}t = (k${m}t / G + J0) * GG + k${m}t % G; let kg${m}b = kg${m}t + OFF; let mask${m} = ${maskWGSL(true, `k${m}t`)};`, '\n  ')}
  let na = workgroupUniformLoad(&wna);
  // each plate's coupling state: r, na, the strength r was set for, sum q^2
  var r_t = st[3u*NN]; var r_b = st[3u*NN + 4u]; var Q2_t = st[3u*NN + 3u]; var Q2_b = st[3u*NN + 7u];
  if (li == 0u) { wna = select(0u, 1u, st[3u*NN + 2u] != ${VK}); }
  let resync = workgroupUniformLoad(&wna) == 1u;
  var oi = 0u;
  ${FINGER_ON_WGSL}
  let vkOn = ${VK} > 0.0 && na > 0u;
  if (vkOn && resync) {
    var z0: array<f32, 3>; var z1: array<f32, 3>; z0[0] = 0.0; z0[1] = 0.0; z0[2] = 0.0; z1[0] = 0.0; z1[1] = 0.0; z1[2] = 0.0;
    ${both((m, w) => `{ let q = sq(k${m}); z0[${w}] += q * q; }`, ' ')}
    ${reduce(2, 'z0', 'z1')}
    Q2_t = z1[0]; Q2_b = z1[1];
    workgroupBarrier();
  }${stick.start}
  for (var s = 0u; s < Q.steps; s++) {${stepInputsWGSL(stick.force)}${wgslShellPair.pre(spec, { was: SHELL_WAS, inverse: SHELL_INVERSE, subgroups, reduce, each, scratch: 'P' })}${stick.hear(speeds)}
    if (s % Q.K == 0u) { ${pressure} workgroupBarrier(); }   // (the sums went over it)
    let last = s % Q.K == Q.K - 1u;
    let U = 0u;
    var two_r_t = 0.0; var two_r_b = 0.0;
    ${plates(stretchStepWGSL(VK))}
    var qs: array<f32, 6>; var qt: array<f32, 6>;
    for (var i = 0u; i < 6u; i++) { qs[i] = 0.0; qt[i] = 0.0; }
    ${each((m) => `{ var ud${m}t = 1.0; var ud${m}b = 1.0; ${nearWGSL(`${m}t`, `k${m}t`)}
    ${nearWGSL(`${m}b`, `k${m}b`)}${airCell(m)}${cell(`${m}t`, 0)}${cell(`${m}b`, 1)}${contact(m)} }`, '\n    ')}
    var corr_t = 0.0; var corr_b = 0.0;
    if (vkOn) {
      ${reduce(6, 'qs', 'qt')}
      Q2_t = qt[2]; Q2_b = qt[5];
      {${own(savUpdateWGSL, 0)}
      }
      {${own(savUpdateWGSL, 1)}
      }
    } else { workgroupBarrier(); }
    ${both(write)}
    ${pressure}
    if (last) { oi++; }
    workgroupBarrier();
  }
  for (var l = li; l < NW; l += WG) { st[${at}] = A[l]; st[${at} + OFF] = A[l + NW]; }
  ${save}
  if (li == 0u) { st[3u*NN] = r_t; st[3u*NN + 2u] = ${VK}; st[3u*NN + 3u] = Q2_t; st[3u*NN + 4u] = r_b; st[3u*NN + 6u] = ${VK}; st[3u*NN + 7u] = Q2_b; ${stick.store} }
}
`;
}
