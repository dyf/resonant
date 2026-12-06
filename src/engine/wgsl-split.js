/**
 * GPU kernel for two plates in contact (the hi-hat): one workgroup per plate.
 *
 * The grid is the instrument's side-by-side grid (top plate in the left half,
 * bottom in the right; the facing cell is OFF = G/2 to the right). Each
 * workgroup keeps only its own half, a GW x GW window (GW = G/2, rows from
 * G/4), in workgroup memory, so each plate gets the resolution one whole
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
import { layout } from './params.js';
import { VK_EPS, RELAX } from './coupling.js';
import { contactSolve, redFloats } from './wgsl.js';

export const splitCounts = (grid) => {
  const half = grid.G / 2, top = [], bot = [];
  for (const k of grid.ix) ((k % grid.G) < half ? top : bot).push(k);
  return { order: Uint32Array.from(top.concat(bot)), NI0: top.length, NI1: bot.length };
};
/** Workgroup floats a split kernel needs: the window, the reduction, the mask bits. */
export const splitFloats = (G, WG) => (G / 2) ** 2 * (1 + 1 / 32) + redFloats(3, WG) + 8;

export function genWGSLSplit(spec, grid, WG, { subgroups = false } = {}) {
  const prog = compileInstrument(spec), CT = spec.contact;
  if (spec.coupling?.kind !== 'stretch' || !CT) throw new Error('split kernels are for plates in contact with the stretching crash');
  const GG = grid.G, NN = grid.NN, GW = GG / 2, NW = GW * GW, J0 = GG / 4, OFF = CT.offset(grid);
  const { NI0, NI1 } = splitCounts(grid), NI = grid.ix.length, CPT = Math.ceil(Math.max(NI0, NI1) / WG);
  const GAPI = spec.fields.indexOf(CT.field), VK = `Q.${spec.coupling.strength}`;
  const lay = layout(spec), slots = [...Array(CPT).keys()];
  const qFields = lay.names.map((n, i) => `${n}: ${i < 4 ? 'u32' : 'f32'}`).join(', ');
  const NSG = Math.max(WG / 4, 32), RED = redFloats(3, WG);
  // fields are read from the global grid: offsets use the global row stride
  const offG = (dx, dy) => `${dy ? `${dy > 0 ? '+' : '-'}${Math.abs(dy)}u*GG` : ''}${dx ? `${dx > 0 ? '+' : '-'}${Math.abs(dx)}u` : ''}`;
  const Q = (n) => `Q.${n}`;

  const decl = slots.map((m) => [
    `var k${m} = NW; var kg${m} = NN; var pr${m} = 0u; var e${m} = 0.0; var pv${m} = 0.0; var cu${m} = 0.0; var un${m} = 0.0; var ud${m} = 1.0; var gv${m} = 0.0; var gp${m} = 1e9;`,
    ...spec.carries.map((c) => `var c_${c}${m} = 0.0;`),
    ...prog.fieldRefs.map((f) => `var ${fieldId(f.name, f.dx, f.dy)}${m} = 0.0;`),
  ].join(' ')).join('\n  ');

  // pr: 1 = top cell facing an inside bottom cell, 2 = bottom cell faced by a top one
  const load = slots.map((m) => `{
    let n = li + ${m}u * WG;
    if (n < cnt) {
      let kg = ix[base + n]; kg${m} = kg; k${m} = loc(kg, I0); e${m} = st[2u*NN + kg]; pv${m} = st[NN + kg];
      if (p == 0u) { gp${m} = fld[${GAPI}u*NN + kg]; if (gp${m} < 1e8 && psi[kg + ${OFF}u] > 0.0) { pr${m} = 1u; } }
      else if (kg >= ${OFF}u) { gp${m} = fld[${GAPI}u*NN + kg - ${OFF}u]; if (gp${m} < 1e8 && psi[kg - ${OFF}u] > 0.0) { pr${m} = 2u; } }
      ${spec.carries.map((c, ci) => `c_${c}${m} = cr[${ci}u*NI + base + n];`).join(' ')}
      ${prog.fieldRefs.map((f) => `${fieldId(f.name, f.dx, f.dy)}${m} = fld[${spec.fields.indexOf(f.name)}u*NN + kg${offG(f.dx, f.dy)}];`).join('\n      ')}
    }
  }`).join('\n  ');

  const save = slots.map((m) => `{
    let n = li + ${m}u * WG;
    if (n < cnt) { st[NN + kg${m}] = pv${m}; st[2u*NN + kg${m}] = e${m}; ${spec.carries.map((c, ci) => `cr[${ci}u*NI + base + n] = c_${c}${m};`).join(' ')} }
  }`).join('\n  ');

  const reduce = (R, v, out) => subgroups ? `{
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

  const cell = (m) => `
    if (k${m} < NW) {
      let k = k${m}; let kg = kg${m}; cu${m} = A[k];
      var hitF = 0.0; var fingerDamp = 0.0; var fingerForce = 0.0;
      if (fingerOn || hitOn) {
        let q = vec2f(f32(kg % GG) + 0.5, f32(kg / GG) + 0.5);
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
    ${slots.map((m) => `if (pr${m} != 0u) { atomicStore(&xb[X0 + kg${m}], bitcast<u32>(un${m})); atomicStore(&xb[X0 + NN + kg${m}], bitcast<u32>(cu${m})); }`).join('\n    ')}
    storageBarrier(); workgroupBarrier();
    if (li == 0u) {
      atomicAdd(&xb[0], 1u);
      var spin = 0u;
      loop { if (atomicLoad(&xb[0]) >= 2u * (s + 1u) || spin > 4000000u) { break; } spin++; }
    }
    workgroupBarrier(); storageBarrier();
    ${slots.map((m) => `if (pr${m} != 0u) {   // one call site per slot (top or bottom of the pair): half the code, fewer registers
      let isT = pr${m} == 1u; let ko = select(kg${m} - ${OFF}u, kg${m} + ${OFF}u, isT);
      let po = bitcast<f32>(atomicLoad(&xb[X0 + ko])); let pc = bitcast<f32>(atomicLoad(&xb[X0 + NN + ko]));
      let r2 = pairUpdate(select(po, un${m}, isT), select(un${m}, po, isT), select(pc, cu${m}, isT), select(cu${m}, pc, isT), gp${m}, udc, actZ);
      un${m} = select(r2.y, r2.x, isT);
    }`).join('\n    ')}
    }
    ${slots.map((m) => `if (k${m} < NW && vkOn) { qs[0] += gv${m} * (un${m} - pv${m}); }`).join(' ')}`;

  const write = (m) => `
    if (k${m} < NW) { let k = k${m}; let un = un${m} - ud${m} * gv${m} * corr; pv${m} = cu${m}; A[k] = un; e${m} = max(abs(un), e${m} * Q.edec); }`;

  const helpers = prog.helpers.map((h) =>
    `fn h_${h.name}(${h.args.map((a) => `${a}: f32`).join(', ')}) -> f32 {\n${emit(h.ast, 'wgsl', { indent: '  ' })}\n}`).join('\n');

  return `${subgroups ? 'enable subgroups;\n' : ''}// ${spec.name}: two plates in contact, one workgroup each: ${GG}x${GG} grid, ${GW}x${GW} windows, ${NI0}+${NI1} cells, ${WG} threads${subgroups ? ', subgroups' : ''}
struct Params { hit: array<vec4f, 4>, ht: array<vec4f, 4>, ${qFields} };
@group(0) @binding(0) var<uniform> Q: Params;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> fld: array<f32>;
@group(0) @binding(3) var<storage, read_write> tape: array<f32>;
@group(0) @binding(4) var<storage, read> ix: array<u32>;
@group(0) @binding(5) var<storage, read_write> cr: array<f32>;
@group(0) @binding(6) var<storage, read> psi: array<f32>;
@group(0) @binding(7) var<storage, read_write> cp: array<f32>;
@group(0) @binding(8) var<storage, read_write> xb: array<atomic<u32>>;
override VAR: u32 = 0u;
const GG: u32 = ${GG}u; const G: u32 = ${GW}u; const NN: u32 = ${NN}u; const NW: u32 = ${NW}u; const J0: u32 = ${J0}u;
const WG: u32 = ${WG}u; const NI: u32 = ${NI}u; const NI0: u32 = ${NI0}u; const NI1: u32 = ${NI1}u;
var<workgroup> A: array<f32, ${NW}>;
var<workgroup> red: array<f32, ${RED}>;
var<workgroup> wna: u32;
var<workgroup> MB: array<u32, ${Math.ceil(NW / 32)}>;   // inside-cell mask of the window, one bit per cell

fn loc(kg: u32, I0: u32) -> u32 { return (kg / GG - J0) * G + (kg % GG - I0); }
fn exp_acc(x0: f32) -> f32 {
  if (x0 < -80.0) { return 0.0; }
  let x = min(x0, 80.0);
  let t = x * 1.44269504; let fi = floor(t); let f = t - fi;
  let p = 1.0 + f * (0.6931472 + f * (0.2402265 + f * (0.0555041 + f * (0.0096181 + f * 0.0013334))));
  return p * bitcast<f32>(u32(i32(fi) + 127) << 23u);
}
fn sin_acc(x0: f32) -> f32 {
  var x = x0 - round(x0 * 0.159154943) * 6.28318531;
  if (x > 1.57079633) { x = 3.14159265 - x; } else if (x < -1.57079633) { x = -3.14159265 - x; }
  let x2 = x * x;
  return x * (1.0 - x2 * (0.16666667 - x2 * (0.0083333310 - x2 * (0.00019840874 - x2 * 2.7525562e-6))));
}
fn hsh(x: u32) -> f32 {
  var h = x * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u; h = (h >> 22u) ^ h;
  return f32(h) / 4294967295.0 * 2.0 - 1.0;
}
fn inside(n: u32) -> f32 { return f32((MB[n >> 5u] >> (n & 31u)) & 1u); }
fn sq(n: u32) -> f32 { let gx = 0.5 * (A[n + 1u] - A[n - 1u]); let gy = 0.5 * (A[n + G] - A[n - G]); return inside(n) * 0.5 * (gx * gx + gy * gy); }
fn sqx(n: u32) -> f32 { return sq(n) * 0.5 * (A[n + 1u] - A[n - 1u]); }
fn sqy(n: u32) -> f32 { return sq(n) * 0.5 * (A[n + G] - A[n - G]); }
${contactSolve('wgsl', CT)}
// one facing pair, top value t and bottom b (predicted), ct, cb (now): squeeze film, contact, rubbing (as engine/c.js)
fn pairUpdate(ut: f32, ub: f32, ct: f32, cb: f32, gp: f32, ud: f32, actZ: f32) -> vec2f {
  var t = ut; var b = ub;
  let hs = max(gp + actZ + t - b, ${Q(CT.squeezeMin)}); let eta = min(0.5, ${Q(CT.squeeze)} / (hs * hs * hs));
  let sqd = 0.5 * eta * ((t - ct) - (b - cb)); t -= sqd; b += sqd;
  let F = contactF(gp + actZ + t - b, -(gp + actZ + ct - cb), 2.0 * ud);
  if (F > 0.0) {
    let at = t + ud * F; let ab = b - ud * F;
    t = at - ${Q(CT.friction)} * (at - ct); b = ab - ${Q(CT.friction)} * (ab - cb);
  }
  return vec2f(t, b);
}
${helpers}

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u${subgroups ? ', @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32' : ''}) {
  let p = wid.x; let I0 = p * G; let base = select(0u, NI0, p == 1u); let cnt = select(NI0, NI1, p == 1u);
  let SB = 3u*NN + 4u*p;          // this plate's coupling state: r, na, strength r was set for, sum q^2
  ${decl}
  for (var l = li; l < NW; l += WG) { A[l] = st[(l / G + J0) * GG + (l % G) + I0]; }
  if (li == 0u) { wna = u32(st[SB + 1u]); }
  if (li < ${Math.ceil(NW / 32)}u) { var b = 0u; for (var i = 0u; i < 32u; i++) { let l = li * 32u + i; if (l < NW && psi[(l / G + J0) * GG + (l % G) + I0] > 0.0) { b |= 1u << i; } } MB[li] = b; }
  ${load}
  let na = workgroupUniformLoad(&wna);
  var r = st[SB];
  if (li == 0u) { wna = select(0u, 1u, st[SB + 2u] != ${VK}); }
  let resync = workgroupUniformLoad(&wna) == 1u;
  var acc = 0.0; var oi = 0u;
  let fingerOn = Q.fdamp > 0.0 || Q.pl0 != 0.0 || Q.pl1 != 0.0 || Q.rb0 != 0.0 || Q.rb1 != 0.0;
  let vkOn = ${VK} > 0.0 && na > 0u;
  var Q2 = st[SB + 3u];
  if (vkOn && resync) {
    var z0: array<f32, 3>; var z1: array<f32, 3>; z0[0] = 0.0; z0[1] = 0.0; z0[2] = 0.0; z1[0] = 0.0; z1[1] = 0.0; z1[2] = 0.0;
    ${slots.map((m) => `if (k${m} < NW) { let q = sq(k${m}); z0[0] += q * q; }`).join(' ')}
    ${reduce(1, 'z0', 'z1')}
    Q2 = z1[0];
    workgroupBarrier();
  }
  for (var s = 0u; s < Q.steps; s++) {
    let fs = f32(s); var hitOn = false;
    ${[0, 1, 2, 3].map((h) => `var hf${h} = 0.0; { let t = Q.ht[${h}]; let ph = (fs - t.x) / max(t.y, 1.0); if (ph >= 0.0 && ph < 1.0) { let q = sin_acc(3.14159265 * ph); hf${h} = Q.hit[${h}].w * q * q; hitOn = true; } }`).join('\n    ')}
    let fr = fs / f32(Q.steps);
    let at = fs * Q.ah; let aA = Q.az0 - Q.aT; let aB = Q.av0 + Q.aw * aA; let ae = exp_acc(-Q.aw * at);
    let actZ = Q.aT + (aA + aB * at) * ae;
    let actA = ae * (Q.aw * Q.aw * (aA + aB * at) - 2.0 * Q.aw * aB) * Q.ah * Q.ah;
    var fF = 0.0;
    if (fingerOn) { fF = mix(Q.pl0, Q.pl1, fr) + mix(Q.rb0, Q.rb1, fr) * hsh(Q.seed + s); }
    let last = s % Q.K == Q.K - 1u;
    let U = 0u;
    var two_r = 0.0;
    if (vkOn) {
      let tgt = sqrt(2.0 * (0.5 * ${VK} * Q2 + ${VK_EPS}));
      two_r = -${VK} / tgt;
      if (s == 0u && resync) { r = tgt; }
      r = min(r, ${RELAX.toFixed(1)} * tgt);
    }
    var qs: array<f32, 3>; var qt: array<f32, 3>;
    qs[0] = 0.0; qs[1] = 0.0; qs[2] = 0.0; qt[0] = 0.0; qt[1] = 0.0; qt[2] = 0.0;
    ${slots.map(cell).join('')}
    ${exchange}
    var corr = 0.0;
    if (vkOn) {
      ${reduce(3, 'qs', 'qt')}
      Q2 = qt[2];
      let gy = qt[0] - r * qt[1]; let beta = gy / (4.0 + qt[1]);
      corr = r + beta;
      r = max(0.0, r + 0.5 * (gy - beta * qt[1]));
    } else { workgroupBarrier(); }
    ${slots.map(write).join('')}
    if (last) { oi++; }
    workgroupBarrier();
  }
  for (var l = li; l < NW; l += WG) { st[(l / G + J0) * GG + (l % G) + I0] = A[l]; }
  ${save}
  if (li == 0u) { st[SB] = r; st[SB + 2u] = ${VK}; st[SB + 3u] = Q2; }
}
`;
}
