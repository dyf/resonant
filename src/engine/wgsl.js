import { compileInstrument, emit, fieldId, offsetExpr } from '../lang/lang.js';
import { layout } from './params.js';

/**
 * GPU backend. One workgroup holds the whole grid (current + previous
 * displacement) in workgroup memory and runs every step of a batch, syncing
 * once per step. Each thread owns up to CPT inside cells; their fields and
 * carried values live in registers for the whole batch.
 *
 * Bindings: 0 params (uniform), 1 state [u | u_prev | energy], 2 fields,
 * 3 mic tape, 4 inside-cell index list, 5 carried values.
 * Override VAR (benchmarks only): 2 = skip the maths, 3 = skip the syncs.
 */
export const WG_BINDINGS = ['uniform', 'storage', 'read-only-storage', 'storage', 'read-only-storage', 'storage'];

export function genWGSL(spec, grid, WG) {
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
          let fg = exp(-dot(fd, fd) / (2.0 * Q.frad * Q.frad));
          fingerDamp = Q.fdamp * fg; fingerForce = fF * fg;
        }
        ${[0, 1, 2, 3].map((h) => `if (hf${h} != 0.0) { let dd = q - Q.hit[${h}].xy; hitF += hf${h} * exp(-dot(dd, dd) / (2.0 * Q.hit[${h}].z * Q.hit[${h}].z)); }`).join('\n        ')}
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
override VAR: u32 = 0u;
const G: u32 = ${grid.G}u; const NN: u32 = ${NN}u; const CPN: u32 = ${CPN}u; const WG: u32 = ${WG}u; const NI: u32 = ${NI}u;
var<workgroup> A: array<f32, ${2 * NN}>;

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
    ${[0, 1, 2, 3].map((h) => `var hf${h} = 0.0; { let t = Q.ht[${h}]; let ph = (fs - t.x) / max(t.y, 1.0); if (ph >= 0.0 && ph < 1.0) { let q = sin(3.14159265 * ph); hf${h} = Q.hit[${h}].w * q * q; hitOn = true; } }`).join('\n    ')}
    let fr = fs / f32(Q.steps);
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
