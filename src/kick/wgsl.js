/**
 * The two-head drums' modal engine (src/kick/kernel.js) as a WebGPU kernel: the same step, in one workgroup,
 * the modes and air modes shared out among its threads. Per sample:
 *   1. the heads' tension measures and volume velocities, the air's pressures from the heads (each thread
 *      its modes and air modes), summed over the workgroup;
 *   2. the room and the tension modulation's coefficients (every thread computes the same scalars);
 *      each mode's explicit update with the air's push (gathered through the transposed coupling), and the
 *      sums the beater and the tension modulation need, summed;
 *   3. the beater's contact force (Newton, as on the CPU), the scalar auxiliary variable;
 *      each mode's final value, the air modes' update and the inside mic, summed; thread 0 writes the tape.
 * The model's arrays (sizes vary with tuning) sit in two read-only buffers at offsets the parameters give,
 * so one compiled kernel serves every kick and tom.
 *
 * Bindings: 0 parameters (uniform), 1 state (read-write: scalars, then u, up, q, qp, the delay line),
 * 2 model floats, 3 model indices (the coupling in rows and in columns), 4 the tape (inside mic, then front).
 */
const KS_N = 16;                // state scalars before the arrays
export const MMAX = 2048;       // modes the kernel holds (registers and workgroup memory)
export const NC_MAX = 256;      // air modes
export const CHUNK = 32;        // the air coupling's rows go out in chunks of this many entries, a subgroup each
const NCH_MAX = 512;            // chunks the kernel holds sums for
const NNZ_MAX = 8192, DLEN_MAX = 256;   // air-coupling entries, front-mic delay
/** What any kick or tom needs, in 4-byte words: the regions a kit slot reserves (state a multiple of 12: read back as 3 NN). */
export const KICK_CAPACITY = {
  st: Math.ceil((KS_N + 2 * MMAX + 2 * NC_MAX + DLEN_MAX) / 12) * 12 + 4 * MMAX,   // read back: all but the last 4 MMAX
  md: 6 * MMAX + 5 * NC_MAX + 2 * NNZ_MAX,
  ix: 2 * (NC_MAX + 1) + 2 * NNZ_MAX + MMAX + 1 + 2 * NCH_MAX,
};
// state scalars (f32 slots at the start of the state buffer)
export const KS = { r: 0, UMm: 1, UMf0: 2, UMf1: 3, Qf0: 4, Qf1: 5, zb: 6, vb: 7, hold: 8, dprev: 9, UrPrev: 10, UbPrev: 11, Fc: 12, wm1: 13, dpos: 14, wm2: 15, N: 16 };
// the parameter block: u32 fields, then f32 fields, then u32 offsets (all 4 bytes, in this order)
export const KQ_U32 = ['n', 'M', 'Mb', 'NC', 'DLEN', 'sAt', 'rAt', 'NCH', 'land'];
export const KQ_F32 = ['h', 'betaB', 'betaR', 'eps', 'Mm', 'Rm', 'Mf', 'Rf', 'Cf', 'mb', 'Kb', 'pb', 'lb', 'gFront', 'sV', 'sHold', 'gTop'];
export const KQ_OFF = ['oA1', 'oA2', 'oUD', 'oUDH', 'oLAM', 'oVOL', 'oCW', 'oB1', 'oB2', 'oCUDH', 'oOUT', 'oVal', 'oValT',
  'oRowPtr', 'oCol', 'oColPtr', 'oRowT', 'oChStart', 'oChLen', 'oRowCh', 'ou', 'oup', 'oq', 'oqp', 'odb', 'okin', 'otop', 'okinN', 'otopN'];
export const KQ_WORDS = Math.ceil((KQ_U32.length + KQ_F32.length + KQ_OFF.length) / 4) * 4;

/**
 * WG threads (256 or 1024); each owns modes li, li + WG, ... (their coefficients and previous displacement in
 * registers, the displacement in workgroup memory, where the air's rows read it) and air mode li if there is one.
 */
export function genKickWGSL({ subgroups = false, WG = 256, kit = false } = {}) {
  if (!subgroups && !kit) WG = 256;   // the tree sum needs a slot per thread: keep it small alone
  const J = Math.ceil(MMAX / WG), KW = WG, RH = subgroups ? KW / 4 : KW;   // subgroups hold 4 threads at least
  const fields = [...KQ_U32.map((n) => `${n}: u32`), ...KQ_F32.map((n) => `${n}: f32`), ...KQ_OFF.map((n) => `${n}: u32`)];
  for (let i = fields.length; i < KQ_WORDS; i++) fields.push(`pad${i}: u32`);
  const sg = subgroups;
  // a workgroup-wide sum of two vec4s; every thread gets the result. Its barriers also publish the workgroup writes before it.
  const reduce = sg ? `
fn sum2(a: vec4f, b: vec4f, li: u32, sgi: u32, sgs: u32) -> array<vec4f, 2> {
  let sa = subgroupAdd(a); let sb = subgroupAdd(b);
  if (sgi == 0u) { let o = 8u*(li / sgs); red[o] = sa.x; red[o + 1u] = sa.y; red[o + 2u] = sa.z; red[o + 3u] = sa.w; red[o + 4u] = sb.x; red[o + 5u] = sb.y; red[o + 6u] = sb.z; red[o + 7u] = sb.w; }
  workgroupBarrier();
  var ta = vec4f(0.0); var tb = vec4f(0.0);
  let ns = (${KW}u + sgs - 1u) / sgs;
  for (var s = 0u; s < ns; s++) { let o = 8u*s; ta += vec4f(red[o], red[o + 1u], red[o + 2u], red[o + 3u]); tb += vec4f(red[o + 4u], red[o + 5u], red[o + 6u], red[o + 7u]); }
  workgroupBarrier();
  return array<vec4f, 2>(ta, tb);
}` : `
fn sum2(a: vec4f, b: vec4f, li: u32, sgi: u32, sgs: u32) -> array<vec4f, 2> {
  for (var c = 0u; c < 4u; c++) { red[8u*li + c] = a[c]; red[8u*li + 4u + c] = b[c]; }
  workgroupBarrier();
  for (var s = ${KW / 2}u; s > 0u; s >>= 1u) {
    if (li < s) { for (var c = 0u; c < 8u; c++) { red[8u*li + c] += red[8u*(li + s) + c]; } }
    workgroupBarrier();
  }
  let r = array<vec4f, 2>(vec4f(red[0], red[1], red[2], red[3]), vec4f(red[4], red[5], red[6], red[7]));
  workgroupBarrier();
  return r;
}`;
  // the air's rows: z_k = sum c_ki u_i. With subgroups each chunk of a row is one subgroup's sum; else a thread a row.
  const rows = sg ? `
    {
      let nsg = ${KW}u / sgs; let sid = li / sgs;
      for (var rd = 0u; rd < (Q.NCH + nsg - 1u) / nsg; rd++) {   // rounds: the same count for every subgroup
        let c = rd*nsg + sid;
        var p = 0.0;
        if (c < Q.NCH) {
          let s0 = ix[Q.oChStart + c]; let ln = ix[Q.oChLen + c];
          for (var j = sgi; j < ln; j += sgs) { p += md[Q.oVal + s0 + j]*ush[ix[Q.oCol + s0 + j]]; }
        }
        let tot = subgroupAdd(p);
        if (sgi == 0u && c < Q.NCH) { chs[c] = tot; }
      }
    }` : `
    if (li < Q.NC) {
      var p = 0.0;
      for (var o = ix[Q.oRowPtr + li]; o < ix[Q.oRowPtr + li + 1u]; o++) { p += md[Q.oVal + o]*ush[ix[Q.oCol + o]]; }
      chs[li] = p;
    }`;
  const rowSum = sg ? `var z = 0.0; for (var c = ix[Q.oRowCh + li]; c < ix[Q.oRowCh + li + 1u]; c++) { z += chs[c]; }` : `let z = chs[li];`;
  return `${sg ? 'enable subgroups;\n' : ''}
struct Params { ${fields.join(', ')} };
@group(0) @binding(0) var<uniform> Q: Params;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> md: array<f32>;
@group(0) @binding(3) var<storage, read> ix: array<u32>;
@group(0) @binding(4) var<storage, read_write> tape: array<f32>;
var<workgroup> red: array<f32, ${8 * RH}>;
var<workgroup> ush: array<f32, ${MMAX}>;
var<workgroup> tk: array<f32, ${NC_MAX}>;
var<workgroup> chs: array<f32, ${NCH_MAX}>;
${reduce}

@compute @workgroup_size(${KW})
fn main(@builtin(local_invocation_index) li: u32${sg ? ', @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32' : ''}) {
  ${sg ? '' : 'let sgi = 0u; let sgs = 1u;'}
  let M = Q.M; let Mb = Q.Mb; let NC = Q.NC; let h = Q.h;
  // this thread's modes: coefficients and state in registers
  var A1: array<f32, ${J}>; var A2: array<f32, ${J}>; var UD: array<f32, ${J}>; var UDH: array<f32, ${J}>;
  var LAM: array<f32, ${J}>; var KIN: array<f32, ${J}>; var VOL: array<f32, ${J}>; var TOP: array<f32, ${J}>; var up: array<f32, ${J}>;
  var u: array<f32, ${J}>; var F: array<f32, ${J}>;
  for (var j = 0u; j < ${J}u; j++) {
    let i = li + j*${KW}u;
    if (i < M) {
      A1[j] = md[Q.oA1 + i]; A2[j] = md[Q.oA2 + i]; UD[j] = md[Q.oUD + i]; UDH[j] = md[Q.oUDH + i];
      LAM[j] = md[Q.oLAM + i]; KIN[j] = st[Q.okin + i]; VOL[j] = md[Q.oVOL + i]; TOP[j] = st[Q.otop + i];
      u[j] = st[Q.ou + i]; up[j] = st[Q.oup + i]; ush[i] = u[j];
    } else { A1[j] = 0.0; A2[j] = 0.0; UD[j] = 0.0; UDH[j] = 0.0; LAM[j] = 0.0; KIN[j] = 0.0; VOL[j] = 0.0; TOP[j] = 0.0; u[j] = 0.0; up[j] = 0.0; }
    F[j] = 0.0;
  }
  // this thread's air mode
  let own = li < NC;
  var cw = 0.0; var b1 = 0.0; var b2 = 0.0; var cudh = 0.0; var ow = 0.0; var qk = 0.0; var qpk = 0.0;
  if (own) { cw = md[Q.oCW + li]; b1 = md[Q.oB1 + li]; b2 = md[Q.oB2 + li]; cudh = md[Q.oCUDH + li]; ow = md[Q.oOUT + li]; qk = st[Q.oq + li]; qpk = st[Q.oqp + li]; }
  var r = st[${KS.r}]; var UMm = st[${KS.UMm}]; var UMf0 = st[${KS.UMf0}]; var UMf1 = st[${KS.UMf1}];
  var Qf0 = st[${KS.Qf0}]; var Qf1 = st[${KS.Qf1}]; var zb = st[${KS.zb}]; var vb = st[${KS.vb}]; var hold = st[${KS.hold}];
  var dprev = st[${KS.dprev}]; var UrPrev = st[${KS.UrPrev}]; var UbPrev = st[${KS.UbPrev}]; var Fc = st[${KS.Fc}];
  var Gb = 0.0; var dpos = u32(st[${KS.dpos}]); var wm1 = st[${KS.wm1}]; var wm2 = st[${KS.wm2}];
  workgroupBarrier();
  for (var t = 0u; t < Q.n; t++) {
    if (t == Q.sAt) {
      zb = max(zb, -0.001); vb = Q.sV; hold = Q.sHold;
      if (Q.land != 0u) {   // where this stroke lands: its weights, and the close mic turned with it (its history read anew)
        var R = vec4f(0.0);
        for (var j = 0u; j < ${J}u; j++) {
          let i = li + j*${KW}u;
          if (i < M) { KIN[j] = st[Q.okinN + i]; TOP[j] = st[Q.otopN + i]; R.x += TOP[j]*u[j]; R.y += TOP[j]*up[j]; }
        }
        let SR = sum2(R, vec4f(0.0), li, sgi, sgs)[0]; wm1 = SR.x; wm2 = SR.y;
      }
    }
    if (t == Q.rAt) { hold = 0.0; }
    // 1. the heads' tension measures and volume velocities; the air pushed by the heads
    var A = vec4f(0.0);
    for (var j = 0u; j < ${J}u; j++) {
      let i = li + j*${KW}u;
      let a = u[j]; let d = a - up[j];
      if (i < Mb) { A.x += LAM[j]*a*a; A.z -= VOL[j]*d; } else { A.y += LAM[j]*a*a; A.w -= VOL[j]*d; }
    }
${rows}
    let S1 = sum2(A, vec4f(0.0), li, sgi, sgs)[0];
    Gb = S1.x; let Gr = S1.y; let Ub = S1.z / h; let Ur = S1.w / h;
    var zk = 0.0;
    if (own) { ${rowSum} zk = z; tk[li] = cw*qk + z; }
    workgroupBarrier();
    // 2. the room; the tension modulation (SAV); each mode's explicit update
    let pm = Q.Rm*(Ub + Ur - UMm); UMm += h*pm/Q.Mm;
    let pfb = Q.Rf*(Ub - UMf0) + Qf0/Q.Cf; UMf0 += h*pfb/Q.Mf; Qf0 += h*(Ub - UMf0);
    let pfr = Q.Rf*(Ur - UMf1) + Qf1/Q.Cf; UMf1 += h*pfr/Q.Mf; Qf1 += h*(Ur - UMf1);
    let V = Q.betaB*Gb*Gb + Q.betaR*Gr*Gr; let rinv = 1.0 / sqrt(2.0*(V + Q.eps));
    let cb = 4.0*Q.betaB*Gb*rinv; let cr = 4.0*Q.betaR*Gr*rinv;
    let prb = pm + pfb; let prr = pm + pfr;
    var B = vec4f(0.0); var C = vec4f(0.0);   // p1 p2 wp ck; s1
    for (var j = 0u; j < ${J}u; j++) {
      let i = li + j*${KW}u;
      if (i >= M) { break; }
      let a = u[j]; let bat = i < Mb;
      var f = VOL[j]*select(prr, prb, bat);
      for (var o = ix[Q.oColPtr + i]; o < ix[Q.oColPtr + i + 1u]; o++) { f -= md[Q.oValT + o]*tk[ix[Q.oRowT + o]]; }
      let ul = A1[j]*a - A2[j]*up[j] + UDH[j]*f;
      let g = select(cr, cb, bat)*LAM[j]*a;
      B.x += g*(ul - up[j]); B.y += UD[j]*g*g; F[j] = ul;
      if (bat) { let kd = UDH[j]*KIN[j]; B.z += KIN[j]*ul; B.w += KIN[j]*kd; C.x += g*kd; }
    }
    let S2 = sum2(B, C, li, sgi, sgs);
    var p1 = S2[0].x; let p2 = S2[0].y; let wp = S2[0].z; let ck = S2[0].w; let s1 = S2[1].x;
    // 3. the beater: F = K d^p (1 + lam d') at the new step, d' (F) = d0 - c F (as kk_run)
    let zp = zb + h*vb + h*h*hold/Q.mb; let d0 = zp - wp; let cc = ck + h*h/Q.mb;
    var Fn0 = 0.0;
    if (d0 > 0.0) {
      var lo = 0.0; var hi = d0 / cc;
      var Fx = select(0.5*hi, Fc, Fc > 0.0 && Fc < hi);
      for (var it = 0; it < 30; it++) {
        let d = d0 - cc*Fx; let dr = (d - dprev) / h; let dp = pow(max(d, 1e-30), Q.pb - 1.0);
        let damp = max(0.0, 1.0 + Q.lb*dr);
        let res = Fx - Q.Kb*dp*d*damp;
        if (res > 0.0) { hi = Fx; } else { lo = Fx; }
        let dphi = Q.Kb*(Q.pb*dp*damp + dp*d*Q.lb/h)*cc;
        var Fn = Fx - res / (1.0 + dphi);
        if (!(Fn > lo && Fn < hi)) { Fn = 0.5*(lo + hi); }
        if (abs(Fn - Fx) <= 1e-6*Fx + 1e-9) { Fx = Fn; break; }
        Fx = Fn;
      }
      Fn0 = Fx;
    }
    Fc = Fn0;
    dprev = d0 - cc*Fc;
    vb += (hold - Fc - select(0.0, 150.0*vb, hold > 0.0)) / Q.mb * h; zb += vb*h;
    if (hold == 0.0 && zb < -0.01 && vb < 0.0) { vb = 0.0; }
    p1 += s1*Fc;
    let gy = p1 - r*p2; let bt = gy / (4.0 + p2); let corr = r + bt;
    r = max(0.0, r + 0.5*(gy - bt*p2));
    for (var j = 0u; j < ${J}u; j++) {
      let i = li + j*${KW}u;
      if (i >= M) { break; }
      let a = u[j];
      var un = F[j];
      if (i < Mb) { un += UDH[j]*KIN[j]*Fc - UD[j]*cb*LAM[j]*a*corr; } else { un -= UD[j]*cr*LAM[j]*a*corr; }
      up[j] = a; u[j] = un; ush[i] = un;
    }
    var P = vec4f(0.0);
    for (var j = 0u; j < ${J}u; j++) { P.y += TOP[j]*u[j]; }   // the close mic's reading of the head (0 past M)
    if (own) {
      let qn = b1*qk - b2*qpk - cudh*cw*zk;
      qpk = qk; qk = qn;
      P.x = ow*(cw*qn + zk);
    }
    let S3 = sum2(P, vec4f(0.0), li, sgi, sgs)[0]; let pin = S3.x;
    let top = (S3.y - 2.0*wm1 + wm2) / (h*h); wm2 = wm1; wm1 = S3.y;
    // the front mic: far-field monopoles of each face's volume acceleration, the batter's delayed by the shell
    let aB = (Ub - UbPrev) / h; let aR = (Ur - UrPrev) / h;
    UbPrev = Ub; UrPrev = Ur;
    if (li == 0u) { let aBd = st[Q.odb + dpos]; st[Q.odb + dpos] = aB; tape[t] = pin; tape[Q.n + t] = Q.gFront*(aR + aBd) + Q.gTop*top; }
    dpos = select(dpos + 1u, 0u, dpos + 1u == Q.DLEN);
  }
  for (var j = 0u; j < ${J}u; j++) { let i = li + j*${KW}u; if (i < M) { st[Q.ou + i] = u[j]; st[Q.oup + i] = up[j]; st[Q.okin + i] = KIN[j]; st[Q.otop + i] = TOP[j]; } }
  if (own) { st[Q.oq + li] = qk; st[Q.oqp + li] = qpk; }
  if (li == 0u) {
    st[${KS.r}] = r; st[${KS.UMm}] = UMm; st[${KS.UMf0}] = UMf0; st[${KS.UMf1}] = UMf1; st[${KS.Qf0}] = Qf0; st[${KS.Qf1}] = Qf1;
    st[${KS.zb}] = zb; st[${KS.vb}] = vb; st[${KS.hold}] = hold; st[${KS.dprev}] = dprev; st[${KS.UrPrev}] = UrPrev;
    st[${KS.UbPrev}] = UbPrev; st[${KS.Fc}] = Fc; st[${KS.wm1}] = wm1; st[${KS.wm2}] = wm2; st[${KS.dpos}] = f32(dpos);
  }
}
`;
}

/**
 * Lay a kickModel out for the kernel: the model's floats and indices (with the coupling transposed, so each
 * mode gathers the air's push), the state's offsets, and the parameter block's fixed part.
 */
export function kickLayout(m) {
  const { M, NC } = m, nnz = m.val.length;
  if (NC > NC_MAX || M > MMAX || nnz > NNZ_MAX || m.front.delay > DLEN_MAX) throw new Error(`${M} modes, ${NC} air modes, ${nnz} couplings: more than the GPU kernel holds`);
  // the coupling by columns (mode i: which air modes push it, and how much)
  const colPtr = new Uint32Array(M + 1), rowT = new Uint32Array(nnz), valT = new Float32Array(nnz);
  for (let o = 0; o < nnz; o++) colPtr[m.col[o] + 1]++;
  for (let i = 0; i < M; i++) colPtr[i + 1] += colPtr[i];
  const fill = colPtr.slice(0, M);
  for (let k = 0; k < NC; k++) for (let o = m.rowPtr[k]; o < m.rowPtr[k + 1]; o++) { const j = fill[m.col[o]]++; rowT[j] = k; valT[j] = m.val[o]; }
  const off = {};
  const fl = [], ints = [];
  let nf = 0, ni = 0;
  const putF = (name, arr) => { off[name] = nf; fl.push(arr); nf += arr.length; };
  const putI = (name, arr) => { off[name] = ni; ints.push(arr); ni += arr.length; };
  putF('oA1', m.A1); putF('oA2', m.A2); putF('oUD', m.UD); putF('oUDH', m.UDH); putF('oLAM', m.LAM); putF('oVOL', m.VOL);
  putF('oCW', m.CW); putF('oB1', m.B1); putF('oB2', m.B2); putF('oCUDH', m.CUDH); putF('oOUT', m.OUT); putF('oVal', m.val); putF('oValT', valT);
  // each row in chunks of CHUNK entries (a subgroup sums one)
  const chStart = [], chLen = [], rowCh = new Uint32Array(NC + 1);
  for (let k = 0; k < NC; k++) {
    rowCh[k] = chStart.length;
    for (let o = m.rowPtr[k]; o < m.rowPtr[k + 1]; o += CHUNK) { chStart.push(o); chLen.push(Math.min(CHUNK, m.rowPtr[k + 1] - o)); }
  }
  rowCh[NC] = chStart.length;
  if (chStart.length > NCH_MAX) throw new Error(`the air coupling needs ${chStart.length} chunks: the GPU kernel holds ${NCH_MAX}`);
  putI('oRowPtr', Uint32Array.from(m.rowPtr)); putI('oCol', Uint32Array.from(m.col)); putI('oColPtr', colPtr); putI('oRowT', rowT);
  putI('oChStart', Uint32Array.from(chStart)); putI('oChLen', Uint32Array.from(chLen)); putI('oRowCh', rowCh);
  const floats = new Float32Array(Math.max(4, nf)), indices = new Uint32Array(Math.max(4, ni));
  { let o = 0; for (const a of fl) { floats.set(a, o); o += a.length; } }
  { let o = 0; for (const a of ints) { indices.set(a, o); o += a.length; } }
  const DLEN = Math.max(1, m.front.delay);
  let s = KS.N;
  for (const [name, n] of [['ou', M], ['oup', M], ['oq', NC], ['oqp', NC], ['odb', DLEN]]) { off[name] = s; s += n; }
  // where strokes land (the modes' weights) and the close mic's weights: now, and for the next stroke. Past the
  // part of the state that is read back (they don't change by themselves)
  const read = KICK_CAPACITY.st - 4 * MMAX;
  if (s > read) throw new Error('kick state too large');
  s = read;
  for (const name of ['okin', 'otop', 'okinN', 'otopN']) { off[name] = s; s += M; }
  return { floats, indices, off, stateWords: Math.ceil(s / 4) * 4, DLEN, NCH: chStart.length, model: m };
}

/** The parameter block for one batch of n samples (stroke at sample sAt, release at rAt: -1 for none). */
export function kickParams(m, lay, beater, n, { sAt = -1, sV = 0, sHold = 0, rAt = -1, outside = { front: 1, top: 0 }, land = false } = {}) {
  const buf = new ArrayBuffer(KQ_WORDS * 4), u = new Uint32Array(buf), f = new Float32Array(buf);
  const U = { n, M: m.M, Mb: m.Mb, NC: m.NC, DLEN: lay.DLEN, sAt: sAt < 0 ? 0xffffffff : sAt, rAt: rAt < 0 ? 0xffffffff : rAt, NCH: lay.NCH, land: land && sAt >= 0 ? 1 : 0 };
  KQ_U32.forEach((k, i) => { u[i] = U[k]; });
  const h = m.h, R = m.room;
  const F = { h, betaB: m.betaB * h * h, betaR: m.betaR * h * h, eps: 1e-12, Mm: R.Mm, Rm: R.Rm, Mf: R.Mf, Rf: R.Rf, Cf: R.Cf,
    mb: m.beaterMass ?? 0.06, Kb: beater.K, pb: beater.p, lb: beater.lam, gFront: m.front.gain * outside.front, sV, sHold, gTop: outside.top };
  KQ_F32.forEach((k, i) => { f[KQ_U32.length + i] = F[k]; });
  KQ_OFF.forEach((k, i) => { u[KQ_U32.length + KQ_F32.length + i] = lay.off[k]; });
  return buf;
}

/** A fresh state: everything at rest, the beater on the pedal, r at its floor. */
export function kickRestState(lay) {
  const s = new Float32Array(lay.stateWords), m = lay.model;
  s[KS.zb] = -0.02; s[KS.r] = Math.sqrt(2e-12);
  s.set(m.KIN, lay.off.okin);
  if (m.TOP) s.set(m.TOP, lay.off.otop);
  return s;
}
/** The next stroke's landing, written into a state (the kernel takes it up at that stroke). */
export function kickLanding(lay, kin, top) {
  const w = new Float32Array(2 * lay.model.M);
  w.set(kin, 0); if (top) w.set(top, lay.model.M);
  return { at: lay.off.okinN, words: top ? w : w.subarray(0, lay.model.M) };
}

/**
 * A state for a new model from the last one (by mode identity), as KickEngine.setModel keeps the motion:
 * same modes keep their displacement, the air modes theirs if there are as many, the scalars carry over.
 */
export function kickMoveState(oldM, oldLay, old, m, lay) {
  const s = kickRestState(lay);
  for (const k of ['r', 'UMm', 'UMf0', 'UMf1', 'Qf0', 'Qf1', 'zb', 'vb', 'hold', 'dprev', 'UrPrev', 'UbPrev', 'wm1', 'wm2']) s[KS[k]] = old[KS[k]];
  const at = new Map(oldM.ids.map((id, i) => [id, i]));
  m.ids.forEach((id, i) => {
    const j = at.get(id); if (j === undefined) return;
    s[lay.off.ou + i] = old[oldLay.off.ou + j]; s[lay.off.oup + i] = old[oldLay.off.oup + j];
  });
  if (oldM.NC === m.NC) for (let k = 0; k < m.NC; k++) { s[lay.off.oq + k] = old[oldLay.off.oq + k]; s[lay.off.oqp + k] = old[oldLay.off.oqp + k]; }
  // the close mic's last readings, through the new model's weights
  let a = 0, b = 0;
  for (let i = 0; i < m.M; i++) { const w = s[lay.off.otop + i]; a += w * s[lay.off.ou + i]; b += w * s[lay.off.oup + i]; }
  s[KS.wm1] = a; s[KS.wm2] = b;
  return s;
}
