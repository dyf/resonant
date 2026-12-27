/**
 * Components for assemblies (src/parts/assembly.js): what joins modal parts and feeds them. Each is a plain
 * description, or a function of the assembly so far (the tension modulation must know every implicit force).
 *
 *   volumeVelocity(parts)       each part's outward volume velocity vel_<part> (m^3/s) from its modes' VOL weights
 *   room(faces)                 the room the drum sits in, as seen by two faces: pressures pr_<face> on them
 *   shellAir()                  the air in a closed shell: modes coupled to the parts through a sparse matrix
 *   contact({ part })           a beater or stick: Hunt-Crossley contact, solved implicitly (Newton), with strokes
 *   closeMic({ part })          a mic close to a part (Rayleigh's integral): top
 *   mic(heard)                  what a mic makes of the pressure at it: inside
 *   floorMic({ part })          what the same mic hears of a part facing the floor, off it: bounce
 *   wires({ part })             snare wires lying on a part (C only)
 *   farMic({ near, far })       far-field monopoles of two faces, the near one delayed through the shell: front
 *   tensionModulation(betas)    geometric nonlinearity of membranes or strings through a scalar auxiliary variable
 *                               (energy can only fall), per part a beta (scaled by h^2)
 */

export const volumeVelocity = (parts) => ({
  perMode: { VOL: 'coef' },
  p1: { acc: parts.map((p) => `U_${p}`), mode: Object.fromEntries(parts.map((p) => [p, `U_${p} -= @VOL*(@u - @up);`])) },
  s1: parts.map((p) => `let vel_${p} = U_${p} / h;`).join(' '),
});

/**
 * The room: a mass in parallel with a resistance on the total volume velocity (the monopole), and per face a mass
 * in parallel with resistance + compliance (resistance ~ w^4 at low frequency, rho c / area above ka ~ 1).
 */
export const room = ([fa, fb]) => ({
  params: ['Mm', 'Rm', 'Mf', 'Rf', 'Cf'], states: ['UMm', 'UMf0', 'UMf1', 'Qf0', 'Qf1'],
  s1: `
let pm_ = Rm*(vel_${fa} + vel_${fb} - UMm); UMm += h*pm_/Mm;
let pfa_ = Rf*(vel_${fa} - UMf0) + Qf0/Cf; UMf0 += h*pfa_/Mf; Qf0 += h*(vel_${fa} - UMf0);
let pfb_ = Rf*(vel_${fb} - UMf1) + Qf1/Cf; UMf1 += h*pfb_/Mf; Qf1 += h*(vel_${fb} - UMf1);
let pr_${fa} = pm_ + pfa_; let pr_${fb} = pm_ + pfb_;`,
  p2: { force: { [fa]: `@VOL*pr_${fa}`, [fb]: `@VOL*pr_${fb}` } },
});

/**
 * The air in the shell: modes q_k (B1, B2: their exact step) driven by z_k = c_k . u, pushing the parts' modes
 * with -c_k (w_k q_k + z_k); the inside mic pin reads OUT_k (w_k q_k + z_k), both as this step found them (the two all
 * but cancel: read a step apart, they left a hum that grew with the step, and jumped when the rate changed). The coupling is a sparse matrix: in
 * rows on the CPU (and in chunks a subgroup each on the GPU, for z), in columns on the GPU (each mode gathers its
 * push). On the GPU each thread owns one air mode.
 */
export const NC_MAX = 256, NCH_MAX = 512, NNZ_MAX = 8192, CHUNK = 32;
export const shellAir = () => ({
  counts: ['NC', 'NCH', 'nnz'],
  arrays: [
    ...['CW', 'B1', 'B2', 'CUDH', 'OUT'].map((name) => ({ name, kind: 'coef', size: (c) => c.NC })),
    { name: 'val', kind: 'coef', size: (c) => c.nnz }, { name: 'valT', kind: 'coef', size: (c) => c.nnz },
    { name: 'rowPtr', kind: 'index', size: (c) => c.NC + 1 }, { name: 'col', kind: 'index', size: (c) => c.nnz },
    { name: 'colPtr', kind: 'index', size: (c) => c.M + 1 }, { name: 'rowT', kind: 'index', size: (c) => c.nnz },
    { name: 'chStart', kind: 'index', size: (c) => c.NCH }, { name: 'chLen', kind: 'index', size: (c) => c.NCH },
    { name: 'rowCh', kind: 'index', size: (c) => c.NC + 1 },
    ...['q', 'qp', 'z'].map((name) => ({ name, kind: 'state', size: (c) => c.NC })),
  ],
  workgroup: [{ name: 'tk', n: NC_MAX }, { name: 'chs', n: NCH_MAX }],
  load: { wgsl: `
  let own_ = li < Q.NC;
  var cw_ = 0.0; var b1_ = 0.0; var b2_ = 0.0; var cudh_ = 0.0; var ow_ = 0.0; var qk_ = 0.0; var qpk_ = 0.0;
  if (own_) { cw_ = md[Q.o_CW + li]; b1_ = md[Q.o_B1 + li]; b2_ = md[Q.o_B2 + li]; cudh_ = md[Q.o_CUDH + li]; ow_ = md[Q.o_OUT + li]; qk_ = st[Q.o_q + li]; qpk_ = st[Q.o_qp + li]; }` },
  store: { wgsl: 'if (own_) { st[Q.o_q + li] = qk_; st[Q.o_qp + li] = qpk_; }' },
  x1: {
    c: `
for (unsigned k = 0; k < NC; k++) {
  float s = 0;
  for (unsigned o = rowPtr[k]; o < rowPtr[k + 1]; o++) s += val[o]*u[col[o]];
  z[k] = s;
  const float tk = CW[k]*q[k] + s;
  for (unsigned o = rowPtr[k]; o < rowPtr[k + 1]; o++) F_[col[o]] -= val[o]*tk;
}`,
    // z_k: with subgroups each chunk of a row is one subgroup's sum (rounds: the same count for every subgroup)
    wgsl: ({ WG, subgroups }) => (subgroups ? `
    {
      let nsg = ${WG}u / sgs; let sid = li / sgs;
      for (var rd = 0u; rd < (Q.NCH + nsg - 1u) / nsg; rd++) {
        let c = rd*nsg + sid;
        var p = 0.0;
        if (c < Q.NCH) {
          let s0 = ix[Q.o_chStart + c]; let ln = ix[Q.o_chLen + c];
          for (var j = sgi; j < ln; j += sgs) { p += md[Q.o_val + s0 + j]*ush[ix[Q.o_col + s0 + j]]; }
        }
        let tot = subgroupAdd(p);
        if (sgi == 0u && c < Q.NCH) { chs[c] = tot; }
      }
    }` : `
    if (li < Q.NC) {
      var p = 0.0;
      for (var o = ix[Q.o_rowPtr + li]; o < ix[Q.o_rowPtr + li + 1u]; o++) { p += md[Q.o_val + o]*ush[ix[Q.o_col + o]]; }
      chs[li] = p;
    }`),
  },
  after1: { wgsl: ({ subgroups }) => `
    var zk_ = 0.0;
    if (own_) {
      ${subgroups ? 'for (var c = ix[Q.o_rowCh + li]; c < ix[Q.o_rowCh + li + 1u]; c++) { zk_ += chs[c]; }' : 'zk_ = chs[li];'}
      tk[li] = cw_*qk_ + zk_;
    }
    workgroupBarrier();` },
  p2: {
    pre: { '*': { wgsl: 'var airf_ = 0.0; for (var o = colPtr[i]; o < colPtr[i + 1u]; o++) { airf_ -= valT[o]*tk[rowT[o]]; }' } },
    force: { '*': { c: 'F_[i]', wgsl: 'airf_' } },
  },
  p3: { acc: ['pin'] },
  x3: {
    c: `
for (unsigned k = 0; k < NC; k++) {
  const float qn = B1[k]*q[k] - B2[k]*qp[k] - CUDH[k]*CW[k]*z[k];
  qp[k] = q[k]; q[k] = qn;
  pin += OUT[k]*(CW[k]*qp[k] + z[k]);
}`,
    wgsl: `
    if (own_) {
      let qn = b1_*qk_ - b2_*qpk_ - cudh_*cw_*zk_;
      qpk_ = qk_; qk_ = qn;
      pin += ow_*(cw_*qpk_ + zk_);
    }`,
  },
});

/**
 * The mic inside, as it hears: its diaphragm stands on a spring and the air behind it leaks round, so it loses what is slower
 * than some 40 Hz, 12 dB an octave (micKeep: how much of a step's change it keeps; 1: all of it, for good). inside.
 */
export const mic = (heard) => ({
  params: ['micKeep'], states: ['mx', 'my1', 'my2'],
  s3: `
let mx_ = ${heard};
var inside = mx_;
if (micKeep < 1.0) { let y_ = micKeep*(my1 + mx_ - mx); inside = micKeep*(my2 + y_ - my1); my1 = y_; my2 = inside; }
mx = mx_;`,
});

/**
 * A beater or stick: F = K d^p (1 + lam d'), d = how far it is into the part under it (the modes' KIN weights),
 * solved at the new step together with where the part and the beater go: d'(F) = d0 - c F (the part gives way
 * through every mode, the beater through its mass), so a stiff face on a tight head cannot destabilise the step.
 * A foot (foot: N, leg: N s/m, what the leg gives) rests on the pedal after each stroke (one at no speed is none): it catches the
 * beater back m off the head, and leans it there; hold
 * is a harder push on top. (The leg takes no more in a step than the beater's motion: mb/h.) Strokes (sV: speed, sHold: a push held after it, land: switch to the next landing's weights KINn) and releases.
 */
export const contact = ({ part }) => ({
  perMode: { KIN: 'state' }, arrays: [{ name: 'KINn', kind: 'state', size: (c) => c.M, next: true }],
  params: ['mb', 'Kb', 'pb', 'lb', 'foot', 'leg', 'back'], states: ['zb', 'vb', 'hold', 'push', 'dprev', 'Fc'],
  forces: [{ name: 'Fc', weight: 'KIN', part }],
  p2: { acc: ['wp', 'ck'], mode: { [part]: 'wp += @KIN*@ul; ck += @KIN*@UDH*@KIN;' } },
  s2: `
let on_ = hold + push; let zp_ = zb + h*vb + h*h*on_/mb; let d0_ = zp_ - wp; let cc_ = ck + h*h/mb;
var Fx_ = 0.0;
if (d0_ > 0.0) {
  var lo_ = 0.0; var hi_ = d0_ / cc_;
  var x_ = 0.5*hi_;
  if (Fc > 0.0 && Fc < hi_) { x_ = Fc; }
  repeat (30) {
    let d = d0_ - cc_*x_; let dr = (d - dprev) / h; let dp = pow(max(d, 1e-30), pb - 1.0);
    let damp = max(0.0, 1.0 + lb*dr);
    let res = x_ - Kb*dp*d*damp;
    if (res > 0.0) { hi_ = x_; } else { lo_ = x_; }
    let dphi = Kb*(pb*dp*damp + dp*d*lb/h)*cc_;
    var xn = x_ - res / (1.0 + dphi);
    if (!(xn > lo_ && xn < hi_)) { xn = 0.5*(lo_ + hi_); }
    if (abs(xn - x_) <= 1e-6*x_ + 1e-9) { x_ = xn; break; }
    x_ = xn;
  }
  Fx_ = x_;
}
Fc = Fx_;
dprev = d0_ - cc_*Fc;
var leg_ = 0.0;
if (hold > 0.0) { leg_ = min(150.0, mb/h)*vb; } else if (push > 0.0) { leg_ = min(leg, mb/h)*vb; }
vb += (on_ - Fc - leg_) / mb * h; zb += vb*h;
if (hold == 0.0 && zb < -back && vb < 0.0) { vb = 0.0; }`,
  p3: { force: { [part]: '@UDH*@KIN*Fc' } },
  events: {
    // a stroke starts at most 1 mm off the part, and never in it, wherever its ringing has it now (wq_)
    stroke: { args: ['sV', 'sHold', 'land'], s: 'vb = sV; hold = sHold; if (sV > 0.0) { push = foot; }', acc: ['wq_'], mode: { [part]: 'if (land > 0.5) { @KIN = KINn[i]; }\nwq_ += @KIN*@u;' }, s2: 'zb = min(max(zb, wq_ - 0.001), wq_); dprev = zb - wq_;' },
    release: { s: 'hold = 0.0;' },
  },
});

/**
 * A close mic over a part: Rayleigh's integral over it, sum TOP_i a_i'', as top. Its weights
 * turn with each stroke that lands somewhere new (TOPn), its last two readings read anew (else a jump). A mode's travel
 * time to the mic turns its phase: TOS_i a_i' on top (0 where the model leaves the travel time out).
 */
export const closeMic = ({ part }) => ({
  perMode: { TOP: 'state', TOS: 'state' }, arrays: ['TOPn', 'TOSn'].map((name) => ({ name, kind: 'state', size: (c) => c.M, next: true })),
  params: ['gTop'], states: ['wm1', 'wm2', 'xm1'],
  p3: { acc: ['wm', 'xm'], mode: { [part]: 'wm += @TOP*@un; xm += @TOS*@un;' } },
  s3: 'let top = (wm - 2.0*wm1 + wm2) / (h*h) + (xm - xm1) / h; wm2 = wm1; wm1 = wm; xm1 = xm;',
  events: {
    stroke: { args: ['sV', 'sHold', 'land'], acc: ['micA', 'micB', 'micC'], mode: { [part]: 'if (land > 0.5) { @TOP = TOPn[i]; @TOS = TOSn[i]; }\nmicA += @TOP*@u; micB += @TOP*@up; micC += @TOS*@u;' }, s2: 'if (land > 0.5) { wm1 = micA; wm2 = micB; xm1 = micC; }' },
  },
});

/**
 * The part that faces the floor, as the close mic hears it off the floor: weighed as closeMic's (TOP, TOS: both kept with the
 * part's own modes, where the mic stands to the drum), FDL samples late: bounce. The wires' buzz comes to the mic this way.
 */
export const floorMic = ({ part }) => ({
  perMode: { TOP: 'state', TOS: 'state' }, counts: ['FDL'], states: ['fm1', 'fm2', 'fx1', 'fpos'],
  arrays: [{ name: 'fbuf', kind: 'state', size: (c) => c.FDL }],
  p3: { acc: ['fm', 'fx'], mode: { [part]: 'fm += @TOP*@un; fx += @TOS*@un;' } },
  s3: `
let fnow_ = (fm - 2.0*fm1 + fm2) / (h*h) + (fx - fx1) / h; fm2 = fm1; fm1 = fm; fx1 = fx;
let bounce = fbuf[idx(fpos)];
once { fbuf[idx(fpos)] = fnow_; }
fpos = fpos + 1.0;
if (fpos >= f(FDL)) { fpos = 0.0; }`,
});

/**
 * Snare wires on a part (runtime/src/kick.cpp wireModel): WIRES strings of POINTS points, their ends held WP past the head by the
 * strainer. A point that would end the step beyond the head is pushed back: force = touch x depth + its loss, never a pull, all of
 * them at the step's end together, since a push at one point moves the head under the rest. That is solved in PASSES passes, each
 * stepping every force towards what its own depth asks (GS: small enough steps to settle), then on again by a share of the
 * way it came (MOMENTUM, pass by pass): 5 such passes come as near as 12 plain ones. These shares stop every shape short of its true
 * force: one that passes it (0.7 each time did, by up to 14%) can put energy in, and the drum at rest whistled faintly at 10.6 kHz for ever. Four classes of shapes and a quarter of the points: +x +y, -x +y, +x -y, -x -y.
 * The head at the points and the pushes on it go through NV combinations of the rows (WV), which say all of them.
 * wset: a loss that stills the wires as they are first laid on the head (0: they play). QP 0: thrown off.
 */
export const MOMENTUM = [1, 0, 0.4, 1, 0], PASSES = MOMENTUM.length;
export const wires = ({ WIRES, POINTS }) => {
  const HP = POINTS / 2, QP = (WIRES / 2) * HP, MV = WIRES / 2, RP = MV * HP, HALF = HP / 2, ROW = 4 * Math.ceil(HP / 4), QR = (WIRES / 2) * ROW, S = POINTS + 2, f = (x) => `${x}f`;
  const half = (code, by = ' ') => Array.from({ length: HALF }, (_, j) => code(j)).join(by);
  return {
    /* the points' rows from their NV combinations: compiled for each NV there is, half as long again if not */
    helpers: `static inline __attribute__((always_inline)) void wires_spread_(const unsigned NV, float *__restrict o, const float *__restrict V, const float *__restrict I) {
  for (unsigned l = 0; l < ${WIRES / 2}; l++, V += NV, o += ${ROW}) for (unsigned r = 0; r < ${ROW}; r++) { float s = 0; for (unsigned v = 0; v < NV; v++) s += V[v]*I[v*${HP} + r]; o[r] = s; }
}
static __attribute__((noinline)) void wires_spread(unsigned NV, float *__restrict o, const float *__restrict V, const float *__restrict I) {
  switch (NV) { ${[3, 4, 5, 6, 7].map((n) => `case ${n}: wires_spread_(${n}, o, V, I); return;`).join(' ')} default: wires_spread_(NV, o, V, I); }
}
`,
    counts: ['QP', 'NV', 'ce0', 'ce1', 'ce2', 'nFQ', 'nGG', 'nWR', 'nWV', 'nWS', 'nWP'],
    params: ['wim', 'wkc', 'wdck', 'wloss', 'wbend', 'wset'],
    arrays: [
      { name: 'FQ', kind: 'coef', size: (c) => c.nFQ }, { name: 'GG', kind: 'coef', size: (c) => c.nGG }, { name: 'GS', kind: 'coef', size: (c) => c.QP + (QR - QP) },
      { name: 'WV', kind: 'coef', size: (c) => c.nWV }, { name: 'WC', kind: 'coef', size: (c) => c.nWR }, { name: 'WP', kind: 'coef', size: (c) => c.nWR },
      { name: 'w0', kind: 'state', size: (c) => c.nWS }, { name: 'w1', kind: 'state', size: (c) => c.nWS },   // the wires now and a step ago, their ends with them
      { name: 'wd', kind: 'state', size: (c) => c.nWP },                                                    // how deep each point was
    ],
    x1: { c: `
if (QP) {
  /* each wire's own step: free of the head */
  float wn[${WIRES * S}];
  { const float s = wloss + wset, is = 1.0f/(1.0f + s);
    for (unsigned w = 0; w < ${WIRES}; w++) {
      const float *x = w0 + w*${S}, *y = w1 + w*${S}; float *z = wn + w*${S}; const float g = WC[w];
      z[0] = z[${S - 1}] = WP[w];
      for (unsigned k = 1; k <= ${POINTS}; k++) {
        const float L = x[k-1] - 2.0f*x[k] + x[k+1], P = y[k-1] - 2.0f*y[k] + y[k+1];
        z[k] = (2.0f*x[k] - (1.0f - s)*y[k] + g*L + wbend*(L - P))*is;
      }
    } }
  /* where the head goes without them, at the quarter's points, class by class: NV rows, spread over the ${WIRES / 2} (half a row's sums at once) */
  const unsigned RP = NV*${HP};
  const unsigned cb[5] = { e0, ce0, ce1, ce2, e1 };
  /* (rows of points ROW apart: whole vectors, what is past the row's end far off the head) */
  float hc[4][${QR}], pc[4][${QR}], gf[4][${QR}], de[4][${QR}], wq[4][${QR}], ff[4][${QR}], fo[4][${QR}], hr[${RP + ROW}] = {0}, pr[4][${RP + ROW}];
  float eu[4096];   /* (no more: runtime/src/kick.cpp WIRED_MOST) */
  for (unsigned i = e0; i < e1; i++) eu[i - e0] = pa_step(u[i], up[i], K1[i], K2[i], 0.0f);
  #define SPREAD(o, g) wires_spread(NV, o, WV + (g)*${WIRES / 2}*NV, hr);
  #define GATHER(o, g) { const float *V_ = WV + (g)*${WIRES / 2}*NV; for (unsigned v = 0; v < NV; v++) { float A_[${ROW}] = {0}; for (unsigned l = 0; l < ${WIRES / 2}; l++) { const float v_ = V_[l*NV + v], *I_ = pc[g] + l*${ROW}; for (unsigned r = 0; r < ${ROW}; r++) A_[r] += v_*I_[r]; } for (unsigned r = 0; r < ${HP}; r++) (o)[v*${HP} + r] = A_[r]; } }
  for (unsigned g = 0; g < 4; g++) {
    const unsigned N = cb[g+1] - cb[g]; const float *A = FQ + (cb[g] - e0)*RP, *e = eu + (cb[g] - e0);
    for (unsigned q = 0; q < RP; q += ${HALF}) {
      ${half((j) => `const float *a${j} = A + (q + ${j})*N; float s${j} = 0;`)}
      for (unsigned i = 0; i < N; i++) { const float z = e[i]; ${half((j) => `s${j} += a${j}[i]*z;`)} }
      ${half((j) => `hr[q + ${j}] = s${j};`)}
    }
    SPREAD(hc[g], g)
  }
  /* sums over the classes at the four mirrored points, and back */
  #define FOUR(o, i, q) { const float A_ = i[0][q], B_ = i[1][q], C_ = i[2][q], D_ = i[3][q], ab = A_ + B_, am = A_ - B_, cd = C_ + D_, cm = C_ - D_; o[0][q] = ab + cd; o[1][q] = am + cm; o[2][q] = ab - cd; o[3][q] = am - cm; }
  /* a quarter's points on the wires: up from the middle, or down from it */
  #define EACH(up_, down_) for (unsigned e = 0; e < 4; e++) for (unsigned l = 0; l < ${WIRES / 2}; l++) { const unsigned w_ = 2*l + e/2, o_ = l*${ROW}; if (e%2) for (unsigned r = 0; r < ${HP}; r++) { const unsigned q = o_ + r, k_ = ${HP - 1} - r; down_ } else for (unsigned r = 0; r < ${HP}; r++) { const unsigned q = o_ + r, k_ = ${HP} + r; up_ } }
  #define ALL4(x_) EACH(x_, x_)
  float hd[4][${QR}]; int any = 0;
  for (unsigned q = 0; q < ${QR}; q++) FOUR(hd, hc, q)
  for (unsigned e = 0; e < 4; e++) for (unsigned l = 0; l < ${WIRES / 2}; l++) for (unsigned r = ${HP}; r < ${ROW}; r++) { de[e][l*${ROW} + r] = -1.0f; wq[e][l*${ROW} + r] = 0; }
  ALL4(de[e][q] = wn[w_*${S} + k_ + 1] - hd[e][q]; wq[e][q] = wdck*wd[w_*${POINTS} + k_];)
  { float most = 0; for (unsigned e = 0; e < 4; e++) for (unsigned q = 0; q < ${QR}; q++) most = pa_max(most, de[e][q]); any = most > 0.0f; }
  if (any) {
    const float kk = wkc + wdck;
    float st[${QR}], off[4][${RP}];
    for (unsigned q = 0; q < ${QR}; q++) st[q] = 1.0f/(1.0f + kk*(wim + GS[q]));
    for (unsigned e = 0; e < 4; e++) for (unsigned q = 0; q < ${QR}; q++) ff[e][q] = fo[e][q] = 0;
    for (unsigned it = 0; it < ${PASSES}; it++) {
      /* (no force yet in the first pass. A combination of rows moves hardly any but itself, 7% at most: the others' share is worked
         out once, in the last pass but one, and kept for the last) */
      if (it) {
        for (unsigned q = 0; q < ${QR}; q++) FOUR(pc, ff, q)
        for (unsigned g = 0; g < 4; g++) {
          const float *G = GG + g*RP*RP, *p = pr[g]; float *o = off[g];
          GATHER(pr[g], g)
          if (it == ${PASSES - 2}) {
            for (unsigned q = 0; q < RP; q++) o[q] = 0;
            for (unsigned r = 0; r < RP; r += ${HALF}) { ${half((j) => `const float *z${j} = G + (r + ${j})*RP, p${j} = p[r + ${j}];`)} for (unsigned q = 0; q < RP; q++) o[q] += ${half((j) => `z${j}[q]*p${j}`, ' + ')}; }
          }
          for (unsigned v = 0; v < NV; v++) {
            const float *z = G + v*${HP}*(RP + 1), *y = p + v*${HP}; float own[${ROW}] = {0};
            for (unsigned r = 0; r < ${HP}; r++) { const float f_ = y[r]; for (unsigned s = 0; s < ${ROW}; s++) own[s] += z[r*RP + s]*f_; }
            if (it == ${PASSES - 2}) for (unsigned s = 0; s < ${HP}; s++) o[v*${HP} + s] -= own[s];
            for (unsigned s = 0; s < ${HP}; s++) hr[v*${HP} + s] = own[s] + (it >= ${PASSES - 2} ? o[v*${HP} + s] : 0.0f);
          }
          SPREAD(gf[g], g)
        }
        for (unsigned q = 0; q < ${QR}; q++) FOUR(hd, gf, q)
      } else for (unsigned e = 0; e < 4; e++) for (unsigned q = 0; q < ${QR}; q++) hd[e][q] = 0;
      static const float MO[${PASSES}] = { ${MOMENTUM.map((m) => f(m.toFixed(1))).join(', ')} };
      const float on = MO[it];
      for (unsigned e = 0; e < 4; e++) for (unsigned q = 0; q < ${QR}; q++) {
        const float d = de[e][q] - wim*ff[e][q] - hd[e][q], want = d > 0.0f ? kk*d - wq[e][q] : 0.0f;
        const float n_ = pa_max(0.0f, ff[e][q] + (want - ff[e][q])*st[q]);
        ff[e][q] = pa_max(0.0f, n_ + on*(n_ - fo[e][q])); fo[e][q] = n_;
      }
    }
    for (unsigned q = 0; q < ${QR}; q++) FOUR(pc, ff, q)
    ALL4(wn[w_*${S} + k_ + 1] -= wim*ff[e][q]; wd[w_*${POINTS} + k_] = de[e][q] - wim*ff[e][q] - hd[e][q];)
    for (unsigned g = 0; g < 4; g++) {
      const unsigned N = cb[g+1] - cb[g]; const float *A = FQ + (cb[g] - e0)*RP; float *o = F_ + cb[g];
      GATHER(pr[g], g)
      for (unsigned q = 0; q < RP; q += ${HALF}) {
        ${half((j) => `const float *a${j} = A + (q + ${j})*N, p${j} = pr[g][q + ${j}];`)}
        for (unsigned i = 0; i < N; i++) o[i] += ${half((j) => `a${j}[i]*p${j}`, ' + ')};
      }
    }
  } else ALL4(wd[w_*${POINTS} + k_] = de[e][q];)
  #undef FOUR
  #undef SPREAD
  #undef GATHER
  #undef EACH
  #undef ALL4
  for (unsigned k = 0; k < ${WIRES * S}; k++) { w1[k] = w0[k]; w0[k] = wn[k]; }
}` },
  };
};

/**
 * Far-field monopoles of two faces' volume accelerations (1 m), the near face's delayed by DLEN samples: front. The near
 * face looks away: what is short beside the drum beams off that way, and only its rim's share bends round the shell, less by
 * 1 / ka (the near face's sound follows with the time a / c; shade: how far in one step).
 */
export const farMic = ({ near, far }) => ({
  counts: ['DLEN'], params: ['gFront', 'shade'], states: ['UnPrev', 'UfPrev', 'round', 'dpos'],
  arrays: [{ name: 'dbuf', kind: 'state', size: (c) => c.DLEN }],
  s3: `
let aN_ = (vel_${near} - UnPrev) / h; let aF_ = (vel_${far} - UfPrev) / h;
UnPrev = vel_${near}; UfPrev = vel_${far};
let aNd_ = dbuf[idx(dpos)];
round += shade*(aN_ - round);
once { dbuf[idx(dpos)] = round; }
dpos = dpos + 1.0;
if (dpos >= f(DLEN)) { dpos = 0.0; }
let front = gFront*(aF_ + aNd_);`,
});

/**
 * Tension modulation through scalar auxiliary variables: per part, V_p = beta_p G_p^2 (G_p = sum LAM_i u_i^2, beta
 * scaled by h^2), r_p ~ sqrt(2 V_p) carried as its own state, so each part's modified energy can only fall however
 * hard it is hit, and no part's pitch glide leaks into another's (one variable for all of them did, a little). The
 * implicit forces (contacts) on a part enter its update: their weights are seen here.
 * With friction, the stretching material resists being stretched too (Kelvin and Voigt): the force is that of r + s dr/dt,
 * and param stretch = 1 + 2 s / h weighs the step's change (1: none): solved with the step, so it can only take energy out.
 */
export const tensionModulation = (betas, { friction = false } = {}) => (a) => {
  const by = friction ? 'stretch*' : '';
  const parts = Object.keys(betas), fs = a.forces;
  const on = (p) => fs.filter((f) => f.part === p);
  return {
    perMode: { LAM: 'coef' }, params: ['eps', ...(friction ? ['stretch'] : []), ...Object.values(betas)], states: parts.map((p) => `r_${p}`),
    p1: { acc: parts.map((p) => `G_${p}`), mode: Object.fromEntries(parts.map((p) => [p, `G_${p} += @LAM*@u*@u;`])) },
    s1: parts.map((p) => `let c_${p} = 4.0*${betas[p]}*G_${p} / sqrt(2.0*(${betas[p]}*G_${p}*G_${p} + eps));`).join('\n'),
    p2: {
      acc: parts.flatMap((p) => [`sav1_${p}`, `sav2_${p}`, ...on(p).map((f) => `savs_${f.name}`)]),
      mode: Object.fromEntries(parts.map((p) => [p, `let g = c_${p}*@LAM*@u; sav1_${p} += g*(@ul - @up); sav2_${p} += @UD*g*g;
${on(p).map((f) => `savs_${f.name} += g*@UDH*@${f.weight};`).join(' ')}`])),
    },
    s2: parts.map((p) => `let gy_${p} = sav1_${p}${on(p).map((f) => ` + savs_${f.name}*${f.name}`).join('')} - r_${p}*sav2_${p}; let bt_${p} = gy_${p} / (4.0 + ${by}sav2_${p}); let corr_${p} = r_${p} + ${by}bt_${p};
r_${p} = max(0.0, r_${p} + 0.5*(gy_${p} - ${by}bt_${p}*sav2_${p}));`).join('\n'),
    p3: { force: Object.fromEntries(parts.map((p) => [p, `-(@UD*c_${p}*@LAM*@u*corr_${p})`])) },
  };
};
