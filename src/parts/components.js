/**
 * Components for assemblies (src/parts/assembly.js): what joins modal parts and feeds them. Each is a plain
 * description, or a function of the assembly so far (the tension modulation must know every implicit force).
 *
 *   volumeVelocity(parts)       each part's outward volume velocity vel_<part> (m^3/s) from its modes' VOL weights
 *   room(faces)                 the room the drum sits in, as seen by two faces: pressures pr_<face> on them
 *   shellAir()                  the air in a closed shell: modes coupled to the parts through a sparse matrix
 *   contact({ part })           a beater or stick: Hunt-Crossley contact, solved implicitly (Newton), with strokes
 *   closeMic({ part })          a mic close to a part (Rayleigh's integral): top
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
 * The shell's echo: the air modes above the few shellAir holds, too many to couple one by one (a 22" kick has ~18,000
 * below 12 kHz), as NE resonators spread as they are and decaying as the shell's walls and pillow absorb (Sabine).
 * They hear the pressure the head makes by the batter a sample late (top: the blow, mostly) and the inside mic hears
 * them: the click's ring in the shell. They do not push back on the heads (at these frequencies the heads' own
 * modes radiate next to nothing). The CPU runs them in a loop; on the GPU each thread takes every WG-th one.
 */
export const NE_MAX = 512;
export const shellEcho = () => ({
  counts: ['NE'], states: ['topP'],
  arrays: [
    ...['EB1', 'EB2', 'EG', 'EO'].map((name) => ({ name, kind: 'coef', size: (c) => c.NE })),
    ...['ye', 'yep'].map((name) => ({ name, kind: 'state', size: (c) => c.NE })),
  ],
  p3: { acc: ['pin'] },
  x3: {
    c: `
for (unsigned k = 0; k < NE; k++) {
  const float yn = EB1[k]*ye[k] - EB2[k]*yep[k] + EG[k]*topP;
  yep[k] = ye[k]; ye[k] = yn;
  pin += EO[k]*yn;
}`,
    wgsl: ({ WG }) => `
    for (var k = li; k < Q.NE; k += ${WG}u) {
      let y0 = st[Q.o_ye + k];
      let yn = md[Q.o_EB1 + k]*y0 - md[Q.o_EB2 + k]*st[Q.o_yep + k] + md[Q.o_EG + k]*topP;
      st[Q.o_yep + k] = y0; st[Q.o_ye + k] = yn;
      pin += md[Q.o_EO + k]*yn;
    }`,
  },
  s3: 'topP = top;',
});

/**
 * A beater or stick: F = K d^p (1 + lam d'), d = how far it is into the part under it (the modes' KIN weights),
 * solved at the new step together with where the part and the beater go: d'(F) = d0 - c F (the part gives way
 * through every mode, the beater through its mass), so a stiff face on a tight head cannot destabilise the step.
 * Strokes (sV: speed, sHold: a push held after it, land: switch to the next landing's weights KINn) and releases.
 */
export const contact = ({ part }) => ({
  perMode: { KIN: 'state' }, arrays: [{ name: 'KINn', kind: 'state', size: (c) => c.M, next: true }],
  params: ['mb', 'Kb', 'pb', 'lb'], states: ['zb', 'vb', 'hold', 'dprev', 'Fc'],
  forces: [{ name: 'Fc', weight: 'KIN', part }],
  p2: { acc: ['wp', 'ck'], mode: { [part]: 'wp += @KIN*@ul; ck += @KIN*@UDH*@KIN;' } },
  s2: `
let zp_ = zb + h*vb + h*h*hold/mb; let d0_ = zp_ - wp; let cc_ = ck + h*h/mb;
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
if (hold > 0.0) { leg_ = 150.0*vb; }
vb += (hold - Fc - leg_) / mb * h; zb += vb*h;
if (hold == 0.0 && zb < -0.01 && vb < 0.0) { vb = 0.0; }`,
  p3: { force: { [part]: '@UDH*@KIN*Fc' } },
  events: {
    // a stroke starts at most 1 mm off the part, and never in it, wherever its ringing has it now (wq_)
    stroke: { args: ['sV', 'sHold', 'land'], s: 'vb = sV; hold = sHold;', acc: ['wq_'], mode: { [part]: 'if (land > 0.5) { @KIN = KINn[i]; }\nwq_ += @KIN*@u;' }, s2: 'zb = min(max(zb, wq_ - 0.001), wq_); dprev = zb - wq_;' },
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

/** Far-field monopoles of two faces' volume accelerations (1 m), the near face's delayed by DLEN samples: front. */
export const farMic = ({ near, far }) => ({
  counts: ['DLEN'], params: ['gFront'], states: ['UnPrev', 'UfPrev', 'dpos'],
  arrays: [{ name: 'dbuf', kind: 'state', size: (c) => c.DLEN }],
  s3: `
let aN_ = (vel_${near} - UnPrev) / h; let aF_ = (vel_${far} - UfPrev) / h;
UnPrev = vel_${near}; UfPrev = vel_${far};
let aNd_ = dbuf[idx(dpos)];
once { dbuf[idx(dpos)] = aN_; }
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
