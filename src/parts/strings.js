/**
 * Components for strings (src/parts/assembly.js), and the string instruments as assemblies (the bass, the
 * guitar): a part per string (both polarizations in it), their tension modulation, the hands (plucks; damping by the fretting hand,
 * the palm, a finger on the string), retuning at the frets, and the pickups.
 *
 * The host computes each string's tables (src/strings/model.js) and writes them into the next arrays; a `tune`
 * event switches one string to them at its sample, keeping the modes' motion (a hammer-on, a slide's step, a new
 * note on a ringing string). A `pluck` switches the string's plucking weights the same way.
 */
import { assemble } from './assembly.js';
import { tensionModulation } from './components.js';
import { BASS_DEFAULTS, GUITAR_DEFAULTS } from '../strings/model.js';

const sel = (i) => `str == ${i}.0`;

/** Per-mode arrays that a `tune` event switches, for one part (str: its index), to the host's next values. */
export const tunable = (names) => (a) => ({
  perMode: Object.fromEntries(names.map((n) => [n, 'state'])),
  arrays: names.map((n) => ({ name: `${n}n`, kind: 'state', size: (c) => c.M, next: true })),
  events: { tune: { args: ['str'], mode: Object.fromEntries(a.parts.map((p, i) => [p, `if (${sel(i)}) { ${names.map((n) => `@${n} = ${n}n[i];`).join(' ')} }`])) } },
});

/**
 * The hands on the strings. A pluck: the finger (or pick) pulls the string with a force rising smoothly to pF
 * over pT seconds, through the weights PLK (where and how wide it holds the string, at what angle), then the string
 * slips off it over pS seconds (none: at once); while it holds the string it also damps it (touch, 1/s). Damping: per string a rate (1/s) that the
 * fretting hand and the palm set (`damp` events: dv), applied implicitly, so any rate is stable.
 */
export const hands = (a) => {
  const P = a.parts;
  return {
    perMode: { PLK: 'state' }, arrays: [{ name: 'PLKn', kind: 'state', size: (c) => c.M, next: true }],
    params: ['touch'],
    states: P.flatMap((p) => [`tp_${p}`, `fp_${p}`, `tr_${p}`, `ts_${p}`, `dm_${p}`]),
    s1: P.map((p) => `var g_${p} = 0.0; var tc_${p} = 0.0;
if (tp_${p} < tr_${p}) { let x = tp_${p} / tr_${p}; g_${p} = fp_${p}*x*x*(3.0 - 2.0*x); tc_${p} = touch; }
else if (tp_${p} < tr_${p} + ts_${p}) { let x = 1.0 - (tp_${p} - tr_${p}) / ts_${p}; g_${p} = fp_${p}*x*x*(3.0 - 2.0*x); tc_${p} = touch*x; }
tp_${p} += h;
let kd_${p} = (dm_${p} + tc_${p})*h; let ki_${p} = 1.0 / (1.0 + kd_${p});`).join('\n'),
    p2: { force: Object.fromEntries(P.map((p) => [p, `@PLK*g_${p}`])) },
    p3: { post: Object.fromEntries(P.map((p) => [p, `un_ = (un_ + kd_${p}*@up)*ki_${p};`])) },
    events: {
      pluck: {
        args: ['str', 'pF', 'pT', 'pS'],
        s: P.map((p, i) => `if (${sel(i)}) { tp_${p} = 0.0; fp_${p} = pF; tr_${p} = pT; ts_${p} = pS; }`).join('\n'),
        mode: Object.fromEntries(P.map((p, i) => [p, `if (${sel(i)}) { @PLK = PLKn[i]; }`])),
      },
      damp: { args: ['str', 'dv'], s: P.map((p, i) => `if (${sel(i)}) { dm_${p} = dv; }`).join('\n') },
    },
  };
};

/**
 * Bends and vibrato: extra tension dT (N) on a string, pulling every mode up through the same term tension
 * modulation uses (a force -dT LAM_i a_i: the fundamental's w^2 rises by dT k^2/mu, exactly as more tension
 * raises it). A `bend` event sets a string's target tension (bT) and vibrato depth (vT, N); both glide there
 * (bendA a sample: a finger takes tens of milliseconds); the vibrato is one oscillator for all strings (vibC,
 * vibS: its step), kept on the unit circle.
 */
export const bends = (a) => {
  const P = a.parts;
  return {
    params: ['bendA', 'vibC', 'vibS'],
    states: ['vc', 'vs', ...P.flatMap((p) => [`bt_${p}`, `bT_${p}`, `vd_${p}`, `vdT_${p}`])],
    s1: `{ let c_ = vc*vibC - vs*vibS; let s_ = vc*vibS + vs*vibC; let r_ = 1.5 - 0.5*(c_*c_ + s_*s_); vc = c_*r_; vs = s_*r_; }
${P.map((p) => `bt_${p} += (bT_${p} - bt_${p})*bendA; vd_${p} += (vdT_${p} - vd_${p})*bendA; let dT_${p} = bt_${p} + vd_${p}*vs;`).join('\n')}`,
    p2: { force: Object.fromEntries(P.map((p) => [p, `-(dT_${p}*@LAM*@u)`])) },
    events: { bend: { args: ['str', 'bT', 'vT'], s: P.map((p, i) => `if (${sel(i)}) { bT_${p} = bT; vdT_${p} = vT; }`).join('\n') } },
  };
};

/**
 * The frets: a string swinging wide enough (a hard pluck, a slap, a low action) meets any of the reach frets past the one
 * it is stopped at, and rattles on them. The modes' shapes there are one table for every string (SZ, times the string's
 * norm nz: src/strings/model.js fretTables), its gaps the action's share and the neck's bow. A one-sided penalty Kf on the
 * overlap, solved at the new step for the frets it meets together (the deepest TOUCH of them: Gauss-Seidel sweeps, with how
 * the string gives at and between them), so however stiff, it cannot destabilise the step.
 *
 * Most of the time no string is anywhere near a fret, and the sums are skipped: by Cauchy-Schwarz the swing at a fret is
 * at most sqrt(sum SZ^2/LAM . G), G the tension measure tension modulation already sums; lim is the G at which it could
 * reach the first of them. The tune event brings the fret a string is stopped at, the action (m) and the pickups' blend.
 */
const TOUCH = 4, SWEEPS = 12, MARGIN = 1.7;   // (the margin: G is the step's start's)
export const frets = (reach) => (a) => {
  const P = a.parts, start = (p) => (p ? `e${p - 1}` : '0u'), rows = Math.ceil(reach / 8);
  // the deepest overlaps: q (m), at (which fret), n of them
  const insert = (v, f, u) => `if (p_ > 0.0${f}) { if (n_ < ${TOUCH}${u}) { at_[n_] = a_; q_[n_] = p_; n_++; }
        else { ${v} w_ = 0${u}; for (${v} k_ = 1${u}; k_ < ${TOUCH}${u}; k_++) { if (q_[k_] < q_[w_]) { w_ = k_; } } if (p_ > q_[w_]) { at_[w_] = a_; q_[w_] = p_; } } }`;
  const c = (p, k) => `
  if (${MARGIN}f*G_${p} > lim_${p}) {
    const unsigned s_ = ${start(k)}, N_ = v${k} - s_, f_ = (unsigned)fr_${p};
    const float *__restrict U_ = u + s_, *__restrict L_ = LAM + s_, *__restrict H_ = UDH + s_; float *__restrict W_ = F_ + s_;
    float gv_ = 0; for (unsigned i = 0; i < N_; i++) gv_ += L_[i]*U_[i]*U_[i];
    unsigned at_[${TOUCH}], n_ = 0; float q_[${TOUCH}];
    for (unsigned a_ = 0; a_ < ${reach}u && f_ + a_ < NF; a_++) {
      const float g_ = act_${p}*FH[a_] + relief*FR[f_ + a_ + 1u];
      if (${MARGIN}f*gv_*BF[f_]*QF[a_] <= g_*g_) continue;
      const float *__restrict z_ = SZ + a_*NZ; float y_ = 0;
      for (unsigned i = 0; i < N_; i++) y_ += z_[i]*W_[i];
      const float p_ = -(nz_${p}*y_ + g_);
      ${insert('unsigned', 'f', 'u')}
    }
    if (n_) {
      float C_[${TOUCH}][${TOUCH}], P_[${TOUCH}] = {0};
      for (unsigned x_ = 0; x_ < n_; x_++) for (unsigned y_ = 0; y_ <= x_; y_++) {
        const float *__restrict zx_ = SZ + at_[x_]*NZ, *__restrict zy_ = SZ + at_[y_]*NZ; float s2_ = 0;
        for (unsigned i = 0; i < N_; i++) s2_ += zx_[i]*zy_[i]*H_[i];
        C_[x_][y_] = C_[y_][x_] = s2_*nz_${p}*nz_${p};
      }
      for (unsigned r_ = 0; r_ < ${SWEEPS}u; r_++) for (unsigned x_ = 0; x_ < n_; x_++) {
        float t_ = q_[x_]; for (unsigned y_ = 0; y_ < n_; y_++) if (y_ != x_) t_ -= C_[x_][y_]*P_[y_];
        P_[x_] = pa_max(0.0f, Kf*t_/(1.0f + Kf*C_[x_][x_]));
      }
      for (unsigned x_ = 0; x_ < n_; x_++) { const float *__restrict z_ = SZ + at_[x_]*NZ; const float w_ = P_[x_]*nz_${p}; for (unsigned i = 0; i < N_; i++) W_[i] += w_*z_[i]*H_[i]; }
    }
  }`;
  // on the GPU the sums are the workgroup's, so whether to make them must be one answer for all its threads
  const w = (p, k, { WG, J }) => `
  if ((near_ & ${1 << k}u) != 0u) {
    let s_ = ${k ? `Q.e${k - 1}` : '0u'}; let f_ = u32(fr_${p});
    var y_: array<f32, ${8 * rows}>;
    for (var j = 0u; j < ${J}u; j++) { let i = li + j*${WG}u; if (i >= s_ && i < Q.v${k}) { for (var a_ = 0u; a_ < ${reach}u; a_++) { y_[a_] += md[Q.o_SZ + a_*Q.NZ + i - s_]*rg_F_[j]; } } }
    ${Array.from({ length: rows }, (_, r) => `{ let S_ = sum8(vec4f(y_[${8 * r}], y_[${8 * r + 1}], y_[${8 * r + 2}], y_[${8 * r + 3}]), vec4f(y_[${8 * r + 4}], y_[${8 * r + 5}], y_[${8 * r + 6}], y_[${8 * r + 7}]), li, sgi, sgs); for (var b_ = 0u; b_ < 4u; b_++) { y_[${8 * r}u + b_] = S_[0][b_]; y_[${8 * r + 4}u + b_] = S_[1][b_]; } }`).join('\n    ')}
    var at_: array<u32, ${TOUCH}>; var q_: array<f32, ${TOUCH}>; var n_ = 0u;
    for (var a_ = 0u; a_ < ${reach}u; a_++) {
      if (f_ + a_ >= Q.NF) { break; }
      let p_ = -(nz_${p}*y_[a_] + act_${p}*md[Q.o_FH + a_] + relief*md[Q.o_FR + f_ + a_ + 1u]);
      ${insert('var', '', 'u')}
    }
    var c_: array<f32, 10>;
    for (var j = 0u; j < ${J}u; j++) { let i = li + j*${WG}u; if (i >= s_ && i < Q.v${k}) {
      let zo_ = Q.o_SZ + i - s_; var z_: array<f32, ${TOUCH}>; for (var x_ = 0u; x_ < n_; x_++) { z_[x_] = md[zo_ + at_[x_]*Q.NZ]; }
      var m_ = 0u; for (var x_ = 0u; x_ < ${TOUCH}u; x_++) { for (var b_ = 0u; b_ <= x_; b_++) { c_[m_] += z_[x_]*z_[b_]*rg_UDH[j]; m_++; } }
    } }
    { let S_ = sum8(vec4f(c_[0], c_[1], c_[2], c_[3]), vec4f(c_[4], c_[5], c_[6], c_[7]), li, sgi, sgs); for (var b_ = 0u; b_ < 4u; b_++) { c_[b_] = S_[0][b_]; c_[4u + b_] = S_[1][b_]; } }
    { let S_ = sum8(vec4f(c_[8], c_[9], 0.0, 0.0), vec4f(0.0), li, sgi, sgs); c_[8] = S_[0].x; c_[9] = S_[0].y; }
    var P_: array<f32, ${TOUCH}>; let nn_ = nz_${p}*nz_${p};
    for (var r_ = 0u; r_ < ${SWEEPS}u; r_++) { for (var x_ = 0u; x_ < n_; x_++) {
      var t_ = q_[x_];
      for (var b_ = 0u; b_ < n_; b_++) { if (b_ != x_) { let hi_ = max(x_, b_); t_ -= nn_*c_[hi_*(hi_ + 1u)/2u + min(x_, b_)]*P_[b_]; } }
      P_[x_] = max(0.0, Kf*t_/(1.0 + Kf*nn_*c_[x_*(x_ + 1u)/2u + x_]));
    } }
    for (var j = 0u; j < ${J}u; j++) { let i = li + j*${WG}u; if (i >= s_ && i < Q.v${k}) {
      for (var x_ = 0u; x_ < n_; x_++) { rg_F_[j] += P_[x_]*nz_${p}*md[Q.o_SZ + at_[x_]*Q.NZ + i - s_]*rg_UDH[j]; }
    } }
  }`;
  return {
    params: ['Kf', 'relief', ...P.map((p) => `nzo_${p}`)],
    counts: ['NZ', 'ZS', 'NF', ...P.map((_, k) => `v${k}`)],
    arrays: [{ name: 'SZ', kind: 'coef', size: (n) => n.ZS }, { name: 'FH', kind: 'coef', size: (n) => n.NF }, { name: 'QF', kind: 'coef', size: (n) => n.NF },
      { name: 'FR', kind: 'coef', size: (n) => n.NF + 1 }, { name: 'BF', kind: 'coef', size: (n) => n.NF + 1 }, { name: 'NW', kind: 'coef', size: (n) => n.NF + 1 }],
    states: P.flatMap((p) => [`fr_${p}`, `act_${p}`, `mx_${p}`, `lim_${p}`, `nz_${p}`]),
    workgroup: [{ name: 'nearw' }],
    x2: {
      c: `{${P.map(c).join('')}\n}`,
      wgsl: ({ WG, J }) => `{
  if (li == 0u) { var m_ = 0u; ${P.map((p, k) => `if (${MARGIN}*G_${p} > lim_${p}) { m_ |= ${1 << k}u; }`).join(' ')} nearw = m_; }
  let near_ = workgroupUniformLoad(&nearw);${P.map((p, k) => w(p, k, { WG, J })).join('')}
}`,
    },
    events: {
      tune: {
        args: ['str', 'fr', 'act', 'mx'],
        s: P.map((p, i) => `if (${sel(i)}) { fr_${p} = fr; act_${p} = act; mx_${p} = mx; nz_${p} = nzo_${p}*NW[idx(fr)]; lim_${p} = 1e30;
var a_ = 0.0; repeat (${reach}) { if (fr + a_ + 1.0 > f(NF)) { break; } let g_ = act*FH[idx(a_)] + relief*FR[idx(fr + a_) + 1]; lim_${p} = min(lim_${p}, g_*g_/(BF[idx(fr)]*QF[idx(a_)])); a_ += 1.0; } }`).join('\n'),
      },
    },
  };
};

/**
 * The strings ring each other through the bridge, which gives a little (give, m/N): the force a string pulls it with
 * (the sum of BR_i a_i over its vertical modes) moves the others' ends, and that drives their modes by the same
 * weights. (Its effect on the string itself is in its pitch and losses as measured.) The same both ways, so it passes
 * energy between strings and makes none.
 */
export const sharedBridge = (a) => {
  const P = a.parts;
  return {
    perMode: { BR: 'coef' }, params: ['give'],
    p1: { acc: P.map((p) => `br_${p}`), mode: Object.fromEntries(P.map((p) => [p, `br_${p} += @BR*@u;`])) },
    s1: `let bsum = ${P.map((p) => `br_${p}`).join(' + ')};\n${P.map((p) => `let bf_${p} = give*(bsum - br_${p});`).join('\n')}`,
    p2: { force: Object.fromEntries(P.map((p) => [p, `@BR*bf_${p}`])) },
  };
};

/**
 * Two magnetic pickups: a pole's flux through the string falls with their distance, 1/(r^2 + pole^2)^(3/2), r from how high the
 * string is over the pole (dist, plus its up-and-down swing) and how far beside it (off, plus its swing along the body); the
 * coil makes a voltage of how fast that changes. So a wide swing sounds brighter, and the swing along the body is
 * heard only where the string is not over the pole's middle. mg: the string's steel (src/strings/model.js pickupGain),
 * over the step. A string stopped at another fret keeps its motion, so where it is over the poles is read again with
 * its new weights (no jump in the flux).
 */
export const magneticPickups = (a) => {
  const P = a.parts, sums = (p) => [`ya_${p}`, `za_${p}`, `yb_${p}`, `zb_${p}`];
  const add = (p, k, u) => `let a_ = @PA*${u}; let b_ = @PB*${u}; if (i < v${k}) { ya_${p} += a_; yb_${p} += b_; } else { za_${p} += a_; zb_${p} += b_; }`;
  const one = (p, k, w) => `{ let d_ = dist_${p} + 0.5*(y${k}_${p} + y${k}o_${p}); let z_ = off + 0.5*(z${k}_${p} + z${k}o_${p}); let r2_ = d_*d_ + z_*z_ + pole2;
flux_ += ${w}*mg_${p}*(d_*(y${k}_${p} - y${k}o_${p}) + z_*(z${k}_${p} - z${k}o_${p})) / (r2_*r2_*sqrt(r2_)); }`;
  return {
    params: ['off', 'pole2', ...P.flatMap((p) => [`dist_${p}`, `mg_${p}`])],
    states: P.flatMap((p) => [`yao_${p}`, `zao_${p}`, `ybo_${p}`, `zbo_${p}`]),
    p3: { acc: P.flatMap(sums), mode: Object.fromEntries(P.map((p, k) => [p, add(p, k, '@un')])) },
    s3: `var flux_ = 0.0;
${P.map((p) => `${one(p, 'a', `(1.0 - mx_${p})`)}\n${one(p, 'b', `mx_${p}`)}
yao_${p} = ya_${p}; zao_${p} = za_${p}; ybo_${p} = yb_${p}; zbo_${p} = zb_${p};`).join('\n')}
let pickup = flux_;`,
    events: {
      tune: {
        args: ['str'], acc: ['ta_', 'tb_', 'tc_', 'td_'],
        mode: Object.fromEntries(P.map((p, k) => [p, `if (${sel(k)}) { let a_ = @PA*@u; let b_ = @PB*@u; if (i < v${k}) { ta_ += a_; tc_ += b_; } else { tb_ += a_; td_ += b_; } }`])),
        s2: P.map((p, k) => `if (${sel(k)}) { yao_${p} = ta_; zao_${p} = tb_; ybo_${p} = tc_; zbo_${p} = td_; }`).join('\n'),
      },
    },
  };
};

/** A string instrument: one part per string (named by its string), its hands, tension modulation, its pickups. */
export function stringAssembly(id, parts, { maxModes = 1024, bridge = false, reach } = {}) {
  return assemble({
    id, parts, maxModes,
    components: [
      tunable(['K1', 'K2', 'UD', 'UDH', 'LAM', 'PA', 'PB', ...(bridge ? ['BR'] : [])]),
      hands,
      bends,
      ...(bridge ? [sharedBridge] : []),
      frets(reach),
      tensionModulation(Object.fromEntries(parts.map((p) => [p, `beta_${p}`]))),
      magneticPickups,
    ],
    outputs: ['pickup'],
    out: 'let out_pickup = pickup;',
  });
}
export const BASS_PARTS = ['E', 'A', 'D', 'G'];
export const BASS = stringAssembly('bass', BASS_PARTS, { reach: BASS_DEFAULTS.reach });
export const GUITAR_PARTS = ['E', 'A', 'D', 'G', 'B', 'e'];
export const GUITAR = stringAssembly('guitar', GUITAR_PARTS, { bridge: true, reach: GUITAR_DEFAULTS.reach });
