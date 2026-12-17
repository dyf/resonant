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

const sel = (i) => `str == ${i}.0`;

/** Per-mode arrays that a `tune` event switches, for one part (str: its index), to the host's next values. */
export const tunable = (names) => (a) => ({
  perMode: Object.fromEntries(names.map((n) => [n, 'state'])),
  arrays: names.map((n) => ({ name: `${n}n`, kind: 'state', size: (c) => c.M, next: true })),
  events: { tune: { args: ['str'], mode: Object.fromEntries(a.parts.map((p, i) => [p, `if (${sel(i)}) { ${names.map((n) => `@${n} = ${n}n[i];`).join(' ')} }`])) } },
});

/**
 * The hands on the strings. A pluck: the finger (or pick) pulls the string with a force rising smoothly to pF
 * over pT seconds, through the weights PLK (where and how wide it holds the string, at what angle), then lets it
 * go; while it holds the string it also damps it (touch, 1/s). Damping: per string a rate (1/s) that the
 * fretting hand and the palm set (`damp` events: dv), applied implicitly, so any rate is stable.
 */
export const hands = (a) => {
  const P = a.parts;
  return {
    perMode: { PLK: 'state' }, arrays: [{ name: 'PLKn', kind: 'state', size: (c) => c.M, next: true }],
    params: ['touch'],
    states: P.flatMap((p) => [`tp_${p}`, `fp_${p}`, `tr_${p}`, `dm_${p}`]),
    s1: P.map((p) => `var g_${p} = 0.0; var tc_${p} = 0.0;
if (tp_${p} < tr_${p}) { let x = tp_${p} / tr_${p}; g_${p} = fp_${p}*x*x*(3.0 - 2.0*x); tc_${p} = touch; }
tp_${p} += h;
let kd_${p} = (dm_${p} + tc_${p})*h; let ki_${p} = 1.0 / (1.0 + kd_${p});`).join('\n'),
    p2: { force: Object.fromEntries(P.map((p) => [p, `@PLK*g_${p}`])) },
    p3: { post: Object.fromEntries(P.map((p) => [p, `un_ = (un_ + kd_${p}*@up)*ki_${p};`])) },
    events: {
      pluck: {
        args: ['str', 'pF', 'pT'],
        s: P.map((p, i) => `if (${sel(i)}) { tp_${p} = 0.0; fp_${p} = pF; tr_${p} = pT; }`).join('\n'),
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
 * Fret buzz: the next two frets towards the bridge, under the string (gaps g1, g2: m below it at rest, set with
 * the fret by a `tune` event), meet its vertical swing there (BZ1, BZ2: the modes' shapes at the frets). A one-
 * sided penalty Kf on the overlap, solved at the new step for both frets together (two Gauss-Seidel sweeps of the
 * linear solve; c: how the string gives at and between the frets, summed when it is tuned), so however stiff, it
 * cannot destabilise the step. A string that swings wide (a hard pluck, a slap, a low action) rattles on them.
 *
 * Most of the time no string is anywhere near a fret, and the sums are skipped: by Cauchy-Schwarz the swing at a
 * fret is at most sqrt(sum BZ^2/LAM . G), G the tension measure tension modulation already sums (b1, b2: those
 * first sums, made with the tables), and the frets are only looked at when that bound, with a margin, reaches them.
 */
export const fretBuzz = (a) => {
  const P = a.parts;
  return {
    params: ['Kf'],
    states: P.flatMap((p) => [`g1_${p}`, `g2_${p}`, `c11_${p}`, `c22_${p}`, `c12_${p}`, `b1_${p}`, `b2_${p}`]),
    s1: P.map((p) => `var bz_${p} = 0.0; if (2.25*b1_${p}*G_${p} > g1_${p}*g1_${p} || 2.25*b2_${p}*G_${p} > g2_${p}*g2_${p}) { bz_${p} = 1.0; }`).join('\n'),
    p2: { acc: P.flatMap((p) => [`y1_${p}`, `y2_${p}`]), mode: Object.fromEntries(P.map((p) => [p, `y1_${p} += @BZ1*@ul; y2_${p} += @BZ2*@ul;`])) },
    s2: P.map((p) => `var Fz1_${p} = 0.0; var Fz2_${p} = 0.0;
{ let q1_ = -(y1_${p} + g1_${p}); let q2_ = -(y2_${p} + g2_${p});
  if (bz_${p} > 0.5 && (q1_ > 0.0 || q2_ > 0.0)) {
    repeat (2) { Fz1_${p} = Kf*max(0.0, q1_ - c12_${p}*Fz2_${p}) / (1.0 + Kf*c11_${p}); Fz2_${p} = Kf*max(0.0, q2_ - c12_${p}*Fz1_${p}) / (1.0 + Kf*c22_${p}); }
  } }`).join('\n'),
    p3: { force: Object.fromEntries(P.map((p) => [p, `@UDH*(@BZ1*Fz1_${p} + @BZ2*Fz2_${p})`])) },
    events: {
      // with the string's new tables: its frets' gaps, and how it gives there (sums over its modes)
      tune: {
        args: ['str', 'g1', 'g2'], acc: ['ca_', 'cb_', 'cc_', 'ba_', 'bb_'],
        mode: Object.fromEntries(P.map((p, i) => [p, `if (${sel(i)}) { ca_ += @BZ1*@UDH*@BZ1; cb_ += @BZ2*@UDH*@BZ2; cc_ += @BZ1*@UDH*@BZ2;
if (@LAM > 0.0) { ba_ += @BZ1*@BZ1/@LAM; bb_ += @BZ2*@BZ2/@LAM; } }`])),
        s2: P.map((p, i) => `if (${sel(i)}) { g1_${p} = g1; g2_${p} = g2; c11_${p} = ca_; c22_${p} = cb_; c12_${p} = cc_; b1_${p} = ba_; b2_${p} = bb_; }`).join('\n'),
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

/** A magnetic pickup: the strings' velocity over its poles, sum PU_i a_i'. */
export const magneticPickup = () => ({
  p3: { acc: ['pk'], mode: { '*': 'pk += @PU*(@un - @u);' } },
  s3: 'let pickup = pk / h;',
});

/** A string instrument: one part per string (named by its string), its hands, tension modulation, its pickups. */
export function stringAssembly(id, parts, { maxModes = 1024, bridge = false } = {}) {
  return assemble({
    id, parts, maxModes,
    components: [
      tunable(['K1', 'K2', 'UD', 'UDH', 'LAM', 'PU', 'BZ1', 'BZ2', ...(bridge ? ['BR'] : [])]),
      hands,
      bends,
      ...(bridge ? [sharedBridge] : []),
      fretBuzz,
      tensionModulation(Object.fromEntries(parts.map((p) => [p, `beta_${p}`]))),
      magneticPickup(),
    ],
    outputs: ['pickup'],
    out: 'let out_pickup = pickup;',
  });
}
export const BASS_PARTS = ['E', 'A', 'D', 'G'];
export const BASS = stringAssembly('bass', BASS_PARTS);
export const GUITAR_PARTS = ['E', 'A', 'D', 'G', 'B', 'e'];
export const GUITAR = stringAssembly('guitar', GUITAR_PARTS, { bridge: true });
