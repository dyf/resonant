import { lit } from '../lang/geometry.js';
import { controlOf } from '../lang/control.js';
import { THICKNESS, WASH, DAMPING, MALLET, slider, hold, about } from './controls.js';
import { DRUM_GESTURES, PEDAL_GESTURES } from './gestures.js';
import { tuneSource } from './tune.js';
/**
 * Hi-hat: two cymbals facing each other, drawn side by side (top cymbal left,
 * bottom right). Each is the cymbal's stiff plate with its stretching crash
 * (src/engine/coupling.js). The engine's contact (spec.contact) presses the
 * pair of cells that face each other apart whenever they meet: the top cymbal's
 * cell at (i, j) faces the bottom one's at (i + G/2, j).
 *
 * The top cymbal is clamped at its centre to the rod, which the pedal moves
 * (the engine's actuator, ex.act). The top cymbal is simulated in the rod's
 * frame: its displacement is relative to the rod, it feels the rod's
 * acceleration as a body force (actA), and the gap to the bottom cymbal is
 * the rest separation (field gap) plus the rod's position (actZ). Pedal up:
 * the rod sits OPEN above the closed position; pedal down: PRESS below it, so
 * the cymbals clamp together and bend.
 *
 * Displacement unit: about a millimetre at the edge (see MM).
 */
const XC = 16 / 31, RD = 13.5 / 31;           // disc centre offset and radius in units of the grid R (R = G * 31/64): 2.5 empty cells between the discs, so the plate stencils never reach across
// a hat is thick for its size: stiffer than the cymbal's plate by this. With free rims a disc's lowest tones are its
// two-lobed bends, 180-250 Hz; the next, 400-450 Hz, are where real hats' strong low tones are (390-425 Hz). (With
// rims held still 1.7 did that; set free at 1.7 they fell to 65-90 Hz and the wash swung them up and down.) The wash
// (vk) and the stiffness's own loss (s1) grew with it, as its square and as it: a stiffer plate bends less for a
// stroke, so the same wash stretches it less, and its tones are higher for the same waves
const STIFF = 4.7;
// the grid R the hat was tuned on (the offline renders' 88): every grid plays that pair of plates, its stiffness per
// step going as (R / R_TUNED)^2 (as the cymbal's: src/instruments/cymbal.js)
const R_TUNED = 42.625;
const TUNE = tuneSource('hihat', R_TUNED / 88);
export const MM = 0.14;                       // displacement units per millimetre: a full stick hit moves the edge ~1.5 mm (0.21 units)
// how far the rims stray from true (mm, the waves' scale: about 0.3 mm rms, 1 mm at most), so a closing pair meets at
// scattered places round the rim instead of all along one side
const RIM_WAVE = 0.5;
// the clutch's felts: a cell of the top cymbal's middle alone on them would ring at this (Hz)
// (a stroke tilts the top about 1.8 mm at the rim whatever this is, from 150 to 3000; the softer, the further the
// whole top moves, and in single floats its slow drift rounds differently on the GPU and the CPU)
const FELT = 1500;
const NU = 0.3;   // Poisson's ratio (brass)

/** The facing pairs (top cells), the offset to their partners, and the narrowest rest gap. */
function pairsOf(grid) {
  const off = grid.G / 2, pairs = [];
  let gapMin = Infinity;
  for (const k of grid.ix) if (grid.fields.gap[k] < 1e8 && grid.inside[k + off]) { pairs.push(k); gapMin = Math.min(gapMin, grid.fields.gap[k]); }
  return { off, pairs, gapMin };
}

// the two discs (top cymbal x < 0): rho, distance from the disc's centre in disc radii; xl, across it
const DISC = [
  { name: 'rho', args: ['x', 'y'], body: `var cx = ${lit(XC)}; if (x < 0.0) { cx = -${lit(XC)}; } return hypot(x - cx, y)/${lit(RD)};` },
  { name: 'xl', args: ['x', 'y'], body: `var cx = ${lit(XC)}; if (x < 0.0) { cx = -${lit(XC)}; } return (x - cx)/${lit(RD)};` },
  // the rims aren't true: how far (mm) the pair's separation strays from a smooth bow at a place on the top disc,
  // a few waves round the rim (2 to 7 a turn). The angle's multiples from the place's cosine and sine
  // (Chebyshev's recurrences: plain arithmetic, the same bits in every runtime, as atan2 would not be)
  { name: 'wavy', args: ['x', 'y'], body: `
    let r = hypot(x + ${lit(XC)}, y); var c = 1.0; var s = 0.0; if (r > 1e-9) { c = (x + ${lit(XC)})/r; s = y/r; }
    var w = 0.0; var cn = 1.0; var sn = 0.0;
    ${[[0, 0], [0, 0], [0.55, 0.3], [0.45, -0.8], [0.3, 0.5], [0.3, 1.0], [0.2, -0.4], [0.2, 0.9]].map(([a, ph], n) => n === 0 ? '' : `
    let cm${n} = cn*c - sn*s; let sm${n} = sn*c + cn*s; cn = cm${n}; sn = sm${n};${a ? ` w = w + ${lit(a)}*(cn*${lit(Math.cos(ph))} + sn*${lit(Math.sin(ph))});` : ''}`).join('')}
    return w*${lit(RIM_WAVE)};` },
];

export const hihat = {
  id: 'hihat',
  name: 'Hi-hat',
  controls: [
    about(THICKNESS, 'How stiff the two cymbals are: thicker is higher and brighter. By default their lowest tones are at about 390-425 Hz, as real hats\'.'),
    WASH,
    slider('pedal', 'Pedal', ['open', 'closed, pressed'], 0.15, { on: 'rod',
      about: 'Where the foot holds the pedal: 0 open, the cymbals 9 mm apart at the rod; about 0.6 half open, sizzling as they touch; closed from 0.75; 1 pressed 2 mm together. A score moves it with the pedal gesture.' }),
    hold('foot', 'Foot (or hold F)', 'Chick: hold to close', 'foot',
      { about: 'The foot coming down while held, the cymbals clapping shut (the "chick"), and back up when let go.' }),
    about(DAMPING, 'A hand on the metal: open, the lowest tones ring (60 dB down) for about 20 s at 0, 0.4 s at 1.'),
    about(MALLET, 'What strikes it: felt touches it for about 1 ms; a wood stick 0.06 ms, a bright tick.')],
  look: 2,
  // where Auto runs it: a big grid for the plates, and stiff (19 steps a sample on 88², 6 on the GPU's 48², 3 on the
  // CPU's 42²):
  // a CPU thread spends ~0.3 of itself on 42×42, ~0.45 on 48×48, ~0.9 on 56×56. (Not 40²: a plate of so few cells
  // rang as fewer, barer tones, a third as noisy as the fine grid's against 42²'s 0.6, for 17% less time)
  prefer: 'gpu', cpuCost: 0.4,
  gestures: [...DRUM_GESTURES, ...PEDAL_GESTURES],
  // the mic hears the plates' velocity: against real hats' recordings, an acceleration pickup left the 1-5 kHz wash
  // 12 dB short of the highs. The gain sets the hat about level with the ride (test/native/test_real.py,
  // test_balance): stiffened 4.7 times, the plates swing less for a stroke, and at the old acceleration pickup's gain
  // below its 1.8 kHz turn (11.3 * 2 pi 1800 / 48000 = 2.66) the hat was 15 dB under the ride
  output: { pickup: 'velocity', gain: 13.6 },
  // the GPU runs each cymbal in its own workgroup (engine/wgsl-split.js), the two meeting at a barrier every step, a
  // few µs whatever the grid: so the step count sets its cost. Live it plays 48² (6 steps a sample). On an RTX 5070 Ti,
  // the GPU kit with a stroke every quarter second ran half-open (the plates touching, every step) at 1.21× real time
  // with the hat on 48², 0.78× on 56², 0.64× on 64² (10 steps), and on 88² (19) under real time even open. Offline
  // renders take the 88² it was tuned on (fine)
  grid: { gpu: { G: 48, R: 23.25 }, cpu: { G: 42, R: 20.34375 }, fine: 88, tuned: 88 },
  draw: { xc: XC, rd: RD },
  stepsPerSample: { gpu: 19, cpu: 19 },   // the tests' fixed step count (48 kHz, stiffest setting); the page uses steps()
  params: ['mu2', 's0', 's1', 'vk', 'ck', 'cl', 'cv', 'cf', 'sf', 'sq', 'sm', 'cx', 'sc', 'rk'],
  ramps: ['mu2'],                   // glides through a batch when the control moves (engine/params.js)
  fields: ['dk', 'top', 'clamp', 'gap', 'felt'],
  carries: ['lp'],
  helpers: [],
  coupling: { kind: 'stretch', strength: 'vk' },
  // the cells facing each other G/2 apart; gap: rest separation of the top cell from the one it faces (huge: never meet)
  contact: { field: 'gap', offset: (grid) => grid.G / 2, K: 'ck', lam: 'cl', visc: 'cv', friction: 'cf', squeeze: 'sq', squeezeMin: 'sm', shutBy: 0.5 * MM, shutK: 100 },
  geometry: {   // in the instrument language (src/lang/geometry.js)
    helpers: DISC,
    // no hole for the rod: the clamp holds the middle (rho < 0.17) whatever it is. With the hole (r > 0.1) outside, on a
    // grid whose disc centre falls on a cell corner (40², 0.84 cells of hole), the four cells round it were the hole
    // and the clamp held none: the middle was free, its lowest tones 8 to 14 semitones under the 88² grid's
    mask: 'let r = rho(x, y); return r < 1.0;',
    edge: 'free',   // both rims swing free (each is held only at its centre)
    fields: {
      // (0 on the rim's ring outside the outline: the free edge, src/engine/grid.js)
      dk: 'let r = rho(x, y); var v = 1.0; if (r >= 0.3) { v = 0.42 - (0.15*(r - 0.3))/0.7; } if (r >= 1.0) { v = 0.0; } var s = 1.25; if (x < 0.0) { s = 1.0; } return v*s;',
      top: 'var v = 0.0; if (x < 0.0) { v = 1.0; } return v;',
      clamp: 'var v = 0.0; if (rho(x, y) < 0.17) { v = 1.0; } return v;',
      felt: 'var v = 0.0; if (rho(x, y) < 0.32) { v = 1.0; } return v;',   // the felt washers around the clamp
      // the cymbals bow towards each other: a few mm apart near the edge, ~15 mm further in; the bottom one is
      // tilted, so its edge meets the top first on the side away from the player (x > 0 locally)
      // (cells more than 2 mm apart at rest never meet, even pressed, and the air between them barely matters: no pair, nothing to exchange)
      gap: `let r = rho(x, y); let g = max(0.0, 14.0*pow(max(0.0, 1.0 - r), 1.5) + 0.8*(1.0 - xl(x, y)) + wavy(x, y)*pow(r, 4.0)); var v = 1e9; if (x < 0.0 && r >= 0.17 && g < 2.0) { v = ${lit(MM)}*g; } return v;`,
    },
  },
  hit: { width: [0.018, 0.036], seconds: [0.00006, 0.0009], amp: 0.5 },   // width (radii) and duration (s): a + b (1 - hard)
  finger: { damp: 0.012 },

  /** The pedal: rod position (displacement units) for pedal 0 (up, open) ... 1 (down, pressed). */
  OPEN: 9 * MM, PRESS: 2 * MM,   // (pressed less, a stiff hat keeps its lowest tone, ~350 Hz, for over a second)
  rodTarget(pedal) { return this.OPEN * (1 - pedal) * (1 - pedal) - pedal * this.PRESS; },   // half-open (they sizzle) about 0.6; closed from 0.75

  // the controls as physics, in the instrument language (src/lang/control.js): both runtimes run it
  control: {
    inputs: { tension: null, damp: null, wash: null },
    // tn: this grid's factor on the stiffness, so its lowest tones are the 88² grid's (src/instruments/tune.js)
    steps: `${TUNE} return max(2.0, ceil((((0.5 + 0.45 * tension) * ${lit(STIFF)} * pow(R / ${lit(R_TUNED)}, 2.0) * tn * 48000.0) / fs) / 0.2375 - 1e-9));`,
    params: `
      ${TUNE}
      let r = (K * fs) / 48000.0;
      let mu = ((0.5 + 0.45 * tension) * ${lit(STIFF)} * pow(R / ${lit(R_TUNED)}, 2.0) * tn) / r;
      let T60 = 0.4 + 20.0 * pow(1.0 - damp, 2.5);
      $mu2 = mu * mu; $s0 = 6.9 / (T60 * fs * K); $s1 = (((15e-6 + 75e-6 * damp) * 4.0) / r) * pow(R / ${lit(R_TUNED)}, 2.0); $vk = ((3800.0 * wash) / (r * r)) * pow(R / ${lit(R_TUNED)}, 4.0);
      // contact: stiffness per step^2 (stiff: the overlap stays a few micrometres), damping per (overlap growth
      // per step), viscosity, rub (a fraction per 48 kHz sample, per step), the felt
      $ck = 400.0 / (r * r); $cl = 0.0 * r; $cv = 0.05 / r; $cf = 1.0 - pow(1.0 - 0.003, 1.0 / r); $sf = 0.0003 / r;
      // squeeze film: relative damping rate ~320/s at a 0.5 mm gap over a ~4 cm band (12 mu L^2 / h^3 / (rho H)), per step;
      // no narrower than 0.8 mm: the rims aren't true, so the air always has a way out (any less and a closed hat's highs are gone in 0.1 s; real ones ring 0.3)
      // (a third of that: with the full film a half-open hat's touching rims stopped every tone but a few, where real
      // ones sizzle on for 1.3-2.8 s; the rub is 0.3% for the same reason)
      $sq = (0.3 * 320.0 * pow(0.5 * ${lit(MM)}, 3.0)) / (fs * K); $sm = 0.8 * ${lit(MM)}; $cx = 1.0;
      // the cymbals shut: the air trapped between them leaks out at the rim and the clutch's felts squash, which
      // stops the whole face, its low tones too: 60 dB in 0.7 s. With what the contact takes, the octaves ring for
      // about 0.4 s, as real closed hats' do (0.3-0.45 s, one kit's 0.6-0.8)
      $sc = 6.9 / (0.7 * fs * K);
      // the felts' spring, per step^2 on each held cell: a cell alone on it would ring at FELT Hz
      $rk = pow((6.2831853 * ${lit(FELT)}) / (fs * K), 2.0);`,
  },
  steps(ui, fs, R) { return controlOf(this).steps(ui, fs, R); },
  setParams(ui, fs, K, R) { return controlOf(this).setParams(ui, fs, K, R); },
  /**
   * GPU work to skip for the next batch (the page calls this; the CPU engine always does everything):
   *   cx 0  no edge exchange: the cymbals can't come within ~1 mm of each other during the batch (the air
   *         between them is negligible there too): the rod isn't moving, and the gap at its narrowest stays
   *         wider than both edges' motion plus what a recent hit could add.
   *   vk 0  no crash: the vibration's stretching is under 0.3% of the bending stiffness everywhere and no hit is
   *         starting (the vibration: the state minus a running average, so a closed hat's static bend doesn't count).
   * v: the latest state read back (a few batches old: without hits or the rod, motion only decays).
   * mem: the caller's object for this run (the pairs, the running average, whether the crash is off), {} to start.
   */
  schedule(P, grid, ex, v, fs, mem) {
    if (!v) return {};
    if (mem.grid !== grid) Object.assign(mem, { grid, ...pairsOf(grid), mean: null, vis: null, crashOff: false });
    const c = mem;
    const since = (ex.samp - (ex.lastHit ?? -1e9)) / fs;   // addHit keeps lastHit
    const hitBound = since < 0.3 ? 0.6 : 0;
    const a = ex.act, moving = Math.abs(a.v) > 0.05 || Math.abs(a.T - a.z) > 0.01;
    let At = 0, Ab = 0;
    for (const k of c.pairs) { At = Math.max(At, Math.abs(v.u[k])); Ab = Math.max(Ab, Math.abs(v.u[k + c.off])); }
    const open = !moving && c.gapMin + Math.min(a.z, a.T) - (At + Ab + hitBound) > 1 * MM;
    // the crash is only dropped while the cymbals are apart and quiet; once dropped it stays off until the next hit
    // or until they come together (pressed cymbals hold a static bend that the stretching stiffens)
    if (!open || since < 0.05) c.crashOff = false;
    let crash = !open || since < 0.05;
    // the running average follows every state read back, not only those the test below sees: started from the state
    // it was tested against and moved only there, the vibration read nothing at the first test
    const u = v.u;
    if (!c.mean) c.mean = Float32Array.from(u);
    if (c.vis !== v) { c.vis = v; for (const k of grid.ix) c.mean[k] = 0.8 * c.mean[k] + 0.2 * u[k]; }
    if (!crash && !c.crashOff && P.vk > 0) {
      // under 0.1% of the bending stiffness (at 3% the crash is dropped while it still spreads the lowest tone's
      // energy upwards: that tone came out 25 dB too loud on the GPU, 2 dB at 0.3%. Stiffened and free, at 0.3% the
      // 48² GPU hat rang as bare tones from 0.3 s, its noise a ninth of the CPU's: at 0.1% as noisy as the CPU's)
      // (slopes per cell: a coarser grid's are larger for the same motion, by its cells' size against the tuned grid's;
      // R_TUNED, the GPU's default once, now finer than it: runtime/src/gpu_voices.cpp reads it as Spec::tunedR)
      const G = grid.G, lim = ((0.001 * P.mu2) / P.vk) * (R_TUNED / grid.R) ** 2;
      const d = (k) => u[k] - c.mean[k];
      for (const k of grid.ix) {
        const gx = 0.5 * (d(k + 1) - d(k - 1)), gy = 0.5 * (d(k + G) - d(k - G));
        if (0.5 * (gx * gx + gy * gy) > lim) { crash = true; break; }
      }
      if (!crash) c.crashOff = true;
    }
    return { cx: open ? 0 : 1, ...(crash ? {} : { vk: 0 }) };
  },

  pitch: () => null,
  noPitch: ['No pitch', 'two cymbals clashing · pedal to open and close'],

  update: `
    let c = U(0,0); let l = U(-1,0); let r = U(1,0); let d = U(0,-1); let t = U(0,1);
    let L2 = U(-2,0); let R2 = U(2,0); let D2 = U(0,-2); let T2 = U(0,2);
    let LU = U(-1,1); let LD = U(-1,-1); let RU = U(1,1); let RD = U(1,-1);
    let lap = l + r + d + t - 4.0*c;
    let bi = F_dk(-1,0)*(L2 + c + LU + LD - 4.0*l) + F_dk(1,0)*(R2 + c + RU + RD - 4.0*r)
           + F_dk(0,-1)*(D2 + c + LD + RD - 4.0*d) + F_dk(0,1)*(T2 + c + LU + RU - 4.0*t)
           - 4.0*F_dk(0,0)*lap;
    // and the plate's twisting stiffness, (1 - nu) of it (brass, nu 0.3): the Laplacian of dk times the Laplacian
    // alone is a plate with nu = 1, where any shape whose Laplacian is 0 bends for nothing. A pinned rim rules those
    // shapes out; a free one would flap in them. dxx(dk dyy u) + dyy(dk dxx u) - 2 dxy(dk dxy u), the last at cell
    // corners (dk averaged over the four cells round each): 0 where dk is even, it holds the rim where dk falls to 0.
    let yyL = LU + LD - 2.0*l; let yyR = RU + RD - 2.0*r; let yyC = t + d - 2.0*c;
    let xxD = RD + LD - 2.0*d; let xxT = RU + LU - 2.0*t; let xxC = l + r - 2.0*c;
    let q11 = 0.25*(F_dk(0,0) + F_dk(1,0) + F_dk(0,1) + F_dk(1,1))*(RU - r - t + c);
    let q01 = 0.25*(F_dk(0,0) + F_dk(-1,0) + F_dk(0,1) + F_dk(-1,1))*(t - LU - c + l);
    let q10 = 0.25*(F_dk(0,0) + F_dk(1,0) + F_dk(0,-1) + F_dk(1,-1))*(r - c - RD + d);
    let q00 = 0.25*(F_dk(0,0) + F_dk(-1,0) + F_dk(0,-1) + F_dk(-1,-1))*(c - l - d + LD);
    let gauss = F_dk(-1,0)*yyL + F_dk(1,0)*yyR - 2.0*F_dk(0,0)*yyC + F_dk(0,-1)*xxD + F_dk(0,1)*xxT - 2.0*F_dk(0,0)*xxC
              - 2.0*(q11 - q01 - q10 + q00);
    let bt = bi - ${lit(1 - NU)}*gauss;
    // shut: 0 until the rod is down to where the edges touch, 1 from half a millimetre below it (from a millimetre,
    // a stiff hat just closed kept its lowest tone, ~350 Hz, for over a second)
    let shut = min(1.0, max(0.0, -actZ / ${lit(0.5 * MM)}));
    let sd = $s0 + fingerDamp + $sf*F_felt(0,0) + $sc*shut;
    let inv = 1.0 / (1.0 + sd);
    ud = inv;
    // the top cymbal rides on the rod: in the rod's frame it feels the rod's acceleration
    // the top cymbal sits on the clutch's felts: they hold its middle to the rod with a spring (rk), so a stroke
    // rocks and bounces it as a whole as well as bending it; the bottom one is held fast by the stand's cup
    let held = F_clamp(0,0)*F_top(0,0);
    // (none of the stiffness's own loss on the rim's ring: its Laplacian reaches outside the plate)
    var s1 = $s1; if (F_dk(0,0) <= 0.0) { s1 = 0.0; }
    un = (2.0*c - (1.0 - sd)*PREV - $mu2*bt + s1*(lap - C_lp) - $rk*held*c) * inv - hitF - fingerForce - actA*F_top(0,0);
    if (F_clamp(0,0) > 0.5 && F_top(0,0) < 0.5) { un = 0.0; ud = 0.0; }
    C_lp = lap;
  `,
};
