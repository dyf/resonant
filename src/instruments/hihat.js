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
// a hat is thick for its size: stiffer than the cymbal's plate by this, its lowest tones sit at 390-420 Hz as real
// ones do (at 1, an octave lower: as a stroke's stretching let go they glided down into 250 Hz, a hum that grew)
const STIFF = 1.7;
// the grid R the hat was tuned on (the offline renders' 88): every grid plays that pair of plates, its stiffness per
// step going as (R / R_TUNED)^2 (as the cymbal's: src/instruments/cymbal.js)
const R_TUNED = 42.625;
const TUNE = tuneSource('hihat', R_TUNED / 88);
export const MM = 0.14;                       // displacement units per millimetre: a full stick hit moves the edge ~1.5 mm (0.21 units)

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
  // where Auto runs it: a big grid for the plates, and stiff (7 steps a sample on the 88² grid, 2-3 on the CPU's):
  // a CPU thread spends ~0.3 of itself on 40×40, ~0.55 on 56×56
  prefer: 'gpu', cpuCost: 0.35,
  gestures: [...DRUM_GESTURES, ...PEDAL_GESTURES],
  // a mic a few cm off hears the long waves more (dsp.c); the gain puts the hat about 5 dB under the kick
  output: { pickup: 'acceleration', gain: 11.3, near: 1800 },
  // the GPU runs each cymbal in its own workgroup (engine/wgsl-split.js), so it can afford the crash cymbal's resolution
  grid: { gpu: { G: 88, R: 42.625 }, cpu: { G: 40, R: 19.375 } },
  draw: { xc: XC, rd: RD },
  stepsPerSample: { gpu: 7, cpu: 7 },   // the tests' fixed step count (48 kHz, stiffest setting); the page uses steps()
  params: ['mu2', 's0', 's1', 'vk', 'ck', 'cl', 'cv', 'cf', 'sf', 'sq', 'sm', 'cx', 'sc'],
  ramps: ['mu2'],                   // glides through a batch when the control moves (engine/params.js)
  fields: ['dk', 'top', 'clamp', 'gap', 'felt'],
  carries: ['lp'],
  helpers: [],
  coupling: { kind: 'stretch', strength: 'vk' },
  // the cells facing each other G/2 apart; gap: rest separation of the top cell from the one it faces (huge: never meet)
  contact: { field: 'gap', offset: (grid) => grid.G / 2, K: 'ck', lam: 'cl', visc: 'cv', friction: 'cf', squeeze: 'sq', squeezeMin: 'sm' },
  geometry: {   // in the instrument language (src/lang/geometry.js)
    helpers: DISC,
    // no hole for the rod: the clamp holds the middle (rho < 0.17) whatever it is. With the hole (r > 0.1) outside, on a
    // grid whose disc centre falls on a cell corner (40², 0.84 cells of hole), the four cells round it were the hole
    // and the clamp held none: the middle was free, its lowest tones 8 to 14 semitones under the 88² grid's
    mask: 'let r = rho(x, y); return r < 1.0;',
    fields: {
      dk: 'let r = rho(x, y); var v = 1.0; if (r >= 0.3) { v = 0.42 - (0.15*(r - 0.3))/0.7; } var s = 1.25; if (x < 0.0) { s = 1.0; } return v*s;',
      top: 'var v = 0.0; if (x < 0.0) { v = 1.0; } return v;',
      clamp: 'var v = 0.0; if (rho(x, y) < 0.17) { v = 1.0; } return v;',
      felt: 'var v = 0.0; if (rho(x, y) < 0.32) { v = 1.0; } return v;',   // the felt washers around the clamp
      // the cymbals bow towards each other: a few mm apart near the edge, ~15 mm further in; the bottom one is
      // tilted, so its edge meets the top first on the side away from the player (x > 0 locally)
      // (cells more than 2 mm apart at rest never meet, even pressed, and the air between them barely matters: no pair, nothing to exchange)
      gap: `let r = rho(x, y); let g = 14.0*pow(1.0 - r, 1.5) + 0.8*(1.0 - xl(x, y)); var v = 1e9; if (x < 0.0 && r >= 0.17 && g < 2.0) { v = ${lit(MM)}*g; } return v;`,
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
      $mu2 = mu * mu; $s0 = 6.9 / (T60 * fs * K); $s1 = (((1e-6 + 5e-6 * damp) * 4.0) / r) * pow(R / ${lit(R_TUNED)}, 2.0); $vk = ((300.0 * wash) / (r * r)) * pow(R / ${lit(R_TUNED)}, 4.0);
      // contact: stiffness per step^2 (stiff: the overlap stays a few micrometres), damping per (overlap growth
      // per step), viscosity, rub (a fraction per 48 kHz sample, per step), the felt
      $ck = 400.0 / (r * r); $cl = 0.0 * r; $cv = 0.05 / r; $cf = 1.0 - pow(1.0 - 0.01, 1.0 / r); $sf = 0.0003 / r;
      // squeeze film: relative damping rate ~320/s at a 0.5 mm gap over a ~4 cm band (12 mu L^2 / h^3 / (rho H)), per step;
      // no narrower than 0.8 mm: the rims aren't true, so the air always has a way out (any less and a closed hat's highs are gone in 0.1 s; real ones ring 0.3)
      $sq = (1.0 * 320.0 * pow(0.5 * ${lit(MM)}, 3.0)) / (fs * K); $sm = 0.8 * ${lit(MM)}; $cx = 1.0;
      // the cymbals shut: the air trapped between them leaks out at the rim and the clutch's felts squash, which
      // stops the whole face, its low tones too: 60 dB in 0.35 s
      $sc = 6.9 / (0.35 * fs * K);`,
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
      // under 0.3% of the bending stiffness (at 3% the crash is dropped while it still spreads the
      // lowest tone's energy upwards: that tone comes out 25 dB too loud on the GPU, 2 dB at 0.3%)
      // (slopes per cell: a coarser grid's are larger for the same motion, by its cells' size against the tuned grid's)
      const G = grid.G, lim = ((0.003 * P.mu2) / P.vk) * (R_TUNED / grid.R) ** 2;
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
    // shut: 0 until the rod is down to where the edges touch, 1 from half a millimetre below it (from a millimetre,
    // a stiff hat just closed kept its lowest tone, ~350 Hz, for over a second)
    let shut = min(1.0, max(0.0, -actZ / ${lit(0.5 * MM)}));
    let sd = $s0 + fingerDamp + $sf*F_felt(0,0) + $sc*shut;
    let inv = 1.0 / (1.0 + sd);
    ud = inv;
    // the top cymbal rides on the rod: in the rod's frame it feels the rod's acceleration
    un = (2.0*c - (1.0 - sd)*PREV - $mu2*bi + $s1*(lap - C_lp)) * inv - hitF - fingerForce - actA*F_top(0,0);
    // both cymbals are held at the centre (the top by the clutch, the bottom by the stand's cup)
    if (F_clamp(0,0) > 0.5) { un = 0.0; ud = 0.0; }
    C_lp = lap;
  `,
};
