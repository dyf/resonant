import { lit } from '../lang/geometry.js';
import { controlOf } from '../lang/control.js';
import { DAMPING, MALLET, slider, hold, about } from './controls.js';
import { DRUM_GESTURES, PEDAL_GESTURES } from './gestures.js';
import { tuneSource } from './tune.js';
import { thickOf, SPOTS } from './hammered.js';
import { STICK } from '../engine/stick.js';
/**
 * Hi-hat: two 14" cymbals facing each other, laid out side by side on the grid (top cymbal left, bottom right). Each is
 * the cymbal's plate (src/instruments/cymbal.js): dished, hammered bronze, its rim free, its crash the metal stretching as
 * it bends. What is the hat's own:
 *
 * - The cymbals meet (spec.contact, src/engine/contact.js): the top one's cell at (i, j) faces the bottom one's at
 *   (i + G/2, j), and wherever they touch they press each other apart and rub.
 * - The air between them (spec.air, src/engine/air.js) is squeezed as they close and leaves at the rim.
 * - The microphone hears the two together (spec.plate, src/engine/stick.js).
 *
 * The top cymbal sits on the clutch's felts, a stiff spring that gives a little late (it takes up the stroke's bounce), and
 * the clutch on the rod, which the pedal moves (the engine's actuator, ex.act). It is simulated in the rod's frame: its
 * displacement is relative to the rod, it feels the rod's acceleration as a body force (actA), and the gap to the bottom
 * cymbal is the separation at rest (field gap, 0 where they first meet) plus the rod's position (actZ). The bottom cymbal's
 * middle is held fast by the stand's cup, tilted so that shutting it does not trap the air.
 *
 * SHAPE holds what the fit to recorded strokes found, one hat for open, half-open, closed and the foot.
 */
export const SHAPE = {
  // as the cymbals' (src/instruments/cymbal.js SHAPES): stiff at a thickness of 1.07 mm, 900 g a cymbal
  stiff: 1.856, bell: 0.4469, shoulder: 0.6468, rim: 0.147, uneven: 0.3, spot: 0.147, stretch: 479.4, lift: 0.05442,
  ring: 33.66, metal: 1.857e-8, air: 1.345e-5, heat: 17.73, heatHz: 2439,
  bottom: 0.873,                       // the bottom cymbal's stiffness over the top's
  clamp: 0.1116, seat: 2391, late: 0.1404,   // the clutch's felts: their radius (of the cymbal's), the tone a cell alone on them would have (Hz), their loss factor
  hard: 270.3, sticky: 0.03511, rub: 0.000626,   // where they touch: stiffness, viscosity, and what rubbing takes of the motion, a 48 kHz sample
  shut: 1.462,                         // s: pressed together, the pair stops this fast (60 dB)
  tilt: 4.51,                          // mm: how much further apart the bottom one's tilt puts the near rims than the far, each radius
  slit: 0.003535,                      // m: the way out for the air at the rim
  grams: 52, speed: 14.07, touch: 0.188, high: 3.859, strike: 0.78,   // the stick, its tip in a full stroke (m/s, ms), the microphone's height and where the stick was (radii)
};
const RADIUS = 14 * 0.0127;             // m
const XC = 16 / 31, RD = 13.75 / 31;    // disc centre offset and radius in units of the grid's R (31/64 of its side): each cymbal on half the grid's width as the cymbal's plate on its grid (27.5 of 64 cells), some empty cells between them, so the plate stencils never reach across
const R_UNIT = 37.1;                    // the plate radius the fitted values are per cell of (src/instruments/cymbal.js)
const BRONZE = 3600;                    // m/s: how fast sound runs in it
const TUNE = tuneSource('hihat', 31 / 64);
export const MM = 0.14;                 // displacement units per millimetre
const GRAMS = 900, AREA = Math.PI * RADIUS ** 2;
// how far the rims stray from true (mm, the waves' scale: about 0.3 mm rms, 1 mm at most), so a closing pair meets at
// scattered places round the rim instead of all along one side
const RIM_WAVE = 0.5;
/** How much thicker than the fitted hat's (1 at tension 0.4): 0.75 to 1.8 mm, 630 to 1530 g a cymbal. */
const THICKER = 'pow(2.43, tension - 0.4)';
const MU = `(${lit(SHAPE.stiff)} * ${THICKER} * pow(R / ${lit(R_UNIT / RD)}, 2.0) * tn)`;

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
    let cm${n} = cn*c - sn*s; let sm${n} = sn*c + cn*s; cn = cm${n}; sn = sm${n};${a ? ` w = w + ${lit(a)}*(cn*${lit(Math.cos(ph))} + sn*${lit(-Math.sin(ph))});` : ''}`).join('')}
    return w*${lit(RIM_WAVE)};` },
  thickOf('thickTop', SPOTS.map((s) => s[2])),
  thickOf('thickLow', SPOTS.map((s) => s[2]).reverse()),   // another cymbal of the same make: its thick places elsewhere
];

export const hihat = {
  id: 'hihat',
  name: 'Hi-hat',
  controls: [
    slider('tension', 'Thickness', ['thin, dark', 'thick, bright'], 0.4, { about: 'From 0.75 mm to 1.8 mm of bronze, 630 to 1530 g for each 14″ cymbal: thicker is higher and brighter. By default 1.07 mm, 900 g.' }),
    slider('wash', 'Wash', ['clean', 'crashy shimmer'], 0.5, { about: 'How much the metal stretches as it bends, which spreads a hit\'s energy into a shimmer. 0.5 is what bronze does, 0 rings clean, 1 is four times as much.' }),
    slider('pedal', 'Pedal', ['open', 'closed, pressed'], 0.58, { on: 'rod',
      about: 'Where the foot holds the pedal: 0 the foot up, the cymbals 6 mm clear of each other; 0.58 open as it is mostly played, a fifth of a millimetre apart; 0.61 half open, sizzling as they touch; closed from about 0.7; 1 pressed 1.5 mm together. A score moves it with the pedal gesture.' }),
    hold('foot', 'Foot (or hold F)', 'Chick: hold to close', 'foot',
      { about: 'The foot coming down while held, the cymbals clapping shut (the "chick"), and back up when let go.' }),
    { ...about(DAMPING, 'A hand on the metal: at 0 nothing touches it, and open its lowest tones ring (60 dB down) for about 30 s; 0.4 s at 1.'), def: 0 },
    { ...about(MALLET, 'What strikes it: a wood stick touches it for a fifth of a millisecond, a bright tick; a felt tip for twelve times as long.'), def: 1, on: 'params' }],
  look: 2,
  prefer: 'gpu', cpuCost: 1.8,   // where Auto runs it: on the page a CPU thread plays it at half real time, threads together or the GPU in time
  gestures: [...DRUM_GESTURES, ...PEDAL_GESTURES],
  stick: { hand: 0.04 },          // struck by a stick (its own ring stopped within 40 ms: held firmly) and heard by a microphone in the air
  shell: 'sh',
  plate: RD,                      // two plates, each of this radius
  // the kernel's microphone gives a speed; the air's pressure goes as its change. The gain sets the closed hat about level
  // with the ride (test/native/test_real.py, test_balance): a quarter of the cymbals', whose microphones are further off
  output: { pickup: 'velocity', gain: 22000 },
  // half the grid's side holds one cymbal: 128 is the 64 cells it was fitted on (and what offline renders take)
  grid: { gpu: { G: 72, R: 34.875 }, cpu: { G: 72, R: 34.875 }, min: 72, fine: 128, tuned: 128 },
  draw: { xc: XC, rd: RD },
  stepsPerSample: { gpu: 6, cpu: 6 },   // the tests' fixed step count (48 kHz, stiffest setting); the page uses steps()
  params: ['mu2', 's0', 's1', 's2', 'vk', 'rk', 'fk', 'fr', 'hd', 'hr', 'sc', 'ck', 'cv', 'cf', 'stm', 'stk', 'stv', 'eh', 'er', 'es', 'sh', 'ax', 'al', 'af', 'ab'],
  ramps: ['mu2'],                   // glides through a batch when the control moves (engine/params.js)
  fields: ['dk', 'top', 'clamp', 'gap'],
  // the cymbal's (its last Laplacian and bending, the bending whose heat has flowed, the smooth part and its growth), and what the felts still push back with
  carries: ['lp', 'bp', 'hb', 'wh', 'dw', 'fe'],
  helpers: [],
  coupling: { kind: 'stretch', strength: 'vk', metal: 'dk' },
  // the cells facing each other G/2 apart; gap: rest separation of the top cell from the one it faces. (more than 6 mm apart at rest, inside the bow, they never meet)
  contact: { field: 'gap', offset: (grid) => grid.G / 2, K: 'ck', visc: 'cv', friction: 'cf', within: 6 * MM },
  air: { gap: 'gap', unit: MM, cell: 'ax', slit: 'al', force: 'af', blow: 'ab' },
  geometry: {   // in the instrument language (src/lang/geometry.js)
    helpers: DISC,
    mask: 'let r = rho(x, y); return r < 1.0;',
    edge: 'free',   // both rims swing free (each is held only at its centre)
    least: 'gap',
    fields: {
      // bending stiffness over the top bell's (0 on the rim's ring outside the outline: the free edge, src/engine/grid.js)
      dk: `let r = rho(x, y); var v = 1.0; if (r >= ${lit(SHAPE.bell)}) { v = ${lit(SHAPE.shoulder)} + (${lit(SHAPE.rim - SHAPE.shoulder)}*(r - ${lit(SHAPE.bell)}))/${lit(1 - SHAPE.bell)}; }
        var t = 0.0; if (x < 0.0) { t = thickTop(xl(x, y), y/${lit(RD)}, ${lit(SHAPE.spot)}); } else { t = thickLow(xl(x, y), y/${lit(RD)}, ${lit(SHAPE.spot)}); }
        v = min(1.0, v*exp(${lit(3 * SHAPE.uneven)}*max(-2.0, min(2.0, t)))); if (r >= 1.0) { v = 0.0; } if (x > 0.0) { v = v*${lit(SHAPE.bottom)}; } return v;`,
      top: 'var v = 0.0; if (x < 0.0) { v = 1.0; } return v;',
      clamp: `var v = 0.0; if (rho(x, y) < ${lit(SHAPE.clamp)}) { v = 1.0; } return v;`,
      // the cymbals bow towards each other: 14 mm apart at the middle more than at the rim; the bottom one is
      // tilted, so its edge meets the top first on the side away from the player (x > 0 locally)
      gap: `let r = rho(x, y); var v = 1e9; if (x < 0.0) { v = ${lit(MM)}*max(0.0, 14.0*pow(max(0.0, 1.0 - r), 1.5) + ${lit(SHAPE.tilt)}*(1.0 - xl(x, y)) + wavy(x, y)*pow(min(r, 1.0), 4.0)); } return v;`,
    },
  },
  hit: { width: [0.0163 * RD, 0.024 * RD], seconds: [0.25, 0], amp: 1 },   // the tip's width (radii): a + b (1 - hard); how long the stick rings on (s); its speed
  finger: { damp: 0.012, push: 0.0018 },   // (push: a fingertip's 3 N, as on the cymbal)

  /** The pedal: rod position (displacement units) for pedal 0 (up, open) ... 1 (down, pressed). */
  OPEN: 6 * MM, PRESS: 1.51 * MM,
  rodTarget(pedal) { return this.OPEN * (1 - pedal) * (1 - pedal) - pedal * this.PRESS; },

  // the controls as physics, in the instrument language (src/lang/control.js): both runtimes run it
  control: {
    inputs: { tension: null, damp: null, wash: null, hard: null },
    // tn: this grid's factor on the stiffness, so its lowest tones are the fitted grid's (src/instruments/tune.js)
    steps: `${TUNE} return max(2.0, ceil(((${MU} * 48000.0) / fs) / 0.2375 - 1e-9));`,
    params: `
      ${TUNE}
      let r = (K * fs) / 48000.0; let dt = 1.0 / (fs * K);   // steps per 48 kHz sample; a step (s)
      let cells = R * ${lit(RD)}; let h2 = pow(cells / ${lit(R_UNIT)}, 2.0);   // a cymbal's radius in cells; per cell: a slope's square, a Laplacian
      let mu = ${MU} / r; let th = ${THICKER};
      let T60 = ${lit(SHAPE.ring)} * pow(1.0 - damp, 4.5) + 0.4 * damp;
      let heat = ${lit(2 * Math.PI * SHAPE.heatHz)};
      $mu2 = mu * mu; $s0 = (6.9 * dt) / T60;
      $s1 = (((${lit(SHAPE.metal)} + 2e-5 * damp) * 4.0) / r) * h2; $s2 = ((${lit(SHAPE.air)} * 4.0) / r) * h2 * h2;
      $vk = ((${lit(SHAPE.stretch)} * pow(2.0 * wash, 2.0)) / (r * r)) * h2 * h2;
      $hd = (${lit((2 * SHAPE.heat) / 8.686)} / heat) * mu * mu; $hr = 1.0 - exp(-heat * dt);
      // the clutch's felts: a spring, and beside it one that lets go within the time sound takes to cross them, for their loss factor
      let rk = pow(${lit(2 * Math.PI * SHAPE.seat)} * dt, 2.0) / th;
      $rk = rk; $fk = rk * ${lit(2 * SHAPE.late * (SHAPE.late + Math.sqrt(1 + SHAPE.late ** 2)))}; $fr = exp(${lit(-2 * Math.PI * SHAPE.seat * SHAPE.clamp)} * dt);
      $sc = (6.9 * dt) / ${lit(SHAPE.shut)};
      $ck = ${lit(SHAPE.hard)} / (r * r * th); $cv = ${lit(SHAPE.sticky)} / (r * th); $cf = 1.0 - pow(${lit(1 - SHAPE.rub)}, 1.0 / r);
      // the stick, as the cymbal's
      let stm = (${lit((SHAPE.grams / STICK.rigid) * (Math.PI / GRAMS))} * pow(cells + 1.09, 2.0)) / th;
      let stv = ${lit(SHAPE.speed * 1000 * MM)} * dt;
      let w = (3141.59265358979 * dt) / (${lit(SHAPE.touch)} * pow(12.0, 1.0 - hard));
      $stm = stm; $stv = stv; $stk = (stm * w * w) / pow(stv / w, 0.5);
      $eh = ${lit(SHAPE.high)}; $er = ${lit(RADIUS / 343)} * fs; $es = ${lit(SHAPE.strike)};
      $sh = pow(${lit((2 * BRONZE * SHAPE.lift) / RADIUS)} * dt, 2.0);
      // the air: a cell's side and the rim's slit (m), a pascal's push, and what leaves at the rim as the cymbal's motion
      let cell = ${lit(RADIUS)} / cells;
      $ax = cell; $al = ${lit(SHAPE.slit)}; $af = (dt * dt * ${lit((1000 * MM * AREA) / (GRAMS / 1000))}) / th; $ab = cell * dt * ${lit((1000 * MM) / AREA)};`,
  },
  steps(ui, fs, R) { return controlOf(this).steps(ui, fs, R); },
  setParams(ui, fs, K, R) { return controlOf(this).setParams(ui, fs, K, R); },
  pitch: () => null,
  noPitch: ['No pitch', 'two cymbals clashing · pedal to open and close'],

  // the cymbal's (src/instruments/cymbal.js: the reasons there), for both, and what holds each
  update: `
    let c = U(0,0); let l = U(-1,0); let r = U(1,0); let d = U(0,-1); let t = U(0,1);
    let L2 = U(-2,0); let R2 = U(2,0); let D2 = U(0,-2); let T2 = U(0,2);
    let LU = U(-1,1); let LD = U(-1,-1); let RU = U(1,1); let RD = U(1,-1);
    let lap = l + r + d + t - 4.0*c;
    let bi = F_dk(-1,0)*(L2 + c + LU + LD - 4.0*l) + F_dk(1,0)*(R2 + c + RU + RD - 4.0*r)
           + F_dk(0,-1)*(D2 + c + LD + RD - 4.0*d) + F_dk(0,1)*(T2 + c + LU + RU - 4.0*t)
           - 4.0*F_dk(0,0)*lap;
    let yyL = LU + LD - 2.0*l; let yyR = RU + RD - 2.0*r; let yyC = t + d - 2.0*c;
    let xxD = RD + LD - 2.0*d; let xxT = RU + LU - 2.0*t; let xxC = l + r - 2.0*c;
    let q11 = 0.25*(F_dk(0,0) + F_dk(1,0) + F_dk(0,1) + F_dk(1,1))*(RU - r - t + c);
    let q01 = 0.25*(F_dk(0,0) + F_dk(-1,0) + F_dk(0,1) + F_dk(-1,1))*(t - LU - c + l);
    let q10 = 0.25*(F_dk(0,0) + F_dk(1,0) + F_dk(0,-1) + F_dk(1,-1))*(r - c - RD + d);
    let q00 = 0.25*(F_dk(0,0) + F_dk(-1,0) + F_dk(0,-1) + F_dk(-1,-1))*(c - l - d + LD);
    let gauss = F_dk(-1,0)*yyL + F_dk(1,0)*yyR - 2.0*F_dk(0,0)*yyC + F_dk(0,-1)*xxD + F_dk(0,1)*xxT - 2.0*F_dk(0,0)*xxC
              - 2.0*(q11 - q01 - q10 + q00);
    let bt = bi - 0.7*gauss;
    // pressed together, the pair stops sooner: 0 until the rod is down to where the edges touch, 1 from half a millimetre below it
    let shut = min(1.0, max(0.0, -actZ / ${lit(0.5 * MM)}));
    let sd = $s0 + fingerDamp + $sc*shut;
    let inv = 1.0 / (1.0 + sd);
    ud = inv;
    var s1 = $s1; var s2 = $s2; if (F_dk(0,0) <= 0.0) { s1 = 0.0; s2 = 0.0; }
    // the top cymbal rides on the rod, on its felts: rk springs back at once, fe a little late
    let held = F_clamp(0,0)*F_top(0,0);
    C_fe = $fr*(C_fe + $fk*held*(c - PREV));
    un = c + ((1.0 - sd)*(c - PREV) - $mu2*bt - $hd*(bt - C_hb) + s1*(lap - C_lp) - s2*(bt - C_bp) - $rk*held*c - C_fe - $sh*(c - C_wh)) * inv
       - hitF - fingerForce - actA*F_top(0,0) + airP;
    // the bottom one's middle is held fast by the stand's cup
    if (F_clamp(0,0) > 0.5 && F_top(0,0) < 0.5) { un = 0.0; ud = 0.0; }
    C_wh = C_wh + C_dw;
    C_hb = C_hb + $hr*(bt - C_hb);
    C_lp = lap;
    C_bp = bt;
  `,
};
