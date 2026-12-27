import { lit } from '../lang/geometry.js';
import { controlOf } from '../lang/control.js';
import { physicsOf } from '../lang/own.js';
import { DAMPING, MALLET, choice, slider, about } from './controls.js';
import { tuneSource } from './tune.js';
import { THICK } from './hammered.js';
import { STICK } from '../engine/stick.js';

/**
 * Cymbal: a dished, hammered bronze plate (a thin-plate bending operator), its middle resting on felts and its rim
 * free. Its crash is the metal stretching as it bends: that throws energy from low tones to high (the "wash":
 * src/engine/coupling.js, energy-stable by construction). A dished plate also resists bending as a shell does
 * (src/engine/shell.js), more the higher its cap. The
 * crash and the ride are two such plates, each fitted to recorded strokes: SHAPES holds the physical values the fits
 * found. A wooden stick strikes it and a microphone in the air hears it (src/engine/stick.js). Several steps per audio
 * sample.
 */
export const SHAPES = {   // (what each value is: METAL, below)
  crash: { stiff: 1.571, stretch: 156.9, bell: 0.2227, shoulder: 0.2153, rim: 0.2407, uneven: 0.1405, spot: 0.1394,
    ring: 46.8, metal: 1.625e-06, air: 0.000123, felt: 0.0006671, lift: 0.01668, seat: 92.24, heat: 2.615, heatHz: 2439, speed: 16.0, touch: 0.4436, high: 2.763, strike: 0.97 },
  ride: { stiff: 1.264, stretch: 1640.0, bell: 0.1774, shoulder: 0.225, rim: 0.7183, uneven: 0.2793, spot: 0.1509,
    ring: 31.91, metal: 2.815e-06, air: 8.123e-05, felt: 0.0007547, lift: 0.01125, seat: 23.52, heat: 12.89, heatHz: 2439, speed: 11.12, touch: 0.1499, high: 6.866, strike: 0.4807 },
};
/** What each is, and what the engine takes; the hi-hat's cymbals have most of them too (src/instruments/hihat.js). */
export const METAL = [
  ['stiff', '', 0.2, 6, 'how stiff it is, over a plain plate of its thickness'],
  ['stretch', '', 0, 2e4, 'how much its metal stretches as it bends, which spreads the energy up into the wash'],
  ['bell', 'radii', 0.02, 0.6, 'the radius of the bell'],
  ['shoulder', 'share', 0.02, 1, 'how stiff it is just outside the bell, of the stiffness there'],
  ['rim', 'share', 0.02, 1, 'how stiff it is at the rim, the same'],
  ['uneven', '', 0, 0.6, 'how much the hammering varies its thickness'],
  ['spot', 'radii', 0.03, 0.5, 'how wide the hammered spots are'],
  ['ring', 's', 0.05, 200, 'how long its lowest tones ring, 60 dB down'],
  ['metal', '', 0, 0.01, 'the losses that grow with the pitch'],
  ['air', '', 0, 0.01, 'the losses that grow as the pitch squared'],
  ['lift', 'radii', 0, 0.2, 'how high it is dished'],
  ['seat', 'Hz', 0, 5000, 'its middle on its felts: how fast a piece of it alone would swing there'],
  ['heat', 'dB/s', 0, 200, 'what the bronze loses as heat flows between its two faces'],
  ['heatHz', 'Hz', 50, 2e4, 'where that levels off'],
  ['speed', 'm/s', 0.1, 60, 'the tip of the stick in a full stroke (velocity 1)'],
  ['touch', 'ms', 0.02, 10, 'how long a wood tip stays on the metal'],
  ['high', 'radii', 0.3, 30, 'how high over the plate the microphone is'],
  ['strike', 'radii', 0, 1.2, 'how far out the stick is as the microphone hears it (a gesture says where its stroke lands)'],
];
const OWN = [...METAL, ['felt', '', 0, 0.1, 'what the felts of the stand take where they rub']];
// the plate's radius in cells over the grid's, and on the grid it was fitted on (64²). Every grid plays that plate: a
// coarser one has bigger cells, so its stiffness per step goes as (R / R_TUNED)^2 and it keeps the plate's tones,
// losing only those above its finest wave
const RATIO = 27.5 / 64;
export const R_TUNED = 27.5;
const R_UNIT = 37.1;         // the grid radius the fitted values are per cell of
const GRAMS = 62.53;         // the stick
const ROCK = 3;             // Hz: how fast it bobs and rocks on its stand (a loose one slower; neither is heard)
const UNITS = 140;           // displacement units per metre
const BRONZE = 3600;         // m/s: how fast sound runs in it
const TUNE = tuneSource('cymbal', RATIO);
// the thickness in mm is 0.5 * 4^tension; tones go as thickness / diameter^2
const MU = `(2.0 * pow(14.0 / size, 2.0) * 0.5 * pow(4.0, tension) * own_stiff * pow(R / ${lit(R_UNIT)}, 2.0) * tn)`;
const DISC = 'return hypot(x, y) < 1.0;';
const DK = `let r = hypot(x, y); var v = 1.0; if (r >= own_bell) { v = own_shoulder + ((own_rim - own_shoulder)*(r - own_bell))/(1.0 - own_bell); }
  v = min(1.0, v*exp((3.0*own_uneven)*max(-2.0, min(2.0, thick(x, y, own_spot))))); if (r >= 1.0) { v = 0.0; } return v;`;

export const cymbal = {
  id: 'cymbal',
  name: 'Cymbal',
  controls: [
    choice('shape', 'Kind', [['crash', 'Crash'], ['ride', 'Ride']], 'crash', { on: 'rebuild',
      about: 'Which cymbal it is made as: a crash, evenly made, that swells, or a ride, more unevenly hammered, that pings.' }),
    slider('size', 'Size', ['14″', '22″'], 18, { min: 14, max: 22, step: 1, about: 'The diameter in inches: bigger is lower, and its tones spread further down. The kit\'s crash is 17″, its ride 21″.' }),
    slider('tension', 'Thickness', ['thin, dark', 'thick, bright'], 0.4, { about: 'From 0.5 mm to 2 mm of bronze: thicker is higher and brighter. The kit\'s crash is 0.7 mm, its ride 1.6 mm.' }),
    slider('wash', 'Wash', ['clean ping', 'crashy shimmer'], 0.5, { about: 'How much the metal stretches as it bends, which spreads a hit\'s energy into a shimmer that builds after the stroke. 0.5 is as the recorded cymbals do, 0 rings clean, 1 is four times as much.' }),
    { ...about(DAMPING, 'A hand on the metal: at 0 nothing touches it and its lowest tones ring (60 dB down) for 20 to 40 s; about 0.5 s at 1.'), def: 0 },
    { ...about(MALLET, 'What strikes it: a felt tip touches it for several milliseconds, a soft swell; a wood stick for about half of one, a bright ping.'), def: 1, on: 'params' }],
  physics: physicsOf(OWN, SHAPES.crash, SHAPES.ride),   // (src/lang/own.js: in the order of the shapes' options)
  look: 1,
  prefer: 'gpu', cpuCost: 0.35,   // where Auto runs it: a big grid for the plate
  stick: true,
  shell: 'sh',
  output: { pickup: 'velocity', gain: 88000 },   // the kernel's microphone gives a speed; the air's pressure goes as its change
  // (min: on fewer cells the ring round the free rim would not fit on the grid, and the rim would be held where it is cut)
  // Live, the GPU plays it on 48² (the whole kit in 7.2 ms for 10.7 ms of sound on an RTX 5070 Ti; 9.7 on 56², 13.8 on
  // 64²); offline renders take the 64² it was tuned on (fine)
  grid: { gpu: { G: 48, R: 48 * RATIO }, cpu: { G: 36, R: 36 * RATIO }, min: 36, fine: 64, tuned: 64 },
  stepsPerSample: { gpu: 6, cpu: 6 },   // the tests' fixed step count (48 kHz, stiffest setting); the page uses steps()
  params: ['mu2', 's0', 's1', 's2', 'vk', 'sf', 'rk', 'hd', 'hr', 'stm', 'stk', 'stv', 'eh', 'er', 'es', 'sh', 'kr'],
  ramps: ['mu2'],                   // glides through a batch when the control moves (engine/params.js)
  fields: ['dk', 'clamp', 'felt'],
  // the last step's Laplacian and bending; the part of the bending whose heat has flowed; the smooth part of the
  // displacement, and what it grows by each step (src/engine/shell.js)
  carries: ['lp', 'bp', 'hb', 'wh', 'dw'],
  helpers: [],
  coupling: { kind: 'stretch', strength: 'vk', metal: 'dk' },
  geometry: {   // in the instrument language (src/lang/geometry.js)
    helpers: [THICK],
    mask: { crash: DISC, ride: DISC },
    edge: 'free',
    fields: {
      dk: DK,   // bending stiffness over the bell's (0 on the rim's ring outside the outline)
      clamp: 'var v = 0.0; if (hypot(x, y) < 0.0863) { v = 1.0; } return v;',   // held by the stand's felts
      felt: 'var v = 0.0; if (hypot(x, y) < 0.1863) { v = 1.0; } return v;',    // rubbed by them
    },
  },
  hit: { width: [0.0206, 0.03], seconds: [0.25, 0], amp: 1 },   // the tip's width (radii): a + b (1 - hard); how long the stick rings on (s); its speed
  // push: of the engine's press and rub, which on this plate's cells would be some 1700 N (the ride): a fingertip's 3 N
  finger: { damp: 0.012, push: 0.0018 },

  // the controls as physics, in the instrument language (src/lang/control.js): both runtimes run it
  control: {
    inputs: { size: null, tension: null, wash: null, damp: null, hard: null },
    // fewest steps per sample that keep the explicit scheme stable: mu per step no more than 0.2375 (mu^2 times the
    // plate operator's largest eigenvalue, 64, stays under 4). tn: this grid's factor on the stiffness, so its lowest
    // tones are the fitted grid's (src/instruments/tune.js)
    steps: `${TUNE} return max(2.0, ceil(((${MU} * 48000.0) / fs) / 0.2375 - 1e-9));`,
    params: `
      ${TUNE}
      let r = (K * fs) / 48000.0;                       // steps per 48 kHz sample: keeps tones and decay rate-independent
      let h2 = pow(R / ${lit(R_UNIT)}, 2.0);            // per cell: a slope's square, a Laplacian
      let mu = ${MU} / r;
      let T60 = own_ring * pow(1.0 - damp, 4.5) + 0.5 * damp;
      let heat = 6.28318530717959 * own_heatHz;
      $mu2 = mu * mu; $s0 = 6.9 / (T60 * fs * K);
      $s1 = (((own_metal + 2e-5 * damp) * 4.0) / r) * h2; $s2 = ((own_air * 4.0) / r) * h2 * h2;
      $vk = ((own_stretch * pow(2.0 * wash, 2.0)) / (r * r)) * h2 * h2;
      $sf = own_felt / r; $rk = pow((6.28318530717959 * own_seat) / (fs * K), 2.0);
      $hd = ((2.0 * own_heat / 8.686) / heat) * mu * mu; $hr = 1.0 - exp(-heat / (fs * K));
      // the stick: the tip's share of its weight over a cell of the plate's, its speed per step, and the spring between
      // them that lets a full stroke's tip go after 'touch' ms (felt: twelve times that)
      let radius = size * 0.0127; let dt = 1.0 / (fs * K);
      let stm = (${lit(GRAMS / STICK.rigid)} * pow(R + 1.09, 2.0)) / (8500.0 * 0.5 * pow(4.0, tension) * radius * radius);
      let stv = own_speed * ${lit(UNITS)} * dt;
      let w = (3141.59265358979 * dt) / (own_touch * pow(12.0, 1.0 - hard));
      $stm = stm; $stv = stv; $stk = (stm * w * w) / pow(stv / w, 0.5);
      $eh = own_high; $er = (radius / 343.0) * fs; $es = own_strike;
      // the curve's spring: sound in bronze times the curvature of a cap this high, 2 height / radius^2
      let sh = pow((${lit(2 * BRONZE)} * own_lift * dt) / radius, 2.0);
      // the felts and the wing nut hold it from bobbing and rocking: ${ROCK} Hz
      $kr = min(1.0, pow(${lit(2 * Math.PI * ROCK)} * dt, 2.0) / sh); $sh = sh;`,
  },
  steps(ui, fs, R) { return controlOf(this).steps(ui, fs, R); },
  setParams(ui, fs, K, R) { return controlOf(this).setParams(ui, fs, K, R); },
  pitch: () => null,
  noPitch: ['No pitch', 'hundreds of crowded partials · try the bell'],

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
    let bt = bi - 0.7*gauss;
    let sd = $s0 + fingerDamp + $sf*F_felt(0,0);
    let inv = 1.0 / (1.0 + sd);
    ud = inv;
    // (no frequency-dependent loss on the rim's ring: its Laplacian reaches outside the plate)
    var s1 = $s1; var s2 = $s2; if (F_dk(0,0) <= 0.0) { s1 = 0.0; s2 = 0.0; }
    // hb follows the bending as fast as heat crosses the plate: what it lags by is lost
    // (from c, by how far it moved: 2 c - PREV over 1 + sd rounds so that a plate free to tilt can slowly tip over)
    un = c + ((1.0 - sd)*(c - PREV) - $mu2*bt - $hd*(bt - C_hb) + s1*(lap - C_lp) - s2*(bt - C_bp) - $rk*F_clamp(0,0)*c - $sh*(c - C_wh)) * inv - hitF - fingerForce;
    C_wh = C_wh + C_dw;
    C_hb = C_hb + $hr*(bt - C_hb);
    C_lp = lap;
    C_bp = bt;
  `,
};
