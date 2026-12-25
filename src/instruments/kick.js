import { SHAPES } from './shapes.js';
import { kickModel, kickDisplay, C_AIR } from '../kick/model.js';
import { eigh } from '../modal/eigh.js';
import { slider, choice } from './controls.js';
import { exp, log, pow } from '../engine/math.js';   // portable: the C++ runtime computes the same (runtime/src/instruments.cpp)

/**
 * Kick drum: a modal instrument (src/kick), not a grid one, so it is not in
 * INSTRUMENTS (whose members the code generators compile). The page draws the
 * batter head on a display grid from the model's low modes.
 */
const PORTS = { 0: 0, 4: 0.0508, 6.7: 0.085 };        // hole in the front head: diameter in inches -> radius in m
const LEANT = 3e6;                                     // N/m: how stiffly a beater leans on the head under a resting foot
const MUFFLED = 0.45;                                  // the muffling of the kick these values were fitted to

export const kick = {
  id: 'kick',
  name: 'Kick',
  controls: [
    slider('tension', 'Batter tuning', ['slack, low', 'tight, high'], 0.45,
      { about: 'The struck head\'s tension. The foot leaves the beater on the head, as most drummers do, so the beater\'s weight sets the thump as much as the head: it moves only from about 35 to 38 Hz.' }),
    slider('reso', 'Front head', ['lower than the batter', 'higher'], 0.67,
      { min: -1, about: 'The front head\'s tuning against the batter, up to an octave and a half lower (-1) or higher (1). The two heads and the air between them make the note.' }),
    choice('port', 'Port in the front head', [[0, 'None'], [4, '4″'], [6.7, '6.7″']], 6.7,
      { about: 'A hole in the front head, its diameter in inches: it lets the air inside out. On a muffled drum it changes little.' }),
    choice('kmic', 'Microphone', [['inside', 'Inside'], ['front', '1 m in front']], 'inside',
      { on: 'setKickMic', about: 'Where it is heard from: inside, 17 cm off the batter, for the thump and the click; 1 m in front, both heads in the open, with more middle and a softer click.' }),
    slider('damp', 'Muffling', ['ringing', 'muffled'], 0.45,
      { about: 'A pillow inside, against both heads: it stops the air in the shell, and drags on the heads\' slow motion more than on their fast. With none (0) the drum booms on for seconds; at 0.45 it is as muffled as the recorded kick it was fitted to.' }),
    slider('hard', 'Beater', ['felt', 'plastic'], 0.7, { about: 'The beater\'s face: felt is soft, with less click; plastic is hard, with a sharp click at 4-8 kHz.' }),
  ],
  kind: 'kick',
  prefer: 'cpu', cpuCost: 0.3,   // where Auto runs it: its modes run at ~6× real time on a CPU thread
  look: 0,
  grid: { gpu: { G: 64, R: 28 }, cpu: { G: 64, R: 28 } },   // drawing only
  fields: [], carries: [], params: [],
  geometry: { mask: SHAPES.round, fields: {} },
  steps: () => 1,
  noPitch: ['', ''],
  outGain: { inside: 1 / 1000, front: 1 / 30 },          // Pa -> output units, about the drum's level for a full stroke

  /**
   * Physical parameters from the page's controls. The drum, its pillow and its pedal were fitted to a recorded kick heard from
   * inside and out (Naked Drums, Wilkinson Audio, CC-BY 4.0: two hard strokes), one set of values for both strokes and mics.
   */
  modelParams(ui) {
    const fB = 95.166 * pow(2, ui.tension);              // batter in vacuo 95-190 Hz; the air on it lowers it
    const pillow = pow(ui.damp / MUFFLED, 2);           // how much the pillow takes, by the area it covers
    return {
      a: 0.252, L: 0.3389, sigB: 0.3, sigR: 0.2653, HB: 0.0005, HR: 0.0003025,
      whole: 1, lugSpread: 0.25, lugTurn: 1.828, mount: [3.071, 0.3875, 0.08128], airMass: 1,
      fB, fR: fB * pow(2, 1.5 * (ui.reso ?? 0.67)),      // the front head up to an octave and a half either way
      // the pillow: it lies on the heads, so they lose more to it the more of it there is, and it stops the air moving
      t60: 6.9 / (6 + 24.55 * pillow), t60R: 1.883, pillow: [32.52 * pillow, 0.5 * pillow, 80.37],
      airLoss: [10 + 1354 * pillow, 3000 * pillow],
      hfDb: 39.37, hfLevel: 210.5, friction: 0.002347,   // the plastic's own losses
      portR: PORTS[ui.port ?? 6.7] ?? 0, portX: 0.137, portLoss: 7.714,
      beaterMass: 0.3, beatX: 0.00504, beatRad: 0.0204, strikeAt: [0.02, 0.35, 0.65],   // the beater may be set anywhere from the centre out
      foot: 8.729, leg: 0.3, back: 0.00952,               // the foot stays on the pedal: it catches the beater as it comes back, and leans it on the head
      direct: 1, mic: [-0.01506, 0, 0.1691], topMic: [0.05977, 0.1691, Math.PI], micCut: 37.43,   // the mic inside, 17 cm off the batter
      fmaxB: 14000, fmaxR: 2500, fmaxCav: 1500, maxModes: 1200,
    };
  },
  /** Beater contact law: felt (soft, gradual) to plastic (stiff). */
  beater(hard) {
    return { K: exp((1 - hard) * log(1e8) + hard * log(2919000000)), p: 2.3 - 1.1429 * hard, lam: 0.1 - 0.0977 * hard };
  },
  /** Beater speed (m/s) for a click (vel 1) or a roll stroke. */
  speed: (vel) => 9 * vel,
  hold: 40,                                              // foot pushing a buried stroke into the head, N

  build(ui, fs) { return kickModel(this.modelParams(ui), fs); },
  display: (model, grid) => kickDisplay(model, grid),

  /**
   * Boom and punch: the lowest coupled mode in which the heads move together
   * (little air compressed) and the strongest compressing one, from the m = 0
   * modes below 400 Hz and the axisymmetric air modes (with uneven lugs, whose shapes mix: from every mode).
   * A beater the foot leaves on the head rides on it (LEANT: N/m, how stiffly), and its weight lowers them.
   */
  tones(model) {
    const { kept, W, CW, rowPtr, col, val, cav, lugs } = model;
    const sel = []; kept.forEach((md, i) => { if ((lugs || md.m === 0) && W[i] < 2 * Math.PI * 400) sel.push(i); });
    const ks = []; cav.forEach((c, k) => { if (lugs || c.m === 0) ks.push(k); });
    const ns = sel.length, b = ns + ks.length, rests = model.foot > 0, n = b + (rests ? 1 : 0), A = new Float64Array(n * n), pos = new Map(sel.map((i, r) => [i, r]));
    sel.forEach((i, r) => { A[r * n + r] = W[i] * W[i]; });
    ks.forEach((k, kk) => {
      const c = new Float64Array(sel.length);
      for (let o = rowPtr[k]; o < rowPtr[k + 1]; o++) { const r = pos.get(col[o]); if (r !== undefined) c[r] = val[o]; }
      const q = sel.length + kk;
      A[q * n + q] = CW[k] * CW[k];
      for (let r = 0; r < sel.length; r++) {
        A[r * n + q] = A[q * n + r] = CW[k] * c[r];
        for (let s = 0; s < sel.length; s++) A[r * n + s] += c[r] * c[s];
      }
    });
    if (rests) {
      const w = sel.map((i) => model.KIN[i]), m = Math.sqrt(model.beaterMass);
      A[b * n + b] = LEANT / model.beaterMass;
      for (let r = 0; r < ns; r++) { A[r * n + b] = A[b * n + r] = (-LEANT * w[r]) / m; for (let s = 0; s < ns; s++) A[r * n + s] += LEANT * w[r] * w[s]; }
    }
    const { values, vectors } = eigh(A, n);
    // volume change of each coupled mode (batter in + resonant head in): compressing modes have a large one
    const vol = sel.map((i) => (kept[i].head === 0 ? 1 : 1) * model.VOL[i]);
    let boom = null, punch = null, best = 0;
    for (let e = 0; e < n; e++) {
      const f = Math.sqrt(Math.max(values[e], 0)) / (2 * Math.PI);
      if (f < 15) continue;
      let dv = 0, mot = 0;
      sel.forEach((i, r) => { const x = vectors[e * n + r]; dv += vol[r] * x; mot += x * x; });
      if (rests) mot += vectors[e * n + b] ** 2;
      if (mot < 0.2) continue;                                  // mostly air
      const comp = Math.abs(dv) / Math.sqrt(mot);
      if (boom === null) boom = f;
      if (comp > best && f < 300) { best = comp; punch = f; }
    }
    return { boom, punch, sound: C_AIR };
  },
};
