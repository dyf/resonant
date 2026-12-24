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
// the shell's echo's level (runtime/src/instruments.cpp KICK_ECHO_GAIN): from 5 to 30 ms the click's 2-8 kHz octaves lie
// among real kicks' heard from inside (at 64 they were 8 to 18 dB over them: the click rang on where real ones collapse)
const ECHO_GAIN = 14;
const PORTS = { 0: 0, 4: 0.0508, 6: 0.0762 };          // hole in the resonant head: diameter in inches -> radius in m

export const kick = {
  id: 'kick',
  name: 'Kick',
  controls: [
    slider('tension', 'Batter tuning', ['slack, low', 'tight, high'], 0.45,
      { about: 'The struck head\'s tension: the drum\'s note from 37 to 72 Hz (50 Hz by default).' }),
    slider('reso', 'Front head', ['lower than the batter', 'higher'], 0.2,
      { min: -1, about: 'The front head\'s tuning against the batter, up to half an octave lower (-1) or higher (1). The two heads and the air between them make the note.' }),
    choice('port', 'Port in the front head', [[0, 'None'], [4, '4″'], [6, '6″']], 0,
      { about: 'A hole in the front head, its diameter in inches: it lets the air inside out, for less boom and a shorter, punchier note.' }),
    choice('kmic', 'Microphone', [['inside', 'Inside'], ['front', '1 m in front']], 'inside',
      { on: 'setKickMic', about: 'Where it is heard from: inside, 3 cm off the batter, for the click and punch; 1 m in front, rounder and darker.' }),
    slider('damp', 'Muffling', ['ringing', 'muffled'], 0.45,
      { about: 'A pillow inside: the note dies away (60 dB) in 2.5 s at 0, 0.13 s at 1. It muffles the air inside and the click\'s ring too.' }),
    slider('hard', 'Beater', ['felt', 'plastic'], 0.7, { about: 'The beater\'s face: felt is soft, with less click; plastic is hard, with a sharp click at 4-8 kHz.' }),
  ],
  kind: 'kick',
  prefer: 'cpu', cpuCost: 0.3,   // where Auto runs it: its modes run at ~4× real time on a CPU thread, 1.5× on the GPU
  look: 0,
  grid: { gpu: { G: 64, R: 28 }, cpu: { G: 64, R: 28 } },   // drawing only
  fields: [], carries: [], params: [],
  geometry: { mask: SHAPES.round, fields: {} },
  steps: () => 1,
  noPitch: ['', ''],
  outGain: { inside: 1 / 700, front: 1 / 24 },          // Pa -> output units, about the drum's level for a full stroke

  /** Physical parameters from the page's controls. */
  modelParams(ui) {
    const fB = 46 * pow(2, ui.tension);                 // batter in vacuo 46–92 Hz: 37–72 Hz on the drum
    return {
      fB, fR: fB * pow(2, 0.5 * (ui.reso ?? 0.2)),       // resonant head up to half an octave either way
      t60: 2.5 * pow(0.05, ui.damp),                     // ringing 2.5 s ... muffled 0.13 s
      hfDb: 40 * pow(10, ui.damp),                     // the click rings on in the head, ~0.2 s, not just the blow
      cavQ: 1000 * pow(0.01, ui.damp),                   // the pillow muffles the air too
      mic: [0.05, 0, 0.03], topMic: [0.18, 0.03, 0],           // the inside mic, 3 cm off the batter: the air's modes, and the head itself (the click)
      beatRad: 0.02,                                    // the face that touches, 4 cm across: its size, as much as its stiffness, makes the click
      fmaxB: 8000,
      portR: PORTS[ui.port ?? 0] ?? 0,
      strikeAt: [0.05, 0.35, 0.65],                     // the beater may be set anywhere from the centre out
      // the shell's echo above 1.2 kHz (src/kick/model.js echoBank), which the inside mic hears: the click ringing on in
      // the shell. Its walls absorb a little, the pillow more; its level is set so the click's ring matches real kicks
      echoN: 384, echoAlpha: 0.05 + 0.16 * ui.damp, echoGain: ECHO_GAIN,
    };
  },
  /** Beater contact law: felt (soft, gradual) to plastic (stiff). */
  beater(hard) {
    return { K: exp((1 - hard) * log(3e8) + hard * log(1e9)), p: 2.3 - 0.8 * hard, lam: 0.3 - 0.2 * hard };
  },
  /** Beater speed (m/s) for a click (vel 1) or a roll stroke. */
  speed: (vel) => 3.5 * vel,
  hold: 40,                                              // foot pushing a buried stroke into the head, N

  build(ui, fs) { return kickModel(this.modelParams(ui), fs); },
  display: (model, grid) => kickDisplay(model, grid),

  /**
   * Boom and punch: the lowest coupled mode in which the heads move together
   * (little air compressed) and the strongest compressing one, from the m = 0
   * modes below 400 Hz and the axisymmetric air modes (with uneven lugs, whose shapes mix: from every mode).
   */
  tones(model) {
    const { kept, W, CW, rowPtr, col, val, cav, lugs } = model;
    const sel = []; kept.forEach((md, i) => { if ((lugs || md.m === 0) && W[i] < 2 * Math.PI * 400) sel.push(i); });
    const ks = []; cav.forEach((c, k) => { if (lugs || c.m === 0) ks.push(k); });
    const n = sel.length + ks.length, A = new Float64Array(n * n), pos = new Map(sel.map((i, r) => [i, r]));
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
    const { values, vectors } = eigh(A, n);
    // volume change of each coupled mode (batter in + resonant head in): compressing modes have a large one
    const vol = sel.map((i) => (kept[i].head === 0 ? 1 : 1) * model.VOL[i]);
    let boom = null, punch = null, best = 0;
    for (let e = 0; e < n; e++) {
      const f = Math.sqrt(Math.max(values[e], 0)) / (2 * Math.PI);
      if (f < 15) continue;
      let dv = 0, mot = 0;
      sel.forEach((i, r) => { const x = vectors[e * n + r]; dv += vol[r] * x; mot += x * x; });
      if (mot < 0.2) continue;                                  // mostly air
      const comp = Math.abs(dv) / Math.sqrt(mot);
      if (boom === null) boom = f;
      if (comp > best && f < 300) { best = comp; punch = f; }
    }
    return { boom, punch, sound: C_AIR };
  },
};
