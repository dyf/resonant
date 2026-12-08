/**
 * Golden spectra: fixed scenes for each modal instrument (the two-head drums, the strings, through their amps),
 * rendered on the CPU engine, reduced to a fingerprint that a refactor must not move: third-octave band levels in
 * six frames (how the sound's colour evolves) and the strongest spectral peaks (its pitches).
 *
 *   node test/spectra/make.js     write test/spectra/golden.json (after a change meant to alter the sound)
 *   test/unit/spectra.test.js     compare
 */
import { KickEngine } from '../../src/kick/engine.js';
import { kick } from '../../src/instruments/kick.js';
import { tom } from '../../src/instruments/tom.js';
import { bass, guitar, CHORDS } from '../../src/instruments/strings.js';
import { StringEngine } from '../../src/strings/engine.js';
import { stringModel } from '../../src/strings/model.js';
import { StringAmp } from '../../src/dsp/dsp.js';

export const FS = 48000, FRAME = 8192, FRAMES = 6;
const KICK_UI = { tension: 0.4, damp: 0.3, hard: 0.55, reso: 0.2, port: 0 };
const TOM_UI = { size: 12, tension: 0.45, damp: 0.25, hard: 0.8, reso: 0.1 };

function drum(spec, ui, inst) {
  const e = new KickEngine(inst);
  e.setModel(spec.build(ui, FS)); e.setBeater(spec.beater(ui.hard)); e.stroke(spec.speed(1), 0);
  return Float32Array.from(e.run(FRAME * FRAMES).inside);
}
/** A string instrument: play(engine, spec) sets up the scene; then the amp, as the voices hear it. */
function strings(spec, ui, inst, play) {
  const e = new StringEngine(inst);
  e.setModel(stringModel(spec.def, FS, undefined, spec.tables(ui)));
  play(e, spec, ui);
  const x = Float32Array.from(e.run(FRAME * FRAMES).pickup);
  const amp = new StringAmp(inst, FS, spec.ampKind); amp.set(spec.amp(ui), spec.outGain);
  return amp.run(x);
}
const pluck = (e, spec, ui, s, fret, vel = 0.8, at = 0) => { if (fret) e.fret(s, fret, at); e.pluck(s, spec.pluckHow(ui, s, fret, vel), at); };

export const SCENES = {
  'kick': (inst) => drum(kick, KICK_UI, inst),
  'tom 12': (inst) => drum(tom, TOM_UI, inst),
  'bass open E, finger': (inst) => strings(bass, {}, inst, (e, s, ui) => pluck(e, s, ui, 0, 0)),
  'bass A string 5th fret, pick': (inst) => strings(bass, { hand: 'pick' }, inst, (e, s, ui) => pluck(e, s, ui, 1, 5)),
  'bass slap (rattles on the frets)': (inst) => strings(bass, { hand: 'slap' }, inst, (e, s, ui) => pluck(e, s, ui, 0, 3, 1)),
  'guitar Em chord, strummed': (inst) => strings(guitar, {}, inst, (e, s, ui) => {
    CHORDS.Em.forEach((f, k) => { if (f != null) pluck(e, s, ui, k, f, 0.85, k * 300); });
  }),
  'guitar bend and vibrato': (inst) => strings(guitar, { drive: 0.3 }, inst, (e, s, ui) => {
    pluck(e, s, ui, 3, 7); e.bend(3, 2, 0, 4000); e.bend(3, 2, 0.4, 20000);
  }),
};

// ---- the fingerprint
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const p = i + k, q = p + len / 2, tr = re[q] * cr - im[q] * ci, ti = re[q] * ci + im[q] * cr;
        re[q] = re[p] - tr; im[q] = im[p] - ti; re[p] += tr; im[p] += ti;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}
export function power(x, i0, n) {
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let i = 0; i < n; i++) re[i] = (x[i0 + i] ?? 0) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n));
  fft(re, im);
  const p = new Float64Array(n / 2);
  for (let k = 0; k < n / 2; k++) p[k] = re[k] * re[k] + im[k] * im[k];
  return p;
}
export const PEAK_N = 32768;
export const BANDS = Array.from({ length: 27 }, (_, i) => 31.5 * 2 ** (i / 3));   // third octaves, 31.5 Hz .. 12.7 kHz
const db = (p) => 10 * Math.log10(p + 1e-30);

/** The strongest level (dB) in a power spectrum p (PEAK_N long) within `cents` of hz. */
export function levelNear(p, hz, cents = 5) {
  const lo = Math.floor((hz * 2 ** (-cents / 1200) * PEAK_N) / FS), hi = Math.ceil((hz * 2 ** (cents / 1200) * PEAK_N) / FS);
  let m = 0; for (let k = Math.max(1, lo); k <= hi; k++) m = Math.max(m, p[k]);
  return db(m);
}

export function fingerprint(x) {
  const bands = [];
  for (let f = 0; f < FRAMES; f++) {
    const p = power(x, f * FRAME, FRAME), row = [];
    for (const c of BANDS) {
      const lo = Math.floor((c * 2 ** (-1 / 6) * FRAME) / FS), hi = Math.max(lo + 1, Math.floor((c * 2 ** (1 / 6) * FRAME) / FS));
      let s = 0; for (let k = lo; k < hi; k++) s += p[k];
      row.push(+db(s).toFixed(2));
    }
    bands.push(row);
  }
  // the strongest peaks over the first 32768 samples (parabolic interpolation in dB), at least a semitone apart
  const p = power(x, 0, PEAK_N), N = PEAK_N, cand = [];
  for (let k = 2; k < N / 2 - 1; k++) if (p[k] > p[k - 1] && p[k] >= p[k + 1]) cand.push(k);
  cand.sort((a, b) => p[b] - p[a]);
  const peaks = [];
  for (const k of cand) {
    const a = db(p[k - 1]), b = db(p[k]), c = db(p[k + 1]), d = (0.5 * (a - c)) / (a - 2 * b + c);
    const hz = ((k + d) * FS) / N;
    if (peaks.every((q) => Math.abs(Math.log2(q.hz / hz)) > 1 / 12)) peaks.push({ hz: +hz.toFixed(3), db: +b.toFixed(2) });
    if (peaks.length === 5) break;
  }
  let max = 0; for (const v of x) max = Math.max(max, Math.abs(v));
  return { peak: +max.toPrecision(5), bands, peaks };
}
