/**
 * Reference renders (docs/native.md, step 0): what the engine sounded like, kept as 24-bit WAVs in
 * test/reference/renders, so that a rebuilt engine (a native build, a port of the runtime) can be checked against it.
 *
 *   <piece>.wav   each piece of the kit alone (its stem: before its level and pan), played once at 50 ms, 1 s long
 *   groove.wav    examples/groove.json, the whole mix
 *
 * A stem can peak above 1 (before its level): each file is written scaled down by a power of two where it would
 * clip, the factors kept in scales.json.
 *
 * Builds and runs need no float-exact match: a different compiler or vector width rounds differently. errorDb
 * says how far apart two renders are: the error's RMS over the reference's, in dB.
 *
 *   node test/reference/renders.js [name ...]   rewrite the references (all, or these) from the current build (the engine's
 *                                               test build, npm run runtime)
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isMainThread } from 'node:worker_threads';
import { wavBytes, readWav } from '../../src/core/wav.js';
import { render as renderOn } from '../engine.js';
import { PIECES } from '../../src/core/kit.js';
import { elsewhere } from '../runtime/elsewhere.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const DIR = join(ROOT, 'test', 'reference', 'renders');
const RATE = 48000;

/** What each kind of piece plays: a stroke, a note, a chord. */
export const playOf = (piece, t) => piece === 'bass' || piece === 'piano' ? [{ t, piece, gesture: 'note', on: true, pitch: 40, vel: 0.9 }]
  : piece === 'guitar' ? [{ t, piece, gesture: 'chord', on: true, frets: [0, 2, 2, 1, 0, 0], vel: 0.9 }]
  : [{ t, piece, gesture: 'strike', vel: 1 }];

const render = async (score, { stems = false } = {}) => renderOn(score, { rate: RATE, stems });

export function renderKit() {
  const pieces = Object.keys(PIECES);
  return render({ seconds: 1, kit: Object.fromEntries(pieces.map((p) => [p, {}])), events: pieces.flatMap((p) => playOf(p, 0.05)) }, { stems: true });
}
export const renderGroove = () => render(JSON.parse(readFileSync(join(ROOT, 'examples', 'groove.json'), 'utf8')));
/** Every reference rendered now: { name: [channels] }. */
export async function renderAll() {
  const [kit, groove] = await Promise.all(['renderKit', 'renderGroove'].map((f) => elsewhere(import.meta.url, f)));
  const out = Object.fromEntries(Object.keys(PIECES).map((p) => [p, [kit.stems[p]]]));
  out.groove = [groove.left, groove.right];
  return out;
}

export const names = () => [...Object.keys(PIECES), 'groove'];
const scales = () => JSON.parse(readFileSync(join(DIR, 'scales.json'), 'utf8'));
export function load(name) {
  const g = scales()[name] ?? 1, ch = readWav(readFileSync(join(DIR, `${name}.wav`))).channels;
  for (const c of ch) for (let i = 0; i < c.length; i++) c[i] *= g;
  return ch;
}

/** The error of x against the reference ref (lists of channels), in dB below the reference's RMS. */
export function errorDb(ref, x) {
  let e = 0, r = 0;
  for (let c = 0; c < ref.length; c++) for (let i = 0; i < ref[c].length; i++) { const d = x[c][i] - ref[c][i]; e += d * d; r += ref[c][i] ** 2; }
  return e === 0 ? -Infinity : 10 * Math.log10(e / r);
}

/**
 * Some pieces are chaotic: the cymbals' stretching and the snare's wires make a difference of one part in 10^7
 * (rounding: a sum vectorised another way) grow ~1.5 dB per millisecond, until after ~100 ms two renders share no
 * waveform. The groove has them too. What they keep is their sound: the energy in each band, frame by frame.
 * bandsDb gives it, in dB: 24 bands spaced evenly in log frequency from 40 Hz to 16 kHz, in 100 ms frames (long
 * enough to average the chaos out).
 *
 * What is compared (bandError): the spectrum over the whole render (each band's energy, summed over the frames) and
 * the envelope (each frame's energy, over all bands), as mean |difference| in dB over what is within 50 dB of the
 * reference's loudest. Calibrated on the engine itself (a crash, a ride, a snare): strokes nudged by 10^-7 to 10^-5
 * moved them by at most 1.05 dB (spectrum) and 0.36 dB (envelope); a stroke 10% or 20% softer, the damping up from
 * 0.3 to 0.4, or the tension down to 0.45 moved at least one of them beyond 1.3 dB or 0.65 dB. BAND_LIMIT sits
 * between. Frame by frame, the bands do not tell chaos from change. It is a coarse check: the exact ones are the
 * other pieces' waveforms and the NumPy goldens (test/golden).
 */
export const CHAOTIC = ['snare', 'hihat', 'crash', 'ride', 'groove'];
export const BAND_LIMIT = { spectrum: 1.2, envelope: 0.6 };
export const BANDS = { FRAME: 8192, HOP: 4800 };
const NB = 24;
function fft(re, im) {   // in place, radix 2
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) for (let k = 0, cr = 1, ci = 0; k < len / 2; k++) {
      const p = i + k, q = p + len / 2, tr = re[q] * cr - im[q] * ci, ti = re[q] * ci + im[q] * cr;
      re[q] = re[p] - tr; im[q] = im[p] - ti; re[p] += tr; im[p] += ti;
      const c = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = c;
    }
  }
}
export function bandsDb(channels, rate = RATE) {
  const { FRAME, HOP } = BANDS;
  const n = channels[0].length, edges = Array.from({ length: NB + 1 }, (_, b) => Math.round((40 * 400 ** (b / NB) * FRAME) / rate));
  const win = Float64Array.from({ length: FRAME }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FRAME)), out = [];
  for (let s = 0; s + FRAME <= n; s += HOP) {
    const e = new Float64Array(NB);
    for (const c of channels) {
      const re = Float64Array.from({ length: FRAME }, (_, i) => c[s + i] * win[i]), im = new Float64Array(FRAME);
      fft(re, im);
      for (let b = 0; b < NB; b++) for (let k = edges[b]; k < Math.max(edges[b + 1], edges[b] + 1); k++) e[b] += re[k] ** 2 + im[k] ** 2;
    }
    out.push(Array.from(e, (v) => 10 * Math.log10(v + 1e-30)));
  }
  return out;
}
/** How far x's sound is from ref's: { spectrum, envelope } in dB (see above). */
export function bandError(ref, x) {
  const A = bandsDb(ref), B = bandsDb(x);
  const power = (v) => 10 ** (v / 10), db = (v) => 10 * Math.log10(v + 1e-30);
  const spec = (X) => X[0].map((_, b) => db(X.reduce((s, f) => s + power(f[b]), 0)));
  const env = (X) => X.map((f) => db(f.reduce((s, v) => s + power(v), 0)));
  const mean = (a, b) => { const top = Math.max(...a); let n = 0, d = 0; a.forEach((v, i) => { if (v > top - 50) { n++; d += Math.abs(b[i] - v); } }); return d / n; };
  return { spectrum: mean(spec(A), spec(B)), envelope: mean(env(A), env(B)) };
}

if (isMainThread && process.argv[1] === fileURLToPath(import.meta.url)) {
  mkdirSync(DIR, { recursive: true });
  const some = process.argv.slice(2), sc = some.length ? scales() : {};
  for (const [name, ch] of Object.entries(await renderAll())) {
    if (some.length && !some.includes(name)) continue;
    let peak = 0;
    for (const c of ch) for (const v of c) peak = Math.max(peak, Math.abs(v));
    const g = peak < 1 ? 1 : 2 ** Math.ceil(Math.log2(peak * 1.01));
    if (g !== 1) sc[name] = g; else delete sc[name];
    writeFileSync(join(DIR, `${name}.wav`), wavBytes(ch.map((c) => c.map((v) => v / g)), RATE, { bits: 24 }));
    console.log(`${name}.wav  peak ${peak.toFixed(3)}${g !== 1 ? `, stored at 1/${g}` : ''}`);
  }
  writeFileSync(join(DIR, 'scales.json'), JSON.stringify(sc) + '\n');
}
