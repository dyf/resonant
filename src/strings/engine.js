/**
 * A string instrument (bass, guitar) on the CPU: its assembly (src/parts/strings.js) in WebAssembly, driven by
 * the hands. Also the host's steps both engines share (stringFret, stringPluck, stringDamp: what an event writes
 * into the next arrays, and the event).
 *   setModel(model)              a stringModel (src/strings/model.js): every string's tables at its fret
 *   fret(s, fret, at)            string s stopped at a fret from sample `at` of the next run (0: open)
 *   pluck(s, how, at)            pluck string s: { x (m from the bridge), width, angle, force (N), time (s) }
 *   damp(s, rate, at)            damping on string s from then on (1/s): 0 free, ~40 a muting hand
 *   bend(s, semis, vib, at)      bend string s up by semitones (gliding there), with vibrato of vib semitones
 *   slide(s, to, dur, at)        slide string s's fretting finger to fret `to`, a fret at a time over dur seconds
 *   run(n)                       -> { pickup } the pickups' signal
 * Changes wait for the run they fall in (at: samples from the next run's start; past its end, a later run's).
 */
import { AssemblyCpu } from '../parts/cpu.js';
import { OUT_MAX, EV_MAX } from '../parts/assembly.js';
import { BASS, GUITAR } from '../parts/strings.js';
import { stringTables, pluckWeights, fretLength } from './model.js';
import { cos, exp, pow2, sin } from '../engine/math.js';

export const TABLES = ['K1', 'K2', 'UD', 'UDH', 'LAM', 'PU', 'BZ1', 'BZ2'];
export const VIBRATO_HZ = 5.5, BEND_MS = 40, FRET_K = 3e6;
/** The assembly for a model's instrument. */
export const assemblyFor = (m) => ({ bass: BASS, guitar: GUITAR })[m.P.name];

/** A stringModel as its assembly's model (the next arrays start as the current ones). */
export function stringAsm(m, touch = 60) {
  const a = assemblyFor(m);
  const arrays = { u: new Float32Array(m.M), up: new Float32Array(m.M), PLK: new Float32Array(m.M), PLKn: new Float32Array(m.M) };
  for (const k of TABLES) { arrays[k] = m[k]; arrays[`${k}n`] = m[k].slice(); }
  const counts = { M: m.M };
  m.Ns.forEach((N, i) => { counts[`e${i}`] = m.starts[i] + 2 * N; });
  const params = { h: m.h, eps: 1e-12, touch, ...bendParams(m.fs), Kf: FRET_K };
  const init = { vc: 1 };
  a.parts.forEach((p, i) => {
    init[`r_${p}`] = Math.sqrt(2e-12);
    params[`beta_${p}`] = m.betas[i];
    const c = fretCompliance(m, i);
    Object.assign(init, { [`g1_${p}`]: m.gaps[i][0], [`g2_${p}`]: m.gaps[i][1], [`c11_${p}`]: c[0], [`c22_${p}`]: c[1], [`c12_${p}`]: c[2], [`b1_${p}`]: c[3], [`b2_${p}`]: c[4] });
  });
  return { counts, arrays, params, init };
}

/** The bends' glide (a sample's share) and the vibrato oscillator's step. */
export const bendParams = (fs) => ({ bendA: 1 - exp(-1000 / (BEND_MS * fs)), vibC: cos((2 * Math.PI * VIBRATO_HZ) / fs), vibS: sin((2 * Math.PI * VIBRATO_HZ) / fs) });
/** How string s gives at its two buzzing frets and between them (sums over its modes, as the kernel's tune event makes them). */
function fretCompliance(m, s) {
  let a = 0, b = 0, c = 0, d = 0, e = 0;
  for (let i = m.starts[s]; i < m.starts[s] + 2 * m.Ns[s]; i++) {
    a += m.BZ1[i] * m.UDH[i] * m.BZ1[i]; b += m.BZ2[i] * m.UDH[i] * m.BZ2[i]; c += m.BZ1[i] * m.UDH[i] * m.BZ2[i];
    if (m.LAM[i] > 0) { d += (m.BZ1[i] * m.BZ1[i]) / m.LAM[i]; e += (m.BZ2[i] * m.BZ2[i]) / m.LAM[i]; }
  }
  return [a, b, c, d, e];
}
/** The extra tension (N) that bends string s up by semitones (its fundamental's w^2 goes as the tension). */
export const bendTension = (m, s, semis) => m.P.strings[s].T * (pow2(semis / 6) - 1);

/**
 * What stopping string s at a fret takes: its next tables (writes into the next arrays, by name, from mode `at`)
 * and the event that switches to them. Updates the model's record of the frets and the string's beta.
 */
export function stringFret(m, s, fret, at = 0) {
  const N = m.Ns[s], o = m.starts[s], t = Object.fromEntries(TABLES.map((k) => [k, new Float32Array(2 * N)]));
  const g = stringTables(m.P, s, N, fret, m.fs, t, 0, m.opts);
  m.betas[s] = g.beta; m.gaps[s] = [g.g1, g.g2];
  m.frets[s] = fret;
  return { writes: TABLES.map((k) => ({ name: `${k}n`, at: o, data: t[k] })), event: { name: 'tune', at, args: { str: s, g1: g.g1, g2: g.g2 } } };
}
/** A pluck of string s: { x (m from the bridge), width (m), angle (from the vertical), force (N), time (s) }. */
export function stringPluck(m, s, { x = 0.12, width = 0.012, angle = 1.2, force = 5, time = 0.012 } = {}, at = 0) {
  const N = m.Ns[s], w = new Float32Array(2 * N);
  pluckWeights(m.P, s, N, fretLength(m.frets[s], m.P.scale), x, width, angle, w, 0);
  return { writes: [{ name: 'PLKn', at: m.starts[s], data: w }], event: { name: 'pluck', at, args: { str: s, pF: force, pT: time } } };
}
export const stringDamp = (s, rate, at = 0) => ({ name: 'damp', at, args: { str: s, dv: rate } });
/** A bend of string s to semis semitones (0: back), with vibrato vib semitones deep. */
export const stringBend = (m, s, semis, vib = 0, at = 0) => ({ name: 'bend', at, args: { str: s, bT: bendTension(m, s, clampBend(semis)), vT: bendTension(m, s, Math.min(1, Math.max(0, vib))) } });
/** Bends stay within 4 semitones either way: the explicit tension term is stable to about 6 (measured), not 12. */
export const MAX_BEND = 4;
const clampBend = (semis) => Math.max(-MAX_BEND, Math.min(MAX_BEND, semis));
/** A slide's steps: the frets it passes, each with its time (s) from its start. */
export function slideSteps(from, to, dur) {
  const n = Math.abs(to - from), dir = Math.sign(to - from);
  return Array.from({ length: n }, (_, k) => ({ fret: from + dir * (k + 1), t: (dur * (k + 1)) / (n + 1) }));
}
// the bass's names for them (older code and tests)
export const bassFret = stringFret, bassPluck = stringPluck, bassDamp = stringDamp, bassAsm = stringAsm;

export class StringEngine {
  constructor(instance) { this.instance = instance; this.model = null; this.events = []; }
  get ready() { return !!this.model; }

  setModel(m) {
    this.model = m; this.a = assemblyFor(m);
    this.c = new AssemblyCpu(this.instance, this.a, this).load(stringAsm(m));
    this.events = [];
  }

  fret(s, fret, at = 0) { this.events.push({ ...stringFret(this.model, s, fret, at), beta: [s, this.model.betas[s]] }); }
  pluck(s, how = {}, at = 0) { this.events.push(stringPluck(this.model, s, how, at)); }
  damp(s, rate, at = 0) { this.events.push({ writes: [], event: stringDamp(s, rate, at) }); }
  bend(s, semis, vib = 0, at = 0) { this.events.push({ writes: [], event: stringBend(this.model, s, semis, vib, at) }); }
  slide(s, to, dur = 0.12, at = 0) {
    for (const st of slideSteps(this.model.frets[s], to, dur)) this.fret(s, st.fret, at + Math.round(st.t * this.model.fs));
  }

  /**
   * n samples, the changes due in them at their samples (those past the end wait for a later run). A batch takes
   * the changes in time order and their next tables; the run is cut before a change to a string's next tables
   * that one in the batch has not taken yet (a hammer-on then a pull-off, a slide's steps), or when the batch's
   * events are full, and the next batch starts there (a sample on at least).
   */
  run(n) {
    if (!this.tape || this.tape.length < n) this.tape = new Float32Array(Math.max(n, 1024));
    const out = this.tape.subarray(0, n), due = this.events.filter((c) => c.event.at < n).sort((x, y) => x.event.at - y.event.at);
    this.events = this.events.filter((c) => c.event.at >= n).map((c) => ({ ...c, event: { ...c.event, at: c.event.at - n } }));
    for (let t = 0, i = 0; t < n;) {
      const batch = [], keys = new Set();
      let end = n;
      for (; i < due.length; i++) {
        const c = due[i], key = c.writes.length ? `${c.event.name} ${c.event.args.str}` : null;
        if (batch.length === EV_MAX || (key && keys.has(key))) { end = Math.max(c.event.at, t + 1); break; }
        if (key) keys.add(key);
        batch.push(c);
      }
      while (batch.length && batch[batch.length - 1].event.at >= end) { batch.pop(); i--; }   // they start the next
      for (const c of batch) {
        for (const w of c.writes) this.c.array(w.name).set(w.data, w.at);
        if (c.beta) this.c.set(`beta_${this.a.parts[c.beta[0]]}`, c.beta[1]);
      }
      this.runRaw(end - t, batch.map((c) => ({ ...c.event, at: Math.max(0, c.event.at - t) })), out.subarray(t, end));
      t = end;
    }
    return { pickup: out };
  }
  /** n samples into out, in batches of at most OUT_MAX. */
  runRaw(n, events, out) {
    for (let t0 = 0; t0 < n; t0 += OUT_MAX) {
      const k = Math.min(OUT_MAX, n - t0), ev = events.filter((e) => e.at >= t0 && e.at < t0 + k).map((e) => ({ ...e, at: e.at - t0 }));
      out.set(this.c.run(k, ev).pickup, t0);
    }
  }

  /** Each string's displacement at points along it (m), from the bridge to its fret. */
  shape(s, points = 64, out = new Float32Array(points)) {
    const m = this.model, N = m.Ns[s], o = m.starts[s], u = this.c.array('u');
    return stringShape(m, s, u.subarray(o, o + 2 * N), N, fretLength(m.frets[s], m.P.scale), points, out);
  }
}
export { StringEngine as BassEngine };

/** A string's vertical displacement at points along it from its modes' amplitudes (a: 2N, vertical first). */
export function stringShape(m, s, a, N, L, points, out) {
  const st = m.P.strings[s], mu = st.T / (2 * m.P.scale * st.f) ** 2, norm = Math.sqrt(2 / (mu * L));
  for (let p = 0; p < points; p++) {
    const x = (L * (p + 0.5)) / points;
    let y = 0;
    for (let n = 1; n <= N; n++) y += a[n - 1] * sin((n * Math.PI * x) / L);
    out[p] = norm * y;
  }
  return out;
}

