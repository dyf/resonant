/**
 * The bass on the CPU: the bass assembly (src/parts/strings.js) in WebAssembly, driven by notes and hands.
 *   setModel(model)              a bassModel (src/bass/model.js): every string's tables at its fret
 *   fret(s, fret, at)            string s stopped at a fret from sample `at` of the next run (0: open)
 *   pluck(s, how, at)            pluck string s: { x (m from the bridge), width, angle, force (N), time (s) }
 *   damp(s, rate, at)            damping on string s from then on (1/s): 0 free, ~40 a muting hand
 *   run(n)                       -> { pickup } the pickups' signal
 * Events are queued until the next run (at most EV_MAX a run).
 */
import { AssemblyCpu } from '../parts/cpu.js';
import { OUT_MAX, EV_MAX } from '../parts/assembly.js';
import { BASS, BASS_PARTS } from '../parts/strings.js';
import { stringTables, pluckWeights, fretLength } from './model.js';

export const TABLES = ['K1', 'K2', 'UD', 'UDH', 'LAM', 'PU'];


/** A bassModel as the assembly's model (the next arrays start as the current ones). */
export function bassAsm(m, touch = 60) {
  const arrays = { u: new Float32Array(m.M), up: new Float32Array(m.M), PLK: new Float32Array(m.M), PLKn: new Float32Array(m.M) };
  for (const k of TABLES) { arrays[k] = m[k]; arrays[`${k}n`] = m[k].slice(); }
  const counts = { M: m.M };
  m.Ns.forEach((N, i) => { counts[`e${i}`] = m.starts[i] + 2 * N; });
  const params = { h: m.h, eps: 1e-12, touch };
  BASS_PARTS.forEach((p, i) => { params[`beta_${p}`] = m.betas[i]; });
  return { counts, arrays, params, init: { r: Math.sqrt(2e-12) } };
}

export class BassEngine {
  constructor(instance) { this.instance = instance; this.model = null; this.events = []; }
  get ready() { return !!this.model; }

  setModel(m) {
    this.model = m;
    this.c = new AssemblyCpu(this.instance, BASS).load(bassAsm(m));
    this.events = [];
  }

  fret(s, fret, at = 0) { this.apply(bassFret(this.model, s, fret, at)); this.c.set(`beta_${BASS_PARTS[s]}`, this.model.betas[s]); }
  pluck(s, how = {}, at = 0) { this.apply(bassPluck(this.model, s, how, at)); }
  damp(s, rate, at = 0) { this.push(bassDamp(s, rate, at)); }
  apply({ writes, event }) { for (const w of writes) this.c.array(w.name).set(w.data, w.at); this.push(event); }

  push(e) {
    if (this.events.length >= EV_MAX) this.flushEvents();
    this.events.push(e);
  }
  /** Too many events for one run: run up to the last one's sample first. */
  flushEvents() { const at = Math.max(...this.events.map((e) => e.at)); this.c.run(at, this.events.filter((e) => e.at < at)); this.events = this.events.filter((e) => e.at >= at).map((e) => ({ ...e, at: 0 })); }

  run(n) {
    if (!this.tape || this.tape.length < n) this.tape = new Float32Array(Math.max(n, 1024));
    const out = this.tape.subarray(0, n);
    for (let t0 = 0; t0 < n; t0 += OUT_MAX) {
      const k = Math.min(OUT_MAX, n - t0), ev = this.events.filter((e) => e.at >= t0 && e.at < t0 + k).map((e) => ({ ...e, at: e.at - t0 }));
      out.set(this.c.run(k, ev).pickup, t0);
    }
    this.events = [];
    return { pickup: out };
  }

  /** Each string's displacement at points along it (m), from the bridge to its fret. */
  shape(s, points = 64, out = new Float32Array(points)) {
    const m = this.model, N = m.Ns[s], o = m.starts[s], L = fretLength(m.frets[s]), u = this.c.array('u');
    return stringShape(m, s, u.subarray(o, o + 2 * N), N, L, points, out);
  }
}

/**
 * What stopping string s at a fret takes: its next tables (writes into the next arrays, by name, from mode `at`)
 * and the event that switches to them. Updates the model's record of the frets and the string's beta.
 */
export function bassFret(m, s, fret, at = 0) {
  const N = m.Ns[s], o = m.starts[s], t = Object.fromEntries(TABLES.map((k) => [k, new Float32Array(2 * N)]));
  m.betas[s] = stringTables(m.P, s, N, fretLength(fret), m.fs, t, 0, m.opts);
  m.frets[s] = fret;
  return { writes: TABLES.map((k) => ({ name: `${k}n`, at: o, data: t[k] })), event: { name: 'tune', at, args: { str: s } } };
}
/** A pluck of string s: { x (m from the bridge), width (m), angle (from the vertical), force (N), time (s) }. */
export function bassPluck(m, s, { x = 0.12, width = 0.012, angle = 1.2, force = 5, time = 0.012 } = {}, at = 0) {
  const N = m.Ns[s], w = new Float32Array(2 * N);
  pluckWeights(m.P, s, N, fretLength(m.frets[s]), x, width, angle, w, 0);
  return { writes: [{ name: 'PLKn', at: m.starts[s], data: w }], event: { name: 'pluck', at, args: { str: s, pF: force, pT: time } } };
}
export const bassDamp = (s, rate, at = 0) => ({ name: 'damp', at, args: { str: s, dv: rate } });

/** A string's vertical displacement at points along it from its modes' amplitudes (a: 2N, vertical first). */
export function stringShape(m, s, a, N, L, points, out) {
  const mu = m.P.strings[s].T / (2 * 0.864 * m.P.strings[s].f) ** 2, norm = Math.sqrt(2 / (mu * L));
  for (let p = 0; p < points; p++) {
    const x = (L * (p + 0.5)) / points;
    let y = 0;
    for (let n = 1; n <= N; n++) y += a[n - 1] * Math.sin((n * Math.PI * x) / L);
    out[p] = norm * y;
  }
  return out;
}
