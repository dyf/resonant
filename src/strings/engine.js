/**
 * A string instrument (bass, guitar) on the CPU: its assembly (src/parts/strings.js) in WebAssembly, driven by
 * the hands. Also the host's steps both engines share (stringFret, stringPluck, stringDamp: what an event writes
 * into the next arrays, and the event).
 *   setModel(model)              a stringModel (src/strings/model.js): every string's tables at its fret
 *   fret(s, fret, at)            string s stopped at a fret from sample `at` of the next run (0: open)
 *   pluck(s, how, at)            pluck string s: { x (m from the bridge), width, angle, force (N), time (s) }
 *   damp(s, rate, at)            damping on string s from then on (1/s): 0 free, ~40 a muting hand
 *   run(n)                       -> { pickup } the pickups' signal
 * Events are queued until the next run.
 */
import { AssemblyCpu } from '../parts/cpu.js';
import { OUT_MAX, EV_MAX } from '../parts/assembly.js';
import { BASS, GUITAR } from '../parts/strings.js';
import { stringTables, pluckWeights, fretLength } from './model.js';

export const TABLES = ['K1', 'K2', 'UD', 'UDH', 'LAM', 'PU'];
/** The assembly for a model's instrument. */
export const assemblyFor = (m) => ({ bass: BASS, guitar: GUITAR })[m.P.name];

/** A stringModel as its assembly's model (the next arrays start as the current ones). */
export function stringAsm(m, touch = 60) {
  const a = assemblyFor(m);
  const arrays = { u: new Float32Array(m.M), up: new Float32Array(m.M), PLK: new Float32Array(m.M), PLKn: new Float32Array(m.M) };
  for (const k of TABLES) { arrays[k] = m[k]; arrays[`${k}n`] = m[k].slice(); }
  const counts = { M: m.M };
  m.Ns.forEach((N, i) => { counts[`e${i}`] = m.starts[i] + 2 * N; });
  const params = { h: m.h, eps: 1e-12, touch };
  a.parts.forEach((p, i) => { params[`beta_${p}`] = m.betas[i]; });
  return { counts, arrays, params, init: { r: Math.sqrt(2e-12) } };
}

/**
 * What stopping string s at a fret takes: its next tables (writes into the next arrays, by name, from mode `at`)
 * and the event that switches to them. Updates the model's record of the frets and the string's beta.
 */
export function stringFret(m, s, fret, at = 0) {
  const N = m.Ns[s], o = m.starts[s], t = Object.fromEntries(TABLES.map((k) => [k, new Float32Array(2 * N)]));
  m.betas[s] = stringTables(m.P, s, N, fretLength(fret, m.P.scale), m.fs, t, 0, m.opts);
  m.frets[s] = fret;
  return { writes: TABLES.map((k) => ({ name: `${k}n`, at: o, data: t[k] })), event: { name: 'tune', at, args: { str: s } } };
}
/** A pluck of string s: { x (m from the bridge), width (m), angle (from the vertical), force (N), time (s) }. */
export function stringPluck(m, s, { x = 0.12, width = 0.012, angle = 1.2, force = 5, time = 0.012 } = {}, at = 0) {
  const N = m.Ns[s], w = new Float32Array(2 * N);
  pluckWeights(m.P, s, N, fretLength(m.frets[s], m.P.scale), x, width, angle, w, 0);
  return { writes: [{ name: 'PLKn', at: m.starts[s], data: w }], event: { name: 'pluck', at, args: { str: s, pF: force, pT: time } } };
}
export const stringDamp = (s, rate, at = 0) => ({ name: 'damp', at, args: { str: s, dv: rate } });
// the bass's names for them (older code and tests)
export const bassFret = stringFret, bassPluck = stringPluck, bassDamp = stringDamp, bassAsm = stringAsm;

export class StringEngine {
  constructor(instance) { this.instance = instance; this.model = null; this.events = []; }
  get ready() { return !!this.model; }

  setModel(m) {
    this.model = m; this.a = assemblyFor(m);
    this.c = new AssemblyCpu(this.instance, this.a).load(stringAsm(m));
    this.events = [];
  }

  fret(s, fret, at = 0) { this.apply(stringFret(this.model, s, fret, at)); this.c.set(`beta_${this.a.parts[s]}`, this.model.betas[s]); }
  pluck(s, how = {}, at = 0) { this.apply(stringPluck(this.model, s, how, at)); }
  damp(s, rate, at = 0) { this.push(stringDamp(s, rate, at)); }
  apply({ writes, event }) {
    // a second change to one string's next tables in a run: run up to it first, so the first takes the old ones
    if ((event.name === 'tune' || event.name === 'pluck') && this.events.some((e) => e.args?.str === event.args.str && e.name === event.name)) this.flush(event.at);
    for (const w of writes) this.c.array(w.name).set(w.data, w.at);
    this.push(event);
  }
  push(e) {
    if (this.events.length >= EV_MAX) this.flush(e.at);
    this.events.push(e);
  }
  /**
   * Run now, up to sample `at` of the coming run (events are kept at their samples from that run's start), and
   * keep what it made: run() hands it out first. For more events than a run takes, or a string changed twice.
   */
  flush(at) {
    const from = this.made?.length ?? 0;
    if (at <= from) return;
    const here = this.events.filter((e) => e.at < at), x = this.runRaw(at - from, here.map((e) => ({ ...e, at: Math.max(0, e.at - from) })));
    this.made = concat(this.made, x);
    this.events = this.events.filter((e) => e.at >= at);
  }
  runRaw(n, events) {
    const out = new Float32Array(n);
    for (let t0 = 0; t0 < n; t0 += OUT_MAX) {
      const k = Math.min(OUT_MAX, n - t0), ev = events.filter((e) => e.at >= t0 && e.at < t0 + k).map((e) => ({ ...e, at: e.at - t0 }));
      out.set(this.c.run(k, ev).pickup, t0);
    }
    return out;
  }

  run(n) {
    if (!this.tape || this.tape.length < n) this.tape = new Float32Array(Math.max(n, 1024));
    const out = this.tape.subarray(0, n), made = this.made ?? new Float32Array(0), from = Math.min(made.length, n);
    out.set(made.subarray(0, from));
    if (n > from) out.set(this.runRaw(n - from, this.events.map((e) => ({ ...e, at: Math.max(0, e.at - from) }))), from);
    this.made = made.length > n ? made.slice(n) : null;   // (a flush past this run: the next starts with it)
    this.events = [];
    return { pickup: out };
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
    for (let n = 1; n <= N; n++) y += a[n - 1] * Math.sin((n * Math.PI * x) / L);
    out[p] = norm * y;
  }
  return out;
}

function concat(a, b) { if (!a?.length) return b; const c = new Float32Array(a.length + b.length); c.set(a); c.set(b, a.length); return c; }
