/**
 * The simulating voices, wherever they run: in the audio worklet (src/cpu/worklet.js) or in a worker thread of
 * their own (src/cpu/voice-worker.js). host: { rate (the sound card's sample rate), now() (audio time, seconds,
 * of the next sample this voice outputs) }.
 *   grid  an instrument with the WebAssembly engines: the explicit grid, and (once the page sends mode shapes)
 *         the modal engine, switching between them as src/modal/policy.js says;
 *   kick  the kick drum's modal engine (src/kick);
 *   strings  a bass's or guitar's strings (src/strings), its hands and its amp.
 * They simulate at their own rate (fs), resample to the sound card's, and go to sleep (stop simulating) once
 * they have been silent for a while, waking at the next message that could make sound.
 */
import { INSTRUMENTS } from '../instruments/index.js';
import { buildGrid } from '../engine/grid.js';
import { makeExcitation, pickupOf, addHit, advance, retime, carriesFor, rampTo, ENGINE } from '../engine/params.js';
import { Resampler, StringAmp, Pickup, pickupGain } from '../dsp/dsp.js';
import { CpuCore } from './core.js';
import { ModalEngine } from '../modal/engine.js';
import { KickEngine } from '../kick/engine.js';
import { StringEngine } from '../strings/engine.js';
import { stringModel, BASS_DEFAULTS, GUITAR_DEFAULTS } from '../strings/model.js';
import { airyModes } from '../engine/coupling.js';
import { needsGrid, canUseModes } from '../modal/policy.js';
import { SLEEP_AFTER, peakOf, quietAfter } from '../engine/sleep.js';
import { exp } from '../engine/math.js';

const STRING_DEFS = { bass: BASS_DEFAULTS, guitar: GUITAR_DEFAULTS };
const FIFO = 16384;          // a voice's resampled output waiting for the next blocks
export const VIS_BLOCKS = 12;  // 128-sample blocks between visual reports
const nowMs = () => (globalThis.performance?.now ? performance.now() : Date.now());

/** A voice that simulates here: produce(n) gives n samples at its rate fs; they are resampled and queued. */
export class Sim {
  constructor(id, post, fs, host, instance) {
    this.id = id; this.post = post; this.fs = fs; this.host = host; this.instance = instance; this.rs = new Resampler(instance, fs, host.rate);
    this.fifo = new Float32Array(FIFO); this.fr = 0; this.fn = 0;
    this.blocks = 0; this.busyMs = 0; this.audioMs = 0;
  }
  setRate(fs) { if (fs !== this.fs) { this.fs = fs; this.rs.setRates(fs, this.host.rate); this.fn = 0; this.rated?.(fs); } }
  wake() { this.asleep = false; this.quiet = 0; }
  /** Audio time (s) -> samples from now at the simulation rate, for an event due then (0: as soon as possible). */
  delayFor(at) { return at == null ? 0 : Math.max(0, Math.round((at - this.host.now() - this.fn / this.host.rate) * this.fs)); }
  mixInto(mix, L) {
    if (!this.ready()) return;
    const t0 = nowMs();
    if (this.asleep && this.fn === 0) {   // costs nothing (the clock's grain would only add noise to the load)
      this.audioMs += (L / this.host.rate) * 1000;
      if (++this.blocks % VIS_BLOCKS === 0) { this.report(L); this.busyMs = this.audioMs = 0; }
      return;
    }
    // asleep (now or within this block): nothing more is simulated; what is queued plays out, the rest is silence
    while (this.fn < L && !this.asleep) {
      const n = Math.max(16, Math.ceil(((L - this.fn) * this.fs) / this.host.rate) + 4);
      const x = this.produce(n);
      // silent for a while and nothing pushing it: stop simulating until a message wakes it
      this.quiet = quietAfter(this.quiet ?? 0, peakOf(x, n), n / this.fs, this.pushing());
      if (this.quiet > SLEEP_AFTER) this.asleep = true;
      const y = this.rs.push(x);
      for (let i = 0; i < y.length; i++) this.fifo[(this.fr + this.fn + i) & (FIFO - 1)] = y[i];
      this.fn += y.length;
    }
    const m = Math.min(L, this.fn);
    for (let i = 0; i < m; i++) mix[i] += this.fifo[(this.fr + i) & (FIFO - 1)];
    this.fr = (this.fr + m) & (FIFO - 1); this.fn -= m;
    this.busyMs += nowMs() - t0; this.audioMs += (L / this.host.rate) * 1000;
    if (++this.blocks % VIS_BLOCKS === 0) { this.report(L); this.busyMs = this.audioMs = 0; }
  }
}

/** A grid instrument (and its modes) on the CPU. */
export class GridSim extends Sim {
  constructor(id, post, instance, d, host) {
    super(id, post, d.fs, host, instance);
    const spec = INSTRUMENTS[d.inst];
    this.core = new CpuCore(instance, spec);
    this.core.setup(buildGrid(spec, d.G, d.R, d.ui));
    // a plate coupling with no modes to wait for (the hi-hat): the stretching crash needs only the mask
    if (spec.coupling?.kind === 'stretch' && !spec.modal) this.core.setAiry(airyModes(null, this.core.grid, 0, 'stretch'));
    this.K = d.K; this.ex = makeExcitation(); this.ex.frad = d.frad; this.ex.mk = d.mk;
    if (d.act) Object.assign(this.ex.act, d.act);
    const pk = pickupOf(spec); this.pickup = new Pickup(instance, pk.kind, pickupGain(pk, d.fs)); this.rated = (fs) => this.pickup.set(pk.kind, pickupGain(pk, fs)); this.obuf = new Float32Array(1024);
    this.P = null; this.cfg = d.cfg; this.modal = null; this.engine = 'grid'; this.since = 0;
  }
  ready() { return !!this.P; }
  /** Something is still driving the plate: a hit, the finger, the rod on its way. */
  pushing() {
    const a = this.ex.act;
    return this.ex.hits.length > 0 || this.ex.finger || this.ex.rub > 1e-3 || Math.abs(a.z - a.T) > 1e-6 || Math.abs(a.v) > 1e-6;
  }
  onMessage(d) {
    if (d.t !== 'modes' && d.t !== 'params') this.wake();
    switch (d.t) {
      case 'modes': {
        if (d.cfg !== this.cfg) break;          // for an older configuration
        const m = new ModalEngine(this.instance, this.core.spec);
        m.setModes(d.modes, this.core.grid, d.ops, d.airy);
        this.core.setAiry(d.airy);
        if (this.P) m.setParams(this.P, this.K, this.fs);
        m.setMic(this.ex.mk);
        this.modal = m;
        break;
      }
      case 'params': {
        const stepsChanged = d.K !== this.K;
        if (d.K !== this.K) {        // step count changed: keep the motion of both engines
          const ratio = d.K / this.K, st = this.core.getState(), prev = retime(st.cur, st.prev, ratio);
          this.core.setState({ cur: st.cur, prev, carries: carriesFor(this.core.spec, this.core.grid, st.cur, prev) });
          this.modal?.retime(ratio);
          this.K = d.K;
        }
        rampTo(this.ex, this.core.spec, d.P, this.P, this.fs, stepsChanged); this.P = d.P; this.modal?.setParams(d.P, this.K, this.fs);
        break;
      }
      case 'hit': addHit(this.ex, d.h, this.ex.samp + this.delayFor(d.at)); break;
      case 'finger': this.ex.finger = d.on; this.ex.fpos = d.pos; if (d.rub) this.ex.rub = Math.max(this.ex.rub, d.rub); break;
      case 'mic': this.ex.mk = d.mk; this.modal?.setMic(d.mk); break;
      case 'act': Object.assign(this.ex.act, d.act); break;   // the hi-hat pedal: new target and rate
      case 'clear': this.core.reset(); this.modal?.reset(); break;
    }
  }
  /** n samples from whichever engine fits, handing state over when that changes. */
  produce(n) {
    const x = this.step(n);
    if (x.length > this.obuf.length) this.obuf = new Float32Array(2 * x.length);
    const o = this.obuf.subarray(0, x.length); o.set(x);
    return this.pickup.run(o);
  }
  step(L) {
    const spec = this.core.spec, m = this.modal?.ready ? this.modal : null;
    if (this.engine === 'modal' && (!m || needsGrid(spec, this.P, this.ex, L))) {
      if (m) this.core.setState(m.toGrid());
      this.engine = 'grid'; this.since = 0;
    }
    if (this.engine === 'grid') {
      const out = this.core.run(L, this.P, this.ex, this.K, this.fs);
      this.gridRan = true;
      this.since += L / this.fs;
      if (m) {
        const st = this.core.views();   // read in place: no copy every chunk
        if (canUseModes(spec, this.P, this.core.grid, this.ex, st.cur, st.prev, this.since, L, m.ctx)) {
          m.fromGrid(st.cur, st.prev); m.setGlow(this.core.state().e); this.engine = 'modal';
        }
      }
      return out;
    }
    const out = m.run(L, this.ex);
    advance(this.ex, L, this.fs);
    return out;
  }
  report(L) {
    if (this.asleep) { this.post({ t: 'vis', id: this.id, asleep: true, load: this.busyMs / this.audioMs, engine: 'asleep' }); return; }
    const s = this.engine === 'modal' ? this.modal.field(exp((-VIS_BLOCKS * L) / (ENGINE.glowTime * this.host.rate))) : this.core.state();
    this.post({ t: 'vis', id: this.id, u: s.u.slice(), e: s.e.slice(), load: this.busyMs / this.audioMs, engine: this.gridRan ? 'grid' : this.engine, modes: this.modal?.count ?? 0 });
    this.gridRan = false;   // report the grid if it ran at all since the last report
  }
}

/** The kick drum's modal engine. */
export class KickSim extends Sim {
  constructor(id, post, instance, d, host) {
    super(id, post, d.model.fs, host, instance);
    this.kick = new KickEngine(instance); this.mic = 'inside'; this.gain = 1;
    this.onMessage({ ...d, t: 'model' });
  }
  ready() { return this.kick.ready; }
  pushing() { return this.kick.beaterState.Fc > 0 || !!this.due?.length; }   // the beater on the head, or a stroke still to come
  onMessage(d) {
    if (d.t !== 'model') this.wake();
    switch (d.t) {
      case 'model':
        this.setRate(d.model.fs);
        this.kick.setModel(d.model); if (d.beater) this.kick.setBeater(d.beater);
        if (d.gain != null) this.gain = d.gain;
        this.display = d.display;
        this.disp = new Float32Array(d.NN); this.glow = new Float32Array(d.NN); this.dispU = new Float32Array(d.display.ix.length);
        break;
      case 'stroke':
        if (d.at != null && this.delayFor(d.at) > 0) { (this.due ??= []).push({ n: this.delayFor(d.at), v: d.v, hold: d.hold, kin: d.kin, top: d.top }); break; }
        this.strike(d); break;
      case 'release': this.kick.release(); break;
      case 'beater': this.kick.setBeater(d.beater); break;
      case 'mic': this.mic = d.mic; this.gain = d.gain; if (d.outside) this.kick.setOutside(d.outside); break;
      case 'clear': this.kick.reset(); break;
    }
  }
  /** n samples; a stroke due within them starts at its own sample (the run is split there). */
  produce(n) {
    if (!this.buf || this.buf.length < n) this.buf = new Float32Array(Math.max(n, 1024));
    const due = this.due ?? [], x = this.buf.subarray(0, n), g = this.gain;
    due.sort((a, b) => a.n - b.n);
    for (let done = 0; ;) {
      if (due.length && due[0].n <= done) { this.strike(due.shift()); continue; }
      const until = due.length ? Math.min(n, due[0].n) : n;
      if (until > done) {
        const o = this.kick.run(until - done), y = this.mic === 'inside' ? o.inside : o.front;   // front and close mics share the outside channel
        for (let i = 0; i < until - done; i++) x[done + i] = y[i] * g;
        done = until;
      }
      if (done >= n) break;
    }
    for (const s of due) s.n -= n;
    return x;
  }
  strike(s) {
    if (s.kin) this.kick.setKin(s.kin);
    if (s.top) this.kick.setTop(s.top);
    this.kick.stroke(s.v, s.hold);
  }
  report(L) {
    if (this.asleep) { this.post({ t: 'vis', id: this.id, asleep: true, load: this.busyMs / this.audioMs, engine: 'asleep' }); return; }
    // the batter from its low modes, scaled for drawing; glow = recent peak
    const D = this.display, u = this.kick.field(D, this.dispU), dec = exp((-VIS_BLOCKS * L) / (ENGINE.glowTime * this.host.rate));
    this.disp.fill(0);
    for (let n = 0; n < D.ix.length; n++) { const k = D.ix[n], v = u[n] * D.scale; this.disp[k] = v; this.glow[k] = Math.max(Math.abs(v), this.glow[k] * dec); }
    this.post({ t: 'vis', id: this.id, u: this.disp.slice(), e: this.glow.slice(), load: this.busyMs / this.audioMs, engine: 'modes', modes: this.kick.count, beater: this.kick.beaterState });
  }
}

/**
 * A string instrument (d.inst: bass, guitar): its strings' modes, the hands' events at their samples (from the
 * page: note { s, fret, how, hold }, off { s, damp }, strings { tables }), the amp after the pickups. Reports each
 * string's shape for drawing.
 */
export class StringSim extends Sim {
  constructor(id, post, instance, d, host) {
    super(id, post, d.fs, host, instance);
    this.P = STRING_DEFS[d.inst];
    this.e = new StringEngine(instance);
    this.e.setModel(stringModel(this.P, d.fs, undefined, d.tables));
    this.gain = d.gain; this.amp = new StringAmp(instance, d.fs, d.amp.kind); this.amp.set(d.amp, this.gain); this.due = [];
  }
  ready() { return this.e.ready; }
  pushing() { return this.due.length > 0; }
  onMessage(d) {
    this.wake();
    switch (d.t) {
      case 'note': case 'off': case 'strings': case 'bend': this.due.push({ n: this.delayFor(d.at) + Math.round((d.later ?? 0) * this.fs), d }); break;
      case 'amp': this.amp.set(d.amp); break;
      case 'clear': { const m = this.e.model; this.e.setModel(stringModel(this.P, this.fs, m.frets, m.opts)); this.amp.reset(); break; }
    }
  }
  apply(d, at) {
    const e = this.e, m = e.model;
    if (d.t === 'note') {
      if (d.hold != null) e.damp(d.s, d.hold, at);
      if (d.fret !== m.frets[d.s]) e.fret(d.s, d.fret, at);
      if (d.how) e.pluck(d.s, d.how, at);
    } else if (d.t === 'off') e.damp(d.s, d.damp, at);
    else if (d.t === 'bend') e.bend(d.s, d.semis, d.vib, at);
    else if (d.t === 'strings') { m.opts = d.tables; for (let s = 0; s < m.Ns.length; s++) e.fret(s, m.frets[s], at); }
  }
  produce(n) {
    if (this.due.length) {
      const now = this.due.filter((x) => x.n < n).sort((a, b) => a.n - b.n);
      this.due = this.due.filter((x) => x.n >= n);
      for (const x of this.due) x.n -= n;
      for (const x of now) this.apply(x.d, x.n);
    }
    return this.amp.run(this.e.run(n).pickup);   // the amp's out gain is the voice's
  }
  report() {
    if (this.asleep) { this.post({ t: 'vis', id: this.id, asleep: true, load: this.busyMs / this.audioMs, engine: 'asleep' }); return; }
    const strings = this.e.model.Ns.map((_, s) => ({ fret: this.e.model.frets[s], y: this.e.shape(s, 48).slice() }));
    this.post({ t: 'vis', id: this.id, strings, load: this.busyMs / this.audioMs, engine: 'modes', modes: this.e.model.M });
  }
}

/** The CPU voices by the kind the page asks for (src/core/voices.js simulate()): in the worklet or a worker. */
export const SIM_VOICES = { grid: GridSim, kick: KickSim, strings: StringSim };
