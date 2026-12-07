/**
 * AudioWorklet processor (bundled separately and loaded from a string): a set of voices, mixed.
 *
 * Every voice has an id the page chose and is one of:
 *   ring  plays samples the page posts (the GPU engine, and modes run on the page);
 *   grid  runs an instrument here with the WebAssembly engines: the explicit grid, and (once the page sends mode
 *         shapes) the modal engine, switching between them as src/modal/policy.js says;
 *   kick  runs the kick drum's modal engine (src/kick).
 * The grid and kick voices simulate at their own rate (fs) and resample to the sound card's, and go to sleep
 * (stop simulating) once they have been silent for a while, waking at the next message that could make sound.
 * Each voice has a level and a pan; the mix gets a little room (a small Freeverb-style reverb), a DC blocker and
 * a soft limiter, in stereo.
 *
 * Messages in:  wasm, gain (master), room (reverb send 0..1), voice {id, kind, ...setup} (adds or replaces),
 *               drop {id}, mix {id, gain, pan}, to {id, m} (a message for one voice: see each class's onMessage).
 * Messages out: vis {id, ...} (displacement, energy, load, engine) about 30 times a second per simulating voice;
 *               under {id} (a ring voice's samples ran out); err.
 */
import { INSTRUMENTS } from '../instruments/index.js';
import { buildGrid } from '../engine/grid.js';
import { makeExcitation, makeOutput, addHit, advance, retime, carriesFor, ENGINE } from '../engine/params.js';
import { Resampler } from '../engine/resample.js';
import { CpuCore } from './core.js';
import { ModalEngine } from '../modal/engine.js';
import { KickEngine } from '../kick/engine.js';
import { airyModes } from '../engine/coupling.js';
import { needsGrid, canUseModes } from '../modal/policy.js';

const RING = 32768;          // a ring voice's samples posted by the page
const FIFO = 16384;          // a simulating voice's resampled output waiting for the next blocks
const VIS_BLOCKS = 12;       // blocks between visual reports
const SILENT = 1e-5;         // output below this (about -100 dB of a full hit) counts as silence
const SLEEP_AFTER = 0.5;     // seconds of silence, with nothing pushing, before a voice sleeps
const nowMs = () => (globalThis.performance?.now ? performance.now() : Date.now());

/** A small stereo room: Freeverb's combs and allpasses (Jezar's tunings, scaled to the sample rate). */
class Room {
  constructor(sr) {
    const k = sr / 44100, combs = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617], aps = [556, 441, 341, 225], spread = 23;
    const mk = (n) => ({ b: new Float32Array(Math.round(n * k)), i: 0, f: 0 });
    this.c = [combs.map(mk), combs.map((n) => mk(n + spread))];
    this.a = [aps.map(mk), aps.map((n) => mk(n + spread))];
    this.fb = 0.8; this.damp = 0.3;
  }
  /** One sample in (mono send), stereo out into o[0], o[1]. */
  tick(x, o) {
    for (let ch = 0; ch < 2; ch++) {
      let y = 0;
      for (const c of this.c[ch]) {
        const v = c.b[c.i]; c.f = v * (1 - this.damp) + c.f * this.damp;
        c.b[c.i] = x + c.f * this.fb; c.i = (c.i + 1) % c.b.length; y += v;
      }
      for (const a of this.a[ch]) { const v = a.b[a.i]; a.b[a.i] = y + v * 0.5; a.i = (a.i + 1) % a.b.length; y = v - y; }
      o[ch] = y * 0.03;
    }
  }
}

/** Plays what the page sends. */
class RingVoice {
  constructor(id, post) { this.id = id; this.post = post; this.ring = new Float32Array(RING); this.w = 0; this.r = 0; this.n = 0; this.fed = false; }
  onMessage(d) {
    if (d.t === 'idle') { this.fed = false; return; }   // the page's engine is asleep: no samples is no dropout
    if (d.t !== 'samples') return;
    this.fed = true;
    for (const v of d.s) { this.ring[this.w] = v; this.w = (this.w + 1) & (RING - 1); }
    this.n = Math.min(RING, this.n + d.s.length);
  }
  /** Adds L samples into mix. */
  mixInto(mix, L) {
    // the page's samples ran out mid-stream (not just before the first): tell it to work further ahead
    if (this.fed && this.n < L && currentTime - (this.underAt ?? -1) > 0.25) { this.underAt = currentTime; this.post({ t: 'under', id: this.id }); }
    const m = Math.min(L, this.n);
    for (let i = 0; i < m; i++) { mix[i] += this.ring[this.r]; this.r = (this.r + 1) & (RING - 1); }
    this.n -= m;
  }
}

/** A voice that simulates here: produce(n) gives n samples at its rate fs; they are resampled and queued. */
class SimVoice {
  constructor(id, post, fs) {
    this.id = id; this.post = post; this.fs = fs; this.rs = new Resampler(fs, sampleRate);
    this.fifo = new Float32Array(FIFO); this.fr = 0; this.fn = 0;
    this.blocks = 0; this.busyMs = 0; this.audioMs = 0;
  }
  setRate(fs) { if (fs !== this.fs) { this.fs = fs; this.rs = new Resampler(fs, sampleRate); this.fn = 0; } }
  wake() { this.asleep = false; this.quiet = 0; }
  /** Audio time (s) -> samples from now at the simulation rate, for an event due then (0: as soon as possible). */
  delayFor(at) { return at == null ? 0 : Math.max(0, Math.round((at - currentTime - this.fn / sampleRate) * this.fs)); }
  mixInto(mix, L) {
    if (!this.ready()) return;
    const t0 = nowMs();
    if (this.asleep && this.fn === 0) {   // costs nothing (the clock's grain would only add noise to the load)
      this.audioMs += (L / sampleRate) * 1000;
      if (++this.blocks % VIS_BLOCKS === 0) { this.report(L); this.busyMs = this.audioMs = 0; }
      return;
    }
    while (this.fn < L) {
      const n = Math.max(16, Math.ceil(((L - this.fn) * this.fs) / sampleRate) + 4);
      const x = this.produce(n);
      let peak = 0; for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(x[i]));
      // silent for a while and nothing pushing it: stop simulating until a message wakes it
      this.quiet = peak < SILENT && !this.pushing() ? (this.quiet ?? 0) + n / this.fs : 0;
      if (this.quiet > SLEEP_AFTER) this.asleep = true;
      const y = this.rs.push(x);
      for (let i = 0; i < y.length; i++) this.fifo[(this.fr + this.fn + i) & (FIFO - 1)] = y[i];
      this.fn += y.length;
    }
    for (let i = 0; i < L; i++) mix[i] += this.fifo[(this.fr + i) & (FIFO - 1)];
    this.fr = (this.fr + L) & (FIFO - 1); this.fn -= L;
    this.busyMs += nowMs() - t0; this.audioMs += (L / sampleRate) * 1000;
    if (++this.blocks % VIS_BLOCKS === 0) { this.report(L); this.busyMs = this.audioMs = 0; }
  }
}

/** A grid instrument (and its modes) on the CPU. */
class GridVoice extends SimVoice {
  constructor(id, post, instance, d) {
    super(id, post, d.fs);
    this.instance = instance;
    const spec = INSTRUMENTS[d.inst];
    this.core = new CpuCore(instance, spec);
    this.core.setup(buildGrid(spec, d.G, d.R, d.ui));
    // a plate coupling with no modes to wait for (the hi-hat): the stretching crash needs only the mask
    if (spec.coupling?.kind === 'stretch' && !spec.modal) this.core.setAiry(airyModes(null, this.core.grid, 0, 'stretch'));
    this.K = d.K; this.ex = makeExcitation(); this.ex.frad = d.frad; this.ex.mk = d.mk;
    if (d.act) Object.assign(this.ex.act, d.act);
    this.out = makeOutput(spec, d.fs);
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
        if (d.K !== this.K) {        // step count changed: keep the motion of both engines
          const ratio = d.K / this.K, st = this.core.getState(), prev = retime(st.cur, st.prev, ratio);
          this.core.setState({ cur: st.cur, prev, carries: carriesFor(this.core.spec, this.core.grid, st.cur, prev) });
          this.modal?.retime(ratio);
          this.K = d.K;
        }
        this.P = d.P; this.modal?.setParams(d.P, this.K, this.fs);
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
  produce(n) { return this.out(this.step(n)); }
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
    const s = this.engine === 'modal' ? this.modal.field(Math.exp((-VIS_BLOCKS * L) / (ENGINE.glowTime * sampleRate))) : this.core.state();
    this.post({ t: 'vis', id: this.id, u: s.u.slice(), e: s.e.slice(), load: this.busyMs / this.audioMs, engine: this.gridRan ? 'grid' : this.engine, modes: this.modal?.count ?? 0 });
    this.gridRan = false;   // report the grid if it ran at all since the last report
  }
}

/** The kick drum's modal engine. */
class KickVoice extends SimVoice {
  constructor(id, post, instance, d) {
    super(id, post, d.model.fs);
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
        if (d.at != null && this.delayFor(d.at) > 0) { (this.due ??= []).push({ n: this.delayFor(d.at), v: d.v, hold: d.hold }); break; }
        this.kick.stroke(d.v, d.hold); break;
      case 'release': this.kick.release(); break;
      case 'beater': this.kick.setBeater(d.beater); break;
      case 'mic': this.mic = d.mic; this.gain = d.gain; break;
      case 'clear': this.kick.reset(); break;
    }
  }
  produce(n) {
    // strokes due later: start them at the chunk they fall in (a chunk is a fraction of a millisecond)
    if (this.due?.length) { for (const s of this.due) s.n -= n; const now = this.due.filter((s) => s.n <= 0); this.due = this.due.filter((s) => s.n > 0); for (const s of now) this.kick.stroke(s.v, s.hold); }
    const o = this.kick.run(n), x = this.mic === 'front' ? o.front : o.inside, g = this.gain;
    for (let i = 0; i < n; i++) x[i] *= g;
    return x;
  }
  report(L) {
    if (this.asleep) { this.post({ t: 'vis', id: this.id, asleep: true, load: this.busyMs / this.audioMs, engine: 'asleep' }); return; }
    // the batter from its low modes, scaled for drawing; glow = recent peak
    const D = this.display, u = this.kick.field(D, this.dispU), dec = Math.exp((-VIS_BLOCKS * L) / (ENGINE.glowTime * sampleRate));
    this.disp.fill(0);
    for (let n = 0; n < D.ix.length; n++) { const k = D.ix[n], v = u[n] * D.scale; this.disp[k] = v; this.glow[k] = Math.max(Math.abs(v), this.glow[k] * dec); }
    this.post({ t: 'vis', id: this.id, u: this.disp.slice(), e: this.glow.slice(), load: this.busyMs / this.audioMs, engine: 'modes', modes: this.kick.count, beater: this.kick.beaterState });
  }
}

class KitProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.voices = new Map(); this.levels = new Map();
    this.gain = 1; this.send = 0.15; this.room = new Room(sampleRate); this.ro = [0, 0];
    this.x1 = [0, 0]; this.y1 = [0, 0]; this.mix = new Float32Array(128);
    this.post = (m) => this.port.postMessage(m);
    this.port.onmessage = (e) => { try { this.onMessage(e.data); } catch (err) { this.report(err); } };
  }
  report(err) { this.post({ t: 'err', m: String(err?.stack || err) }); }

  onMessage(d) {
    switch (d.t) {
      case 'gain': this.gain = d.g; break;
      case 'room': this.send = d.v; break;
      case 'mix': this.levels.set(d.id, { gain: d.gain ?? 1, pan: d.pan ?? 0 }); break;
      case 'wasm': this.module = new WebAssembly.Module(d.bytes); break;
      case 'voice': {
        // each simulating voice gets its own WebAssembly instance: the modal and kick engines share one heap per instance
        const inst = () => new WebAssembly.Instance(this.module);
        const v = d.kind === 'ring' ? new RingVoice(d.id, this.post)
          : d.kind === 'grid' ? new GridVoice(d.id, this.post, inst(), d)
          : d.kind === 'kick' ? new KickVoice(d.id, this.post, inst(), d) : null;
        if (!v) throw new Error(`unknown voice kind ${d.kind}`);
        this.voices.set(d.id, v);
        break;
      }
      case 'drop': this.voices.delete(d.id); this.levels.delete(d.id); break;
      case 'to': this.voices.get(d.id)?.onMessage(d.m); break;
    }
  }

  process(_inputs, outputs) {
    try { this.render(outputs[0]); } catch (err) { if (!this.failed) { this.failed = true; this.report(err); } }
    return true;
  }

  render(out) {
    const L = out[0].length;
    if (!this.lr || this.mix.length !== L) { this.mix = new Float32Array(L); this.lr = [new Float32Array(L), new Float32Array(L)]; this.wet = new Float32Array(L); }
    const mix = this.mix, [l, r] = this.lr, wet = this.wet;
    l.fill(0); r.fill(0); wet.fill(0);
    for (const [id, v] of this.voices) {
      mix.fill(0); v.mixInto(mix, L);
      // constant-power pan
      const lv = this.levels.get(id) ?? { gain: 1, pan: 0 }, a = ((lv.pan + 1) * Math.PI) / 4;
      const gl = lv.gain * Math.cos(a) * Math.SQRT2, gr = lv.gain * Math.sin(a) * Math.SQRT2;
      for (let i = 0; i < L; i++) { const x = mix[i]; l[i] += x * gl; r[i] += x * gr; wet[i] += x * lv.gain; }
    }
    const ro = this.ro, chans = Math.min(2, out.length);   // the node is made with two output channels
    for (let i = 0; i < L; i++) {
      this.room.tick(wet[i] * this.send, ro);
      for (let ch = 0; ch < chans; ch++) {
        const x = (ch ? r[i] : l[i]) + ro[ch];
        const y = x - this.x1[ch] + 0.996 * this.y1[ch]; this.x1[ch] = x; this.y1[ch] = y;   // DC blocker
        out[ch][i] = Math.tanh(y * this.gain);                                                  // soft limiter
      }
    }
  }
}
registerProcessor('kit', KitProcessor);
