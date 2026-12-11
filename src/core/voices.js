/**
 * Voices: one playing instrument each, whichever engine runs it. The page talks to every instrument through the
 * same interface, and keeps a list of them (src/cpu/worklet.js keeps the matching list on the audio side).
 *
 *   configure(ui)        build or rebuild for the current controls; resolves false if superseded
 *   update(ui)           controls changed (no rebuild)
 *   gesture(e)           a performer's gesture (instruments/gestures.js): strike, press, pedal, foot; timed by e.at
 *     (strike(u, vel, at), setFinger(on, u, rub) and setRod(T, rate) do the work underneath)
 *   setMic(u)            move the pickup
 *   tick(k, clock)       page-side engines: simulate k more samples and post them (clock: the shared audio clock)
 *   onWorklet(d)         a report from this voice's worklet side
 *   clear(), drop()      silence; remove
 *   setMix(gain, pan)    level and place in the stereo mix
 * Voices go to sleep (stop simulating) after half a second of silence with nothing driving them, and wake at the
 * next hit, finger, pedal or control change: a kit of mostly quiet instruments costs little.
 *   pitch()              { hz, text } for the readout;  status() one line about the engine
 *   grid, mic, finger, surface, engine, backend, busy   for input mapping and drawing
 *
 * Kinds: GpuVoice (grid on the GPU, modes on the page), CpuVoice (grid and modes in the worklet), KickVoice
 * (the kick's modal engine in the worklet). makeVoice picks one.
 */
import { buildGrid, nearestInside } from '../engine/grid.js';
import { makeExcitation, pickupOf, addHit, advance, retime, rampTo, ENGINE } from '../engine/params.js';
import { ampGain } from '../dsp/dsp.js';
import { ModalEngine } from '../modal/engine.js';
import { needsGrid, canUseModes } from '../modal/policy.js';
import { airyModes } from '../engine/coupling.js';
import { kickLayout, kickRestState, kickMoveState, KS } from '../kick/wgsl.js';
import { strikeWeights, micWeights } from '../kick/model.js';
import { DRUM_GESTURES, PEDAL_RATES } from '../instruments/gestures.js';
import { stringModel, fretLength } from '../strings/model.js';
import { stringFret, stringPluck, stringDamp, stringBend, stringShape, slideSteps } from '../strings/engine.js';
import { kindFor, stringLayout, stringRestState } from '../strings/wgsl.js';
import { EV_MAX } from '../parts/assembly.js';
import { SLEEP_AFTER, peakOf, quietAfter } from '../engine/sleep.js';
import { hypot } from '../lang/geometry.js';   // sqrt(x*x + y*y): the C++ engine's too (Math.hypot is not)

/**
 * A round drum's picture turned by angle a (its modes are drawn with the stroke on the +x axis): each cell takes
 * the value at its spot turned back. The cell maps are kept per grid and per 1/64 turn.
 */
const turnMaps = new WeakMap();
function turned(grid, s, a) {
  if (!a || !s?.u) return s;
  const q = ((Math.round((a / (2 * Math.PI)) * 64) % 64) + 64) % 64;
  if (!q) return s;
  let maps = turnMaps.get(grid); if (!maps) turnMaps.set(grid, (maps = new Map()));
  let map = maps.get(q);
  if (!map) {
    const { G } = grid, c = G / 2, t = (-q / 64) * 2 * Math.PI, cs = Math.cos(t), sn = Math.sin(t);
    map = new Int32Array(grid.NN).fill(-1);
    for (const k of grid.ix) {
      const x = (k % G) + 0.5 - c, y = Math.floor(k / G) + 0.5 - c;
      const sx = Math.floor(c + cs * x - sn * y), sy = Math.floor(c + sn * x + cs * y);
      if (sx >= 0 && sy >= 0 && sx < G && sy < G) map[k] = sy * G + sx;
    }
    maps.set(q, map);
  }
  const out = {};
  for (const key of ['u', 'e']) {
    const src = s[key]; if (!src) continue;
    const d = new Float32Array(src.length);
    for (let k = 0; k < map.length; k++) if (map[k] >= 0) d[k] = src[map[k]];
    out[key] = d;
  }
  return { ...s, ...out };
}
const NOTES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];

/**
 * env: what voices share — gpu (GpuEngine or null), audio (AudioOut), instance() (a Promise of a new WebAssembly
 * instance: one per voice, since the modal engine keeps its arrays in one heap per instance),
 * wasmMeta, solver() (the shared ModeSolver), load(voice, wall, gpu) (meter samples), changed(voice) (the
 * readout or status changed).
 */
/** About how much of a CPU thread an instrument's voice uses (spec.cpuCost; measured ones replace it once running). */
export const cpuCost = (spec) => spec.cpuCost ?? 0.3;

export function makeVoice(id, spec, backend, env) {
  const v = VOICES[spec.kind ?? 'grid'];
  if (!v) throw new Error(`no voice for ${spec.kind}`);
  return new (backend === 'gpu' && env.gpu ? v.gpu : v.cpu)(id, spec, env);
}

class Voice {
  constructor(id, spec, env) {
    Object.assign(this, { id, spec, env, grid: null, mic: null, finger: null, surface: null, engine: 'grid', busy: true, modes: '', ex: makeExcitation() });
    this.cfg = 0;
  }
  gridPos([ux, uy]) { return [ux * this.grid.R + this.grid.G / 2, uy * this.grid.R + this.grid.G / 2]; }
  insideAt(u) {
    const [x, y] = this.gridPos(u), i = Math.floor(x), j = Math.floor(y), G = this.grid.G;
    return i >= 0 && j >= 0 && i < G && j < G && this.grid.inside[j * G + i] === 1;
  }
  micCell() { return nearestInside(this.grid, ...this.gridPos(this.mic)); }
  /** To this voice's simulating side: its worker thread, or the worklet. */
  send(m) { if (this.worker) this.worker.postMessage(m); else this.env.audio.post({ t: 'to', id: this.id, m }); }
  /**
   * Make (or remake) the simulating side of a CPU voice: in a thread of the pool when the browser allows
   * (src/app/pool.js, src/cpu/voice-worker.js; playing through a 'port' voice in the worklet), else in the
   * worklet itself.
   */
  simulate(kind, setup) {
    const audio = this.env.audio;
    if (!audio.ready) return;                  // made once audio starts (configureAll)
    if (this.worker === undefined || this.workerFor !== audio.node) {
      this.worker?.terminate();
      const ch = new MessageChannel();
      this.worker = this.env.pool?.()?.open(ch.port2, cpuCost(this.spec)) ?? null;
      this.workerFor = audio.node;
      if (this.worker) {
        audio.post({ t: 'voice', id: this.id, kind: 'port', port: ch.port1 }, [ch.port1]);
        this.worker.onmessage = (e) => (e.data.t === 'err' ? console.warn('voice thread:', e.data.m) : this.onWorklet(e.data));
        const w = this.worker;
        w.onerror = (e) => {
          console.warn('voice thread failed', e.message);
          if (this.worker !== w) return;
          this.worker = null; this.env.threadFailed(this);
        };
      }
    }
    if (this.worker) this.worker.postMessage({ t: 'voice', kind, ...setup });
    else audio.post({ t: 'voice', id: this.id, kind, ...setup });
  }
  /** Where the CPU engine runs, for the status line. */
  thread() {
    if (!this.worker) return 'WebAssembly in the audio thread';
    const n = this.worker.thread?.slots.size ?? 1;
    return n > 1 ? `WebAssembly in a thread shared with ${n - 1} other voice${n > 2 ? 's' : ''}` : 'WebAssembly in a thread of its own';
  }
  setMix(gain, pan) { this.mix = { gain, pan }; this.env.audio.post({ t: 'mix', id: this.id, gain, pan }); }
  /** After (re)creating the worklet side: its level and pan again. */
  postMix() { if (this.mix) this.env.audio.post({ t: 'mix', id: this.id, ...this.mix }); }
  drop() { this.env.audio.post({ t: 'drop', id: this.id }); this.worker?.terminate(); this.worker = undefined; }
  setRod() {}
  /** A random number: the session's (seeded headless), else Math.random. */
  rand() { return (this.env.random ?? Math.random)(); }
  /** Run f once a burst of control changes settles (at once headless: env.immediate). */
  soon(f) { clearTimeout(this.later); if (this.env.immediate) f(); else this.later = setTimeout(f, 60); }
  /** A gesture (instruments/gestures.js): what the performer does, at audio time e.at (null: now). */
  gesture(e) {
    if (!(this.spec.gestures ?? DRUM_GESTURES).includes(e.gesture)) return;
    switch (e.gesture) {
      case 'strike': return this.strike(e.u, e.vel, e.at);
      case 'press': return this.setFinger(e.on, e.u, e.rub ?? 0);
      case 'pedal': this.pedal = e.value; return this.moveRod(e.fast ? PEDAL_RATES.stamp : e.follow ? PEDAL_RATES.follow : PEDAL_RATES.calm);
      case 'foot':
        if (this.foot === e.down) return;
        this.foot = e.down; return this.moveRod(e.down ? PEDAL_RATES.stamp : PEDAL_RATES.release);
    }
  }
  /** The rod's target from the pedal and the foot (the foot holds it down), and the rate it moves at. */
  rodAt(rate = PEDAL_RATES.calm) {
    const s = this.spec;
    return s.rodTarget ? { T: s.rodTarget(this.foot ? 1 : this.pedal ?? this.ui?.pedal ?? 0), w: rate } : null;
  }
  moveRod(rate) { const r = this.rodAt(rate); if (r && !this.busy) this.setRod(r.T, r.w); }
  tick() {}
  onWorklet() {}
  pitch() {
    const s = this.spec, f = s.pitch(this.ui, this.fs, this.K, this.grid.R, this.P);
    if (!f) return { hz: s.noPitch[0], text: s.noPitch[1] };
    const n = Math.round(12 * Math.log2(f / 440) + 69);
    return { hz: Math.round(f) + ' Hz', text: `fundamental · near ${NOTES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}` };
  }
}

/** A grid instrument (drum, cymbal, hi-hat): the parts shared by the GPU and CPU voices. */
class GridVoice extends Voice {
  /** The grid size for this engine: the user's choice, within what the engine can hold. */
  gridFor(ui, backend) {
    const spec = this.spec, base = spec.grid[backend];
    const max = backend === 'gpu' ? this.env.gpu.maxGrid(spec) : this.env.wasmMeta[spec.id].GMAX;
    const G = Math.max(16, Math.min(max, ui.gridSize?.[backend] ?? base.G));   // the piece's own choice, if any
    return { G, R: (base.R * G) / base.G, max };
  }
  /** Common setup; the subclass then starts its engine. */
  setup(ui, mic) {
    const spec = this.spec, { G, R, max } = this.gridFor(ui, this.backend);
    this.ui = ui; this.maxG = max;
    this.grid = buildGrid(spec, G, R, { shape: ui.shape });
    this.fs = ui.simRate;                                  // simulation rate; the output is resampled to the sound card's
    this.K = spec.steps(ui, this.fs, R);
    this.P = spec.setParams(ui, this.fs, this.K, R);
    this.mic = mic;
    Object.assign(this.ex, makeExcitation(), { frad: ENGINE.fingerRadius * R, mk: this.micCell() });
    this.pedal ??= ui.pedal;
    const rod = this.rodAt();
    if (rod) this.ex.act = { z: rod.T, v: 0, T: rod.T, w: rod.w };
    Object.assign(this, { engine: 'grid', modal: null, modes: spec.modal ? 'computing modes…' : '' });
  }
  hitFor(u, vel) {
    const s = this.spec, ui = this.ui, [x, y] = this.gridPos(u), R = this.grid.R, soft = 1 - ui.hard;
    const [w0, w1] = s.hit.width, [d0, d1] = s.hit.seconds;
    return { x, y, w: (w0 + w1 * soft) * R, amp: s.hit.amp * vel, durS: Math.max(3, Math.round(this.fs * (d0 + d1 * soft))) };
  }
  /** Solve for the instrument's modes (cached), then hand them to whichever engine plays. */
  async loadModes(cfg) {
    try {
      const solver = await this.env.solver();
      const { modes, ops, airy } = await solver.get(this.spec, this.grid, this.K);
      if (cfg !== this.cfg) return;
      await this.useModes(modes, ops, airy, cfg);
      this.modes = `${modes.count.toLocaleString()} modes`;
    } catch (e) {
      console.warn('modes unavailable', e);
      this.modes = 'modes unavailable, grid only';
    }
    if (cfg === this.cfg) this.env.changed(this);
  }
  status(gpuNote) {
    const g = this.grid, crash = this.spec.coupling && this.modes === 'computing modes…' ? ' The crash (wash) starts once the modes are ready.' : '';
    return `${this.name ?? this.spec.name} on the ${this.where()}: ${g.G}×${g.G} grid, ${g.ix.length.toLocaleString()} cells, ` +
      `${(this.fs * this.K).toLocaleString()} steps a second` + (this.modes ? `; ${this.modes} for clean ringing (the grid plays crashes and the finger).` : '.') + crash + gpuNote;
  }
  gridLabel() { return `${this.grid.G}×${this.grid.G} · ${this.grid.ix.length.toLocaleString()} cells`; }
}

/**
 * What every GPU voice shares: where it runs, and the clock of what it has produced (produced: sound-card
 * samples sent so far, null until the first batch or after sleeping).
 */
const GpuTimed = (Base) => class extends Base {
  backend = 'gpu';
  where() { const g = this.env.gpu; return `GPU (${g.name}${g.software ? ', software mode, will be slow' : ''})`; }
  /** Sim samples from now until audio time at (1: as soon as possible). */
  delayFor(at) {
    // from what it has produced, or (asleep, or before its first batch) from now: its next batch starts there
    // (asleep: what it produced before it slept is stale, and an event is lowered before queue() wakes it)
    const rate = this.env.audio.sampleRate, now = this.env.audio.now;
    const from = (this.asleep ? null : this.produced) ?? (now != null ? now * rate : null);
    if (at == null || from == null) return 1;
    return Math.max(1, Math.round(((at * rate - from) * this.fs) / rate));
  }
  wake() { if (this.asleep) { this.asleep = false; this.produced = null; } this.quiet = 0; }
};

/** Grid on the GPU, modes on the page; both post their samples to a ring voice in the worklet. */
class GpuVoice extends GpuTimed(GridVoice) {
  async configure(ui, { mic }) {
    const cfg = ++this.cfg, gpu = this.env.gpu;
    this.busy = true;
    this.setup(ui, mic);
    Object.assign(this, { draining: false, lastVis: null, schedMem: {}, rs: null, produced: null, frames: 0 });
    const kernel = await gpu.addVoice(this.spec, this.grid);   // part of the kit: one dispatch for every GPU voice
    if (cfg !== this.cfg) { gpu.release(kernel); return false; }
    gpu.release(this.kernel); this.kernel = kernel;
    if (this.spec.coupling?.kind === 'stretch' && !this.spec.modal) gpu.setAiry(airyModes(null, this.grid, 0, 'stretch'), this.kernel);
    this.env.audio.post({ t: 'voice', id: this.id, kind: 'ring', pickup: pickupOf(this.spec) }); this.postMix();   // the worklet applies it
    this.wake();
    if (cfg !== this.cfg) return false;
    this.busy = false;
    this.modesDone = this.spec.modal ? this.loadModes(cfg) : null;   // the session can wait for them (headless)
    return true;
  }
  async useModes(modes, ops, airy) {
    const m = new ModalEngine(await this.env.instance(), this.spec);
    m.setModes(modes, this.grid, ops, airy); m.setParams(this.P, this.K, this.fs); m.setMic(this.ex.mk);
    this.env.gpu.setAiry(airy, this.kernel);
    this.modal = m;
  }
  update(ui) {
    const K = this.spec.steps(ui, this.fs, this.grid.R);
    if (K !== this.K && !this.busy) {
      // the step length changes: retime the modes and (queued between batches) the GPU grid, keeping the motion
      this.modal?.retime(K / this.K); this.env.gpu.retime(K / this.K, this.kernel);
    }
    const stepsChanged = K !== this.K, prev = this.P;
    this.ui = ui; this.K = K;
    this.P = this.spec.setParams(ui, this.fs, this.K, this.grid.R);
    rampTo(this.ex, this.spec, this.P, prev, this.fs, stepsChanged);   // the ramped parameters glide there
    this.modal?.setParams(this.P, this.K, this.fs);
    this.wake();
  }
  strike(u, vel, at) { this.wake(); addHit(this.ex, this.hitFor(u, vel), this.ex.samp + this.delayFor(at)); }
  /** Something is still driving the plate: a hit, the finger, the rod on its way. */
  pushing() {
    const a = this.ex.act;
    return this.ex.hits.length > 0 || this.ex.finger || this.ex.rub > 1e-3 || Math.abs(a.z - a.T) > 1e-6 || Math.abs(a.v) > 1e-6;
  }
  /** After a batch's samples: count silence, and sleep once there has been enough. */
  listen(s) {
    this.quiet = quietAfter(this.quiet, peakOf(s), s.length / this.fs, this.pushing());
    if (this.quiet > SLEEP_AFTER && !this.asleep) { this.asleep = true; this.send({ t: 'idle' }); this.surface = { u: new Float32Array(this.grid.NN), e: new Float32Array(this.grid.NN) }; }
  }
  setFinger(on, u, rub = 0) {
    this.wake();
    this.finger = on ? u : null;
    this.ex.finger = on; this.ex.fpos = on ? this.gridPos(u) : this.ex.fpos; if (rub) this.ex.rub = Math.max(this.ex.rub, rub);
  }
  setMic(u) { this.mic = u; this.ex.mk = this.micCell(); this.modal?.setMic(this.ex.mk); }
  setRod(T, w) { this.wake(); Object.assign(this.ex.act, { T, w }); }
  clear() { this.env.gpu.clear(this.kernel); this.modal?.reset(); }
  drop() { super.drop(); this.cfg++; this.env.gpu?.release(this.kernel); }

  /**
   * Keep this voice clock.ahead seconds ahead of the audio clock. produced counts output samples (the sound card's
   * rate); k is in simulation samples. Without audio yet, a frame's worth to keep the picture moving.
   */
  tick(clock) {
    if (this.busy || this.asleep) return;
    const out = clock.rate, send = clock.running;
    let k;
    if (send) {
      const t = clock.now * out;
      if (this.produced == null || this.produced < t) this.produced = t;
      k = Math.min(clock.maxBatch, Math.round(((t + clock.ahead * out - this.produced) * this.fs) / out));
    } else k = Math.round(this.fs / 60);
    if (k > 0) (this.engine === 'modal' ? this.playModes : this.playGrid).call(this, k, send, clock);
  }
  /** The simulation's samples, as they are, to the worklet (which does the rest: src/cpu/worklet.js RingVoice). */
  sendSamples(s) { this.send({ t: 'samples', s: s.slice(), fs: this.fs }); }   // a copy: those are views of reused buffers
  /** Modes sounding: run them here; hand over to the GPU grid when needed. */
  playModes(k, send, clock) {
    const m = this.modal;
    if (!m?.ready || needsGrid(this.spec, this.P, this.ex, k)) {
      if (m?.ready) this.env.gpu.writeState(m.toGrid(), this.kernel);
      this.engine = 'grid'; this.gridSince = this.ex.samp;
      return this.playGrid(k, send, clock);
    }
    const t0 = performance.now();
    const s = m.run(k, this.ex);
    advance(this.ex, k, this.fs);
    if (send) { this.sendSamples(s); this.produced += (k * clock.rate) / this.fs; }
    this.listen(s);   // after sending: a batch that puts the voice to sleep idles the ring after its samples, not before
    if (++this.frames % 3 === 0) this.surface = m.field(Math.exp(-0.05 / ENGINE.glowTime));
    this.env.load(this, (performance.now() - t0) / ((k / this.fs) * 1000), null);
  }
  /** A read-back state's previous step, retimed if the step count has changed since it was simulated. */
  prevAtK(v) { return v.K === this.K ? v.prev : retime(v.u, v.prev, this.K / v.K); }
  /** Grid sounding. Once the crash has faded, stop submitting, let the GPU finish, and hand its state to the modes. */
  playGrid(k, send, clock) {
    const gpu = this.env.gpu, K = this.kernel;
    if (this.draining) {
      if (K.inFlight || !this.lastVis) return;
      const v = this.lastVis;
      this.modal.fromGrid(v.u, this.prevAtK(v)); this.modal.setGlow(v.e);
      this.engine = 'modal'; this.draining = false;
      return this.playModes(k, send, clock);
    }
    const Kd = this.K;
    // instruments that know when parts of the GPU work don't matter (the hi-hat) say so per batch
    const P = this.spec.schedule ? { ...this.P, ...this.spec.schedule(this.P, this.grid, this.ex, this.lastVis, this.fs, this.schedMem) } : this.P;
    const sent = gpu.dispatch(K, k, { ex: this.ex, P, K: this.K, fs: this.fs }, {
      samples: (s) => { if (send) this.sendSamples(s); this.listen(s); },
      vis: (v) => {
        v.K = Kd;                      // the step count this state was simulated with
        this.surface = v; this.lastVis = v;
        if (this.modal?.ready && this.engine === 'grid' && !this.draining &&
            canUseModes(this.spec, this.P, this.grid, this.ex, v.u, this.prevAtK(v), (this.ex.samp - (this.gridSince ?? 0)) / this.fs, 128, this.modal.ctx)) this.draining = true;
      },
      timing: (wallMs, gpuMs, audioMs) => this.env.load(this, wallMs / audioMs, gpuMs != null ? gpuMs / audioMs : null),
    });
    if (sent && send) this.produced += (k * clock.rate) / this.fs;
  }
}

/** Grid and modes in the audio worklet. */
class CpuVoice extends GridVoice {
  backend = 'cpu';
  async configure(ui, { mic }) {
    const cfg = ++this.cfg;
    this.busy = true;
    this.setup(ui, mic);
    const { G, R } = this.grid;
    this.simulate('grid', { inst: this.spec.id, G, R, ui: { shape: ui.shape }, K: this.K, fs: this.fs,
      frad: this.ex.frad, mk: this.ex.mk, cfg, act: this.spec.rodTarget ? this.ex.act : null });
    this.postMix();
    this.send({ t: 'params', P: this.P, K: this.K });
    this.busy = false;
    this.modesDone = this.spec.modal ? this.loadModes(cfg) : null;   // the session can wait for them (headless)
    return true;
  }
  async useModes(modes, ops, airy, cfg) { this.send({ t: 'modes', cfg, modes, ops, airy }); }
  where() { return `CPU (${this.thread()})`; }
  update(ui) {
    this.ui = ui;
    this.K = this.spec.steps(ui, this.fs, this.grid.R);
    this.P = this.spec.setParams(ui, this.fs, this.K, this.grid.R);
    this.send({ t: 'params', P: this.P, K: this.K });
  }
  strike(u, vel, at) { this.send({ t: 'hit', h: this.hitFor(u, vel), at }); }
  setFinger(on, u, rub = 0) {
    this.finger = on ? u : null;
    if (on) this.fpos = this.gridPos(u);
    this.send({ t: 'finger', on, pos: this.fpos ?? [0, 0], rub });
  }
  setMic(u) { this.mic = u; this.ex.mk = this.micCell(); this.send({ t: 'mic', mk: this.ex.mk }); }
  setRod(T, w) { this.send({ t: 'act', act: { T, w } }); }
  clear() { this.send({ t: 'clear' }); }
  onWorklet(d) {
    if (d.t !== 'vis') return;
    this.engine = d.engine; this.env.load(this, d.load, null);
    if (d.asleep) { if (!this.surface?.asleep) this.surface = { asleep: true, u: new Float32Array(this.grid.NN), e: new Float32Array(this.grid.NN) }; }
    else this.surface = d;
  }
}

/**
 * The two-head drums (the kick and the toms, src/kick): their modal engine runs on the CPU whichever engine is
 * chosen; the page draws the batter.
 */
class KickVoice extends Voice {
  backend = 'cpu';
  async configure(ui, { mic }) {
    const cfg = ++this.cfg, spec = this.spec, { G, R } = spec.grid.cpu;
    this.ui = ui; this.K = 1; this.fs = ui.simRate; this.maxG = G;
    this.grid = buildGrid(spec, G, R, { shape: 'round' });
    this.mic = mic; this.engine = 'modes';
    Object.assign(this.ex, makeExcitation(), { mk: this.micCell() });
    this.sendModel(true);
    this.busy = false;
    return cfg === this.cfg;
  }
  /** Build the kick model for the current controls and send it to the worklet (which keeps the motion). */
  sendModel(first = false) {
    const spec = this.spec, ui = this.ui, model = spec.build(ui, this.fs), display = spec.display(model, this.grid);
    this.model = model; this.tones = spec.tones(model);
    const { kept, cav, P, ...plain } = model;                 // what the engine needs
    const dmax = 2e-3;                                        // draw 2 mm of head motion as full scale
    const mic = this.micName();
    const setup = { model: plain, beater: spec.beater(ui.hard), gain: spec.outGain[mic],
      display: { idx: display.idx, basis: display.basis, ix: this.grid.ix, scale: 1 / (30 * dmax) }, NN: this.grid.NN };
    if (first) {
      this.simulate('kick', setup); this.postMix();
      this.send({ t: 'mic', mic, gain: spec.outGain[mic], outside: this.outside() });
    } else this.send({ t: 'model', ...setup });
    this.modes = `${model.M.toLocaleString()} modes`;
  }
  update(ui) {
    this.ui = ui;
    this.soon(() => { this.sendModel(); this.env.changed(this); });   // rebuilding the model takes a moment: once the slider settles
  }
  /** Controls that need no new model. */
  setBeater(ui) { this.ui = ui; this.send({ t: 'beater', beater: this.spec.beater(ui.hard) }); }
  setKickMic(ui) { this.ui = ui; const mic = this.micName(); this.send({ t: 'mic', mic, gain: this.spec.outGain[mic], outside: this.outside() }); }
  /** Which mic: the kick's choice, or the instrument's own. */
  micName() { return this.ui.kmic ?? this.spec.mic ?? 'inside'; }
  /** The outside channel's mix: the front mic (far) or the close one. */
  outside() { return this.micName() === 'top' ? { front: 0, top: 1 } : { front: 1, top: 0 }; }
  /**
   * Where a stroke at u (instrument units) lands: the modes' weights for its distance from the centre (the drum is
   * round, so that is all the sound depends on), and the angle the picture turns by.
   */
  landing(u) {
    this.turn = Math.atan2(u[1], u[0]);
    return { kin: strikeWeights(this.model, hypot(u[0], u[1])).slice(), top: micWeights(this.model, this.turn)?.slice() };
  }
  strike(u, vel, at) { this.send({ t: 'stroke', v: this.spec.speed(vel), hold: 0, at, ...this.landing(u) }); }
  /** A buried stroke: the foot keeps the beater on the head while the finger is down. */
  setFinger(on, u, rub = 0) {
    this.finger = on ? u : null;
    if (on && !rub) this.send({ t: 'stroke', v: this.spec.speed(0.8), hold: this.spec.hold, ...this.landing(u) });
    else if (!on) this.send({ t: 'release' });
  }
  setMic() {}
  clear() { this.send({ t: 'clear' }); }
  onWorklet(d) {
    if (d.t !== 'vis') return;
    this.env.load(this, d.load, null);
    if (!d.asleep) this.surface = turned(this.grid, d, this.turn);
  }
  pitch() {
    const t = this.tones ?? {};
    if (this.spec.verb === 'hit') return { hz: t.boom ? `${Math.round(t.boom)} Hz` : '—', text: 'fundamental, heads and air together' };
    return { hz: t.boom ? `${Math.round(t.boom)} Hz` : '—', text: t.punch ? `boom · punch near ${Math.round(t.punch)} Hz (air in the shell)` : 'boom' };
  }
  status() {
    const tom = this.spec.verb === 'hit';
    return `${this.name ?? this.spec.name} on the CPU (${this.thread()}): both heads, the air in the shell and the room as ${this.modes}, ` +
      `${this.fs.toLocaleString()} steps a second. ${tom ? 'Click to hit; the finger presses the stick into the head.' : 'Click or press space to kick; the finger buries the beater.'}`;
  }
  gridLabel() { return 'drawing only'; }
}

/**
 * What the modal voices on the GPU share (the two-head drums, the strings): a kernel in the kit's one dispatch,
 * run batch by batch ahead of the audio clock; the voice's events (each at its simulation sample) lowered into
 * table writes and kernel events within a batch; the raw samples posted to a ring voice in the worklet (which
 * runs the gain, amp and rate conversion); sleep when silent. A voice gives:
 *
 *   lower(e, off)    an event at offset off in the batch: { writes: [{ name, data, at }], events: [{ name, at, args }] }
 *   touches(e)       the next tables it writes (a second event writing one of them waits for the next batch)
 *   cost(e)          how many kernel events it takes (a batch has EV_MAX)
 *   between()        with nothing in flight: anything that must wait for that (a new model, a clear)
 *   holding()        don't run now (something is waiting for between())
 *   how()            the batch's other parameters, for its kind's params()
 *   output(s, n)     the samples to post, from the kernel's tapes
 *   loudness()       about the most the worklet turns those up (for telling silence)
 *   onVis(v), slept(), snapshot() / restore(x) (state lower() moves on, put back if the batch is refused)
 */
const GpuModal = (Base) => class extends GpuTimed(Base) {
  /** After the kernel is loaded: start counting. */
  begin() { Object.assign(this, { events: [], samp: 0, produced: null, asleep: false, quiet: 0, frames: 0 }); }
  thread() { return this.where(); }
  queue(e) { this.wake(); this.events.push({ ...e, seq: (this.seqN = (this.seqN ?? 0) + 1) }); }
  drop() { super.drop(); this.cfg++; this.env.gpu?.release(this.kernel); }
  pushing() { return this.events.length > 0; }
  touches() { return []; }
  cost() { return 1; }
  between() {}
  holding() { return false; }
  how() { return null; }
  loudness() { return 1; }
  snapshot() { return null; }
  restore() {}
  slept() {}
  listen(s) {
    this.quiet = quietAfter(this.quiet, peakOf(s) * this.loudness(), s.length / this.fs, this.pushing());
    if (this.quiet > SLEEP_AFTER && !this.asleep) { this.asleep = true; this.send({ t: 'idle' }); this.slept(); }
  }
  sendSamples(x) { this.send({ t: 'samples', s: x.slice(), fs: this.fs }); }   // a copy: a view of the read-back
  tick(clock) {
    if (this.busy || !this.kernel?.st) return;
    const gpu = this.env.gpu, K = this.kernel;
    if (K.inFlight === 0) this.between();
    if (this.asleep || this.holding()) return;
    const out = clock.rate, send = clock.running;
    let k;
    if (send) {
      const t = clock.now * out;
      if (this.produced == null || this.produced < t) this.produced = t;
      k = Math.min(clock.maxBatch, Math.round(((t + clock.ahead * out - this.produced) * this.fs) / out));
    } else k = Math.round(this.fs / 60);
    if (k <= 0) return;
    // the events in this batch, in order; it ends before one that would write tables another has, or overflow
    this.events.sort((a, b) => a.at - b.at || a.seq - b.seq);
    const used = [], touched = new Set();
    let count = 0;
    for (const e of this.events) {
      const off = Math.max(0, e.at - this.samp);
      if (off >= k) break;
      const t = this.touches(e), n = this.cost(e);
      if (t.some((x) => touched.has(x)) || count + n > EV_MAX) { k = Math.max(1, off); break; }
      t.forEach((x) => touched.add(x)); count += n; used.push(e);
    }
    const keep = this.snapshot(), n = k;
    const lowered = used.filter((e) => Math.max(0, e.at - this.samp) < k).map((e) => this.lower(e, Math.max(0, e.at - this.samp)));
    for (const l of lowered) for (const w of l.writes) gpu.writeModal(K, w.name, w.data, w.at ?? 0);
    const sent = gpu.dispatchModal(K, n, lowered.flatMap((l) => l.events), this.how(), {
      samples: (s) => { const x = this.output(s, n); if (send) this.sendSamples(x); this.listen(x); },
      vis: (v) => this.onVis(v),
      timing: (wallMs, gpuMs, audioMs) => this.env.load(this, wallMs / audioMs, gpuMs != null ? gpuMs / audioMs : null),
    });
    if (!sent) { this.restore(keep); return; }   // as it was: the events go out again next time
    const gone = new Set(used.filter((e) => Math.max(0, e.at - this.samp) < k));
    this.events = this.events.filter((e) => !gone.has(e));
    this.samp += n;
    if (send) this.produced += (n * clock.rate) / this.fs;
  }
};

/**
 * The two-head drums on the GPU: the same model as KickVoice runs in a modal kernel (src/kick/wgsl.js). Strokes
 * land at their sample (their landing written into the next tables first); a new tuning waits for the GPU to
 * finish what it has, then carries the motion across.
 */
class GpuKickVoice extends GpuModal(KickVoice) {
  async configure(ui, { mic }) {
    const cfg = ++this.cfg, spec = this.spec, gpu = this.env.gpu, { G, R } = spec.grid.cpu;
    this.busy = true;
    this.ui = ui; this.K = 1; this.fs = ui.simRate; this.maxG = G;
    this.grid = buildGrid(spec, G, R, { shape: 'round' });
    this.mic = mic; this.engine = 'modes';
    Object.assign(this.ex, makeExcitation(), { mk: this.micCell() });
    const kernel = await gpu.addModalVoice(this.name ?? spec.name);   // part of the kit: one dispatch for every GPU voice
    if (cfg !== this.cfg) { gpu.release(kernel); return false; }
    gpu.release(this.kernel); this.kernel = kernel;
    this.setModel(spec.build(ui, this.fs), null);
    this.beater = spec.beater(ui.hard); this.gain = spec.outGain[this.micName()];
    this.begin();
    Object.assign(this, { lastState: null, pendingModel: null });
    this.glow = new Float32Array(this.grid.NN);
    this.env.audio.post({ t: 'voice', id: this.id, kind: 'ring', gain: this.gain }); this.postMix();
    this.busy = false;
    return cfg === this.cfg;
  }
  /** Load a model into the kernel: at rest, or keeping the motion from the last state read back. */
  setModel(model, from) {
    const lay = kickLayout(model);
    const st = from ? kickMoveState(this.model, this.lay, from, model, lay) : kickRestState(lay);
    this.env.gpu.loadModal(this.kernel, model, st);
    this.model = model; this.lay = lay; this.tones = this.spec.tones(model);
    this.display = this.spec.display(model, this.grid);
    this.modes = `${model.M.toLocaleString()} modes`;
    this.lastState = st;
  }
  update(ui) {
    this.ui = ui;
    this.soon(() => { this.pendingModel = this.spec.build(this.ui, this.fs); this.wake(); this.env.changed(this); });
  }
  setBeater(ui) { this.ui = ui; this.beater = this.spec.beater(ui.hard); }
  setKickMic(ui) { this.ui = ui; this.gain = this.spec.outGain[this.micName()]; this.send({ t: 'gain', g: this.gain }); }
  strike(u, vel, at) { this.queue({ at: this.samp + this.delayFor(at), kind: 'stroke', sV: this.spec.speed(vel), sHold: 0, ...this.landing(u) }); }
  setFinger(on, u, rub = 0) {
    this.finger = on ? u : null;
    if (on && !rub) this.queue({ at: this.samp + 1, kind: 'stroke', sV: this.spec.speed(0.8), sHold: this.spec.hold, ...this.landing(u) });
    else if (!on) this.queue({ at: this.samp + 1, kind: 'release' });
  }
  clear() { this.pendingClear = true; }
  pushing() { return this.events.length > 0 || (this.lastState && (this.lastState[KS.Fc] > 0 || this.lastState[KS.hold] > 0)); }
  /** A stroke: where it lands (into the next tables, which the stroke switches to), then the stroke. */
  lower(e, off) {
    if (e.kind === 'release') return { writes: [], events: [{ name: 'release', at: off }] };
    const M = this.model.M, writes = [];
    const land = e.kin?.length === M;
    if (land) writes.push({ name: 'okinN', data: e.kin });
    if (land && e.top?.length === M) writes.push({ name: 'otopN', data: e.top });   // the close mic, turned with the stroke
    return { writes, events: [{ name: 'stroke', at: off, args: { sV: e.sV, sHold: e.sHold, land: land ? 1 : 0 } }] };
  }
  touches(e) { return e.kind === 'stroke' ? ['landing'] : []; }
  // between batches only: a new tuning (keeping the motion) or a cleared drum
  between() {
    if (this.pendingModel) { this.setModel(this.pendingModel, this.lastState); this.pendingModel = null; this.env.changed(this); }
    if (this.pendingClear) { this.setModel(this.model, null); this.pendingClear = false; }
  }
  holding() { return !!(this.pendingModel || this.pendingClear); }
  how() { return { beater: this.beater, outside: this.outside() }; }
  output(s, n) { return this.micName() === 'inside' ? s.subarray(0, n) : s.subarray(n, 2 * n); }
  loudness() { return this.gain; }
  onVis(v) { this.lastState = v; if (++this.frames % 2 === 0) this.surface = this.field(v); }
  slept() { this.surface = { u: new Float32Array(this.grid.NN), e: new Float32Array(this.grid.NN) }; }
  /** The batter for drawing, from its low modes (as the CPU engine draws it). */
  field(v) {
    const D = this.display, u = v.subarray(this.lay.off.ou, this.lay.off.ou + this.model.M), NN = this.grid.NN, ix = this.grid.ix;
    const disp = new Float32Array(NN), dec = Math.exp(-0.033 / ENGINE.glowTime), scale = 1 / (30 * 2e-3);
    for (let q = 0; q < D.idx.length; q++) {
      const a = u[D.idx[q]]; if (a === 0) continue;
      for (let m = 0, o = q * ix.length; m < ix.length; m++) disp[ix[m]] += a * D.basis[o + m];
    }
    for (let m = 0; m < ix.length; m++) { const c = ix[m]; disp[c] *= scale; this.glow[c] = Math.max(Math.abs(disp[c]), this.glow[c] * dec); }
    return turned(this.grid, { u: disp, e: this.glow.slice() }, this.turn);
  }
  status() {
    const tom = this.spec.verb === 'hit';
    return `${this.name ?? this.spec.name} on the ${this.where()}: both heads, the air in the shell and the room as ${this.modes}, ` +
      `${this.fs.toLocaleString()} steps a second. ${tom ? 'Click to hit; the finger presses the stick into the head.' : 'Click or press space to kick; the finger buries the beater.'}`;
  }
}


/**
 * A string instrument (bass, guitar), on either engine: notes become what a player's hands do. A note picks a
 * string and fret near where the fretting hand is (spec.place), frees the string (its damping to what the plucking
 * style holds), stops it at the fret and plucks it; letting the note go damps it (the finger lifts). A chord: a
 * shape (a fret per string, or none), strummed down (low to high) or up, the strings a few milliseconds apart.
 * Drawn as its strings.
 */
class StringBase extends Voice {
  engine = 'modes';
  strings = null;
  start(ui) {
    const n = this.spec.open.length;
    this.ui = ui; this.fs = ui.simRate; this.held = new Map(); this.playing = new Array(n).fill(null);
    this.fretNow = new Array(n).fill(0); this.stack = Array.from({ length: n }, () => []); this.bent = new Array(n).fill(0);
    this.hand ??= 3; this.lastS ??= -1; this.notePlayed ??= null; this.chordOn = null; this.bendNow = { semis: 0, vib: 0 };
  }
  gesture(e) {
    if (e.gesture === 'note') return e.on ? this.noteOn(e) : this.noteOff(e);
    if (e.gesture === 'chord') return e.on ? this.chordStrum(e) : this.chordOff(e);
    if (e.gesture === 'bend') return this.bendTo(e);
  }
  /** Stop string s at a fret and pluck it (how), or (how null) just move the fretting finger there. */
  play(at, s, fret, how, hold, later = 0) {
    this.fretNow[s] = fret;
    if (this.bent[s] !== this.bendNow.semis + 1e3 * this.bendNow.vib) this.bendString(at, s);
    this.sendNote(at, s, fret, how, hold, later);
  }
  /** Legato on string s from its fret to another: a slide (a fret at a time) or a hammer-on / pull-off. */
  legatoTo(at, s, fret, slide) {
    const from = this.fretNow[s];
    if (fret === from) return;
    if (slide) {
      const dur = 0.03 + 0.015 * Math.abs(fret - from);
      for (const st of slideSteps(from, fret, dur)) this.play(at, s, st.fret, null, null, st.t);
    } else this.play(at, s, fret, fret < from ? this.spec.pullHow(this.ui, s, fret) : null, null);
  }
  noteOn({ pitch, vel = 0.8, at, s, fret, slide = false }) {
    const spec = this.spec;
    // a note while another is held on the last string played: legato on it, if it is within reach there
    const leg = this.lastS >= 0 && this.playing[this.lastS] != null ? this.lastS : -1;
    const p = s != null ? { s, fret } : spec.place(pitch, this.hand, this.lastS, this.playing, leg);
    if (!p) return;
    if (p.fret > 0) this.hand = p.fret;
    const key = pitch ?? spec.open[p.s] + p.fret;
    this.lastS = p.s; this.notePlayed = spec.open[p.s] + p.fret;
    this.held.set(key, p);
    if (this.playing[p.s] != null && (p.s === leg || slide)) {
      this.legatoTo(at, p.s, p.fret, slide || spec.legato(this.ui) === 'slide');
    } else {
      this.stack[p.s] = [];
      this.play(at, p.s, p.fret, spec.pluckHow(this.ui, p.s, p.fret, vel), spec.holdDamp(this.ui));
    }
    this.stack[p.s].push(key); this.playing[p.s] = key;
    this.env.changed(this);
  }
  noteOff({ pitch, at }) {
    const p = this.held.get(pitch); if (!p) return;
    this.held.delete(pitch);
    const st = this.stack[p.s], top = st.at(-1) === pitch;
    this.stack[p.s] = st.filter((k) => k !== pitch);
    if (!top || this.playing[p.s] !== pitch) return;   // not the sounding note: nothing to do
    const back = this.stack[p.s].at(-1);
    if (back != null) {   // a note still held under it on the string: back to it (a pull-off, or a slide back)
      const q = this.held.get(back);
      this.legatoTo(at, p.s, q.fret, this.spec.legato(this.ui) === 'slide');
      this.playing[p.s] = back; this.notePlayed = this.spec.open[p.s] + q.fret;
      this.env.changed(this);
      return;
    }
    this.playing[p.s] = null;
    this.sendOff(at, p.s, this.spec.releaseDamp(p.fret));
  }
  /** Bend the strings being played (or the last one) by semis semitones, with vibrato vib semitones deep. */
  bendTo({ semis = 0, vib = 0, at }) {
    this.bendNow = { semis, vib };
    const strings = this.playing.map((k, s) => (k != null ? s : -1)).filter((s) => s >= 0);
    for (const s of strings.length ? strings : this.lastS >= 0 ? [this.lastS] : []) this.bendString(at, s);
  }
  bendString(at, s) { this.bent[s] = this.bendNow.semis + 1e3 * this.bendNow.vib; this.sendBend(at, s, this.bendNow.semis, this.bendNow.vib); }
  /** A chord: frets per string (null: not played, damped), strummed over `spread` seconds, down or up. */
  chordStrum({ frets, vel = 0.85, at, up = false, name }) {
    const spec = this.spec, n = frets.length, order = [...Array(n).keys()];
    if (up) order.reverse();
    const played = order.filter((s) => frets[s] != null), spread = 0.004 + 0.012 * (1 - vel);   // seconds between strings
    const t0 = at ?? null;
    // strings not in the chord are damped by the fretting hand (as a player mutes them)
    for (let s = 0; s < n; s++) if (frets[s] == null && this.playing[s] != null) { this.sendOff(t0, s, 40); this.playing[s] = null; }
    played.forEach((s, k) => {
      const key = `chord:${s}`;
      this.held.set(key, { s, fret: frets[s] }); this.playing[s] = key; this.stack[s] = [key];
      this.play(t0, s, frets[s], spec.pluckHow(this.ui, s, frets[s], vel * (0.92 + 0.08 * this.rand())), spec.holdDamp(this.ui), k * spread);
    });
    this.chordOn = { frets, name }; this.notePlayed = spec.open[played[0]] + frets[played[0]];
    this.hand = Math.max(...played.map((s) => frets[s])) || this.hand;
    this.env.changed(this);
  }
  chordOff({ at }) {
    if (!this.chordOn) return;
    this.chordOn.frets.forEach((f, s) => {
      const key = `chord:${s}`;
      if (f == null || this.playing[s] !== key) return;
      this.held.delete(key); this.playing[s] = null; this.stack[s] = [];
      this.sendOff(at, s, this.spec.releaseDamp(f));
    });
    this.chordOn = null;
  }
  setMic() {}
  setFinger() {}
  strike() {}
  pitch() {
    const n = this.notePlayed, names = this.spec.stringNames;
    if (n == null) return { hz: '—', text: 'play a note' };
    if (this.chordOn?.name) return { hz: this.chordOn.name, text: `chord, ${this.chordOn.frets.map((f) => f ?? 'x').join(' ')}` };
    return { hz: `${this.spec.hz(n).toFixed(1)} Hz`, text: `${this.spec.noteName(n)}, ${names[this.lastS]} string` };
  }
  gridLabel() { return `${this.spec.open.length} strings`; }
  describe(where) {
    const n = this.spec.open.length, guitar = this.spec.id === 'guitar';
    return `${this.name ?? this.spec.name} on the ${where}: ${n} strings, both ways they swing, as ${this.modes}, ${this.fs.toLocaleString()} steps a second, ` +
      `through two pickups and an amp. Click a string at a fret to play it; ${guitar ? 'keys 1 to 0 strum chords (shift: an upstroke)' : 'keys Z to / play a riff'}; ` +
      `MIDI notes on ${guitar ? 'channel 2' : 'any channel but 2 and 10'}.`;
  }
}

class StringVoice extends StringBase {
  backend = 'cpu';
  async configure(ui) {
    const cfg = ++this.cfg, spec = this.spec;
    this.start(ui);
    this.modes = `${stringModel(spec.def, this.fs).M.toLocaleString()} modes`;
    this.simulate('strings', { inst: spec.id, fs: this.fs, tables: spec.tables(ui), amp: spec.amp(ui), gain: spec.outGain });
    this.postMix();
    this.busy = false;
    return cfg === this.cfg;
  }
  /** (later: a delay in seconds past `at`, for a strum played now; how null: no pluck; hold null: damping as it is) */
  sendNote(at, s, fret, how, hold, later = 0) { this.send({ t: 'note', at, later, s, fret, how, hold }); }
  sendBend(at, s, semis, vib) { this.send({ t: 'bend', at, s, semis, vib }); }
  sendOff(at, s, damp) { this.send({ t: 'off', at, s, damp }); }
  setStrings(ui) { this.ui = ui; this.send({ t: 'strings', tables: this.spec.tables(ui) }); }
  setAmp(ui) { this.ui = ui; this.send({ t: 'amp', amp: this.spec.amp(ui) }); }
  update(ui) { this.ui = ui; }
  clear() { this.send({ t: 'clear' }); }
  onWorklet(d) {
    if (d.t !== 'vis') return;
    this.env.load(this, d.load, null);
    if (!d.asleep) this.strings = d.strings;
  }
  status() { return this.describe(`CPU (${this.thread()})`); }
}

/**
 * A string instrument on the GPU: its kernel (src/strings/wgsl.js) in the kit's dispatch, batch by batch like the
 * kick's. Each batch carries its events; their tables go into the kernel's next arrays just before it (in queue
 * order), so a batch ends before a second change to the same string's tables, or past EV_MAX events.
 */
class GpuStringVoice extends GpuModal(StringBase) {
  async configure(ui) {
    const cfg = ++this.cfg, spec = this.spec, gpu = this.env.gpu;
    this.busy = true;
    this.start(ui);
    const model = stringModel(spec.def, this.fs, undefined, spec.tables(ui));
    const kernel = await gpu.addModalVoice(this.name ?? spec.name, gpu.kit, kindFor(model));
    if (cfg !== this.cfg) { gpu.release(kernel); return false; }
    gpu.release(this.kernel); this.kernel = kernel;
    this.model = model;
    this.lay = gpu.loadModal(kernel, model, stringRestState(stringLayout(model)));
    this.modes = `${model.M.toLocaleString()} modes`;
    const amp = { kind: spec.ampKind, ...spec.amp(ui) };
    this.loud = ampGain(spec.ampKind, amp) * spec.outGain;   // for telling silence before the amp
    this.begin();
    this.env.audio.post({ t: 'voice', id: this.id, kind: 'ring', amp, gain: spec.outGain }); this.postMix();   // the worklet runs the amp
    this.busy = false;
    return cfg === this.cfg;
  }
  sendNote(at, s, fret, how, hold, later = 0) { this.queue({ at: this.samp + this.delayFor(at) + Math.round(later * this.fs), kind: 'note', s, fret, how, hold }); }
  sendOff(at, s, damp) { this.queue({ at: this.samp + this.delayFor(at), kind: 'off', s, damp }); }
  sendBend(at, s, semis, vib) { this.queue({ at: this.samp + this.delayFor(at), kind: 'bend', s, semis, vib }); }
  setStrings(ui) { this.ui = ui; this.queue({ at: this.samp + 1, kind: 'strings', tables: this.spec.tables(ui) }); }
  setAmp(ui) {
    this.ui = ui; const amp = this.spec.amp(ui);
    this.loud = ampGain(this.spec.ampKind, amp) * this.spec.outGain; this.send({ t: 'amp', amp });
  }
  update(ui) { this.ui = ui; }
  clear() { this.pendingClear = true; }
  /** One of the voice's events as the kernel's: its table writes and events, at offset off in the batch. */
  lower(e, off) {
    const m = this.model, out = { writes: [], events: [] }, add = (x) => { out.writes.push(...x.writes); out.events.push({ ...x.event, at: off }); };
    if (e.kind === 'note') {
      if (e.hold != null) out.events.push(stringDamp(e.s, e.hold, off));
      if (e.fret !== m.frets[e.s]) add(stringFret(m, e.s, e.fret, off));
      if (e.how) add(stringPluck(m, e.s, e.how, off));
    } else if (e.kind === 'off') out.events.push(stringDamp(e.s, e.damp, off));
    else if (e.kind === 'bend') out.events.push(stringBend(m, e.s, e.semis, e.vib, off));
    else if (e.kind === 'strings') { m.opts = e.tables; for (let s = 0; s < m.Ns.length; s++) add(stringFret(m, s, m.frets[s], off)); }
    return out;
  }
  /** The strings whose next tables an event writes. */
  touches(e) { return e.kind === 'strings' ? this.model.Ns.map((_, s) => s) : e.kind === 'note' ? [e.s] : []; }
  cost(e) { return e.kind === 'note' ? 3 : e.kind === 'strings' ? this.model.Ns.length : 1; }
  snapshot() { return { frets: [...this.model.frets], betas: [...this.model.betas], opts: this.model.opts }; }   // lower() moves them on
  restore(keep) { Object.assign(this.model, keep); }
  between() {
    if (!this.pendingClear) return;
    this.model = stringModel(this.spec.def, this.fs, this.model.frets, this.model.opts);
    this.lay = this.env.gpu.loadModal(this.kernel, this.model, stringRestState(stringLayout(this.model)));
    this.send({ t: 'clear' }); this.pendingClear = false;
  }
  holding() { return !!this.pendingClear; }
  output(s, n) { return s.subarray(0, n); }
  loudness() { return this.loud; }
  onVis(v) { if (++this.frames % 2 === 0) this.strings = this.shapes(v); }
  slept() { this.strings = null; }
  /** Each string's shape from the state read back. */
  shapes(v) {
    const m = this.model, u = v.subarray(this.lay.off.u, this.lay.off.u + m.M);
    return m.Ns.map((N, s) => ({ fret: m.frets[s], y: stringShape(m, s, u.subarray(m.starts[s], m.starts[s] + 2 * N), N, fretLength(m.frets[s], m.P.scale), 48, new Float32Array(48)) }));
  }
  status() { return this.describe(this.where()); }
}

/**
 * The voices for each kind of instrument (spec.kind; the grid instruments have none), on each engine. Every
 * instrument has both: a new kind adds its pair here, its CPU voice to src/cpu/sim.js SIM_VOICES, and (for a modal
 * one) a kind of kernel for src/core/gpu.js.
 */
export const VOICES = {
  grid: { cpu: CpuVoice, gpu: GpuVoice },
  kick: { cpu: KickVoice, gpu: GpuKickVoice },
  strings: { cpu: StringVoice, gpu: GpuStringVoice },
};
