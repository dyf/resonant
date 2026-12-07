/**
 * Voices: one playing instrument each, whichever engine runs it. The page talks to every instrument through the
 * same interface, and keeps a list of them (src/cpu/worklet.js keeps the matching list on the audio side).
 *
 *   configure(ui)        build or rebuild for the current controls; resolves false if superseded
 *   update(ui)           controls changed (no rebuild)
 *   strike(u, vel, at)   a hit at u (instrument units: radius 1, centre 0), velocity 0..1, due at audio time at
 *                        (seconds on the AudioContext clock; left out: as soon as possible)
 *   setFinger(on, u, rub)  the finger rests at u (rub: 0..1 how fast it moves)
 *   setMic(u)            move the pickup
 *   setRod(T, rate)      the hi-hat pedal: the rod's target and approach rate (instruments with spec.rodTarget)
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
import { makeExcitation, makeOutput, addHit, advance, retime, ENGINE } from '../engine/params.js';
import { Resampler } from '../engine/resample.js';
import { ModalEngine } from '../modal/engine.js';
import { needsGrid, canUseModes } from '../modal/policy.js';
import { airyModes } from '../engine/coupling.js';

const SILENT = 1e-5, SLEEP_AFTER = 0.5;   // as in src/cpu/worklet.js
const NOTES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];

/**
 * env: what voices share — gpu (GpuEngine or null), audio (AudioOut), instance() (a Promise of a new WebAssembly
 * instance: one per voice, since the modal engine keeps its arrays in one heap per instance),
 * wasmMeta, solver() (the shared ModeSolver), load(voice, wall, gpu) (meter samples), changed(voice) (the
 * readout or status changed).
 */
export function makeVoice(id, spec, backend, env) {
  if (spec.kind === 'kick') return new KickVoice(id, spec, env);
  return backend === 'gpu' && env.gpu ? new GpuVoice(id, spec, env) : new CpuVoice(id, spec, env);
}

class Voice {
  constructor(id, spec, env) {
    Object.assign(this, { id, spec, env, grid: null, mic: null, finger: null, surface: null, engine: 'grid', busy: true, modes: '', ex: makeExcitation() });
    this.cfg = 0;
  }
  toGrid([ux, uy]) { return [ux * this.grid.R + this.grid.G / 2, uy * this.grid.R + this.grid.G / 2]; }
  insideAt(u) {
    const [x, y] = this.toGrid(u), i = Math.floor(x), j = Math.floor(y), G = this.grid.G;
    return i >= 0 && j >= 0 && i < G && j < G && this.grid.inside[j * G + i] === 1;
  }
  micCell() { return nearestInside(this.grid, ...this.toGrid(this.mic)); }
  /** To this voice's simulating side: its worker thread, or the worklet. */
  send(m) { if (this.worker) this.worker.postMessage(m); else this.env.audio.post({ t: 'to', id: this.id, m }); }
  /**
   * Make (or remake) the simulating side of a CPU voice: in a worker thread of its own when the browser allows
   * (src/cpu/voice-worker.js, playing through a 'port' voice in the worklet), else in the worklet itself.
   */
  simulate(kind, setup) {
    const audio = this.env.audio;
    if (!audio.ready) return;                  // made once audio starts (configureAll)
    if (this.worker === undefined || this.workerFor !== audio.node) {
      this.worker?.terminate();
      this.worker = this.env.threads?.() ?? null;
      this.workerFor = audio.node;
      if (this.worker) {
        const ch = new MessageChannel();
        audio.post({ t: 'voice', id: this.id, kind: 'port', port: ch.port1 }, [ch.port1]);
        this.worker.postMessage({ t: 'init', bytes: this.env.wasmBytes, rate: audio.sampleRate, port: ch.port2 }, [ch.port2]);
        this.worker.onmessage = (e) => (e.data.t === 'err' ? console.warn('voice thread:', e.data.m) : this.onWorklet(e.data));
        const w = this.worker;
        w.onerror = (e) => {
          console.warn('voice thread failed', e.message);
          if (this.worker !== w) return;
          w.terminate(); this.worker = null; this.env.threadFailed(this);
        };
      }
    }
    if (this.worker) this.worker.postMessage({ t: 'voice', kind, ...setup });
    else audio.post({ t: 'voice', id: this.id, kind, ...setup });
  }
  /** Where the CPU engine runs, for the status line. */
  thread() { return this.worker === null ? 'WebAssembly in the audio thread' : 'WebAssembly in a thread of its own'; }
  setMix(gain, pan) { this.mix = { gain, pan }; this.env.audio.post({ t: 'mix', id: this.id, gain, pan }); }
  /** After (re)creating the worklet side: its level and pan again. */
  postMix() { if (this.mix) this.env.audio.post({ t: 'mix', id: this.id, ...this.mix }); }
  drop() { this.env.audio.post({ t: 'drop', id: this.id }); this.worker?.terminate(); this.worker = undefined; }
  setRod() {}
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
  setup(ui, mic, rod) {
    const spec = this.spec, { G, R, max } = this.gridFor(ui, this.backend);
    this.ui = ui; this.maxG = max;
    this.grid = buildGrid(spec, G, R, { shape: ui.shape });
    this.fs = ui.simRate;                                  // simulation rate; the output is resampled to the sound card's
    this.K = spec.steps(ui, this.fs, R);
    this.P = spec.setParams(ui, this.fs, this.K, R);
    this.mic = mic;
    Object.assign(this.ex, makeExcitation(), { frad: ENGINE.fingerRadius * R, mk: this.micCell() });
    if (spec.rodTarget) this.ex.act = { z: rod.T, v: 0, T: rod.T, w: rod.w };
    Object.assign(this, { engine: 'grid', modal: null, modes: spec.modal ? 'computing modes…' : '' });
  }
  hitFor(u, vel) {
    const s = this.spec, ui = this.ui, [x, y] = this.toGrid(u), R = this.grid.R;
    return { x, y, w: s.hit.width(ui.hard) * R, amp: s.hit.amp * vel, durS: Math.max(3, Math.round(this.fs * s.hit.seconds(ui.hard))) };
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

/** Grid on the GPU, modes on the page; both post their samples to a ring voice in the worklet. */
class GpuVoice extends GridVoice {
  backend = 'gpu';
  async configure(ui, { mic, rod }) {
    const cfg = ++this.cfg, gpu = this.env.gpu;
    this.busy = true;
    this.setup(ui, mic, rod);
    Object.assign(this, { draining: false, lastVis: null, schedMem: {}, rs: null, produced: null, frames: 0 });
    this.out = makeOutput(this.spec, this.fs);
    const kernel = await gpu.addVoice(this.spec, this.grid);   // part of the kit: one dispatch for every GPU voice
    if (cfg !== this.cfg) { gpu.release(kernel); return false; }
    gpu.release(this.kernel); this.kernel = kernel;
    if (this.spec.coupling?.kind === 'stretch' && !this.spec.modal) gpu.setAiry(airyModes(null, this.grid, 0, 'stretch'), this.kernel);
    this.env.audio.post({ t: 'voice', id: this.id, kind: 'ring' }); this.postMix();
    this.wake();
    if (cfg !== this.cfg) return false;
    this.busy = false;
    if (this.spec.modal) this.loadModes(cfg);
    return true;
  }
  async useModes(modes, ops, airy) {
    const m = new ModalEngine(await this.env.instance(), this.spec);
    m.setModes(modes, this.grid, ops, airy); m.setParams(this.P, this.K, this.fs); m.setMic(this.ex.mk);
    this.env.gpu.setAiry(airy, this.kernel);
    this.modal = m;
  }
  where() { const g = this.env.gpu; return `GPU (${g.name}${g.software ? ', software mode, will be slow' : ''})`; }
  update(ui) {
    const K = this.spec.steps(ui, this.fs, this.grid.R);
    if (K !== this.K && !this.busy) {
      // the step length changes: retime the modes and (queued between batches) the GPU grid, keeping the motion
      this.modal?.retime(K / this.K); this.env.gpu.retime(K / this.K, this.kernel);
    }
    this.ui = ui; this.K = K;
    this.P = this.spec.setParams(ui, this.fs, this.K, this.grid.R);
    this.modal?.setParams(this.P, this.K, this.fs);
    this.wake();
  }
  /** Sim samples from now until audio time at (1: as soon as possible). */
  delayFor(at) {
    if (at == null || this.produced == null) return 1;
    const rate = this.env.audio.sampleRate;
    return Math.max(1, Math.round(((at * rate - this.produced) * this.fs) / rate));
  }
  strike(u, vel, at) { this.wake(); addHit(this.ex, this.hitFor(u, vel), this.ex.samp + this.delayFor(at)); }
  wake() { if (this.asleep) { this.asleep = false; this.produced = null; } this.quiet = 0; }
  /** Something is still driving the plate: a hit, the finger, the rod on its way. */
  pushing() {
    const a = this.ex.act;
    return this.ex.hits.length > 0 || this.ex.finger || this.ex.rub > 1e-3 || Math.abs(a.z - a.T) > 1e-6 || Math.abs(a.v) > 1e-6;
  }
  /** After a batch's samples: count silence, and sleep once there has been enough. */
  listen(s) {
    let peak = 0; for (let i = 0; i < s.length; i++) peak = Math.max(peak, Math.abs(s[i]));
    this.quiet = peak < SILENT && !this.pushing() ? this.quiet + s.length / this.fs : 0;
    if (this.quiet > SLEEP_AFTER && !this.asleep) { this.asleep = true; this.send({ t: 'idle' }); this.surface = { u: new Float32Array(this.grid.NN), e: new Float32Array(this.grid.NN) }; }
  }
  setFinger(on, u, rub = 0) {
    this.wake();
    this.finger = on ? u : null;
    this.ex.finger = on; this.ex.fpos = on ? this.toGrid(u) : this.ex.fpos; if (rub) this.ex.rub = Math.max(this.ex.rub, rub);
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
  sendSamples(s) {
    const a = this.env.audio;
    if (!this.rs || this.rs.outRate !== a.sampleRate || this.rs.inRate !== this.fs) this.rs = new Resampler(this.fs, a.sampleRate);
    this.send({ t: 'samples', s: this.rs.push(this.out(s)).slice() });   // a compact copy: those are views of reused buffers
  }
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
    this.listen(s);
    if (send) { this.sendSamples(s); this.produced += (k * clock.rate) / this.fs; }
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
  async configure(ui, { mic, rod }) {
    const cfg = ++this.cfg;
    this.busy = true;
    this.setup(ui, mic, rod);
    const { G, R } = this.grid;
    this.simulate('grid', { inst: this.spec.id, G, R, ui: { shape: ui.shape }, K: this.K, fs: this.fs,
      frad: this.ex.frad, mk: this.ex.mk, cfg, act: this.spec.rodTarget ? this.ex.act : null });
    this.postMix();
    this.send({ t: 'params', P: this.P, K: this.K });
    this.busy = false;
    if (this.spec.modal) this.loadModes(cfg);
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
    if (on) this.fpos = this.toGrid(u);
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
      this.send({ t: 'mic', mic, gain: spec.outGain[mic] });
    } else this.send({ t: 'model', ...setup });
    this.modes = `${model.M.toLocaleString()} modes`;
  }
  update(ui) {
    this.ui = ui;
    clearTimeout(this.later);   // rebuilding the model takes a moment: once the slider settles
    this.later = setTimeout(() => { this.sendModel(); this.env.changed(this); }, 60);
  }
  /** Controls that need no new model. */
  setBeater(ui) { this.ui = ui; this.send({ t: 'beater', beater: this.spec.beater(ui.hard) }); }
  setKickMic(ui) { this.ui = ui; const mic = this.micName(); this.send({ t: 'mic', mic, gain: this.spec.outGain[mic] }); }
  /** Which mic: the kick's choice, or the instrument's own. */
  micName() { return this.ui.kmic ?? this.spec.mic ?? 'inside'; }
  strike(_u, vel, at) { this.send({ t: 'stroke', v: this.spec.speed(vel), hold: 0, at }); }
  /** A buried stroke: the foot keeps the beater on the head while the finger is down. */
  setFinger(on, u, rub = 0) {
    this.finger = on ? u : null;
    if (on && !rub) this.send({ t: 'stroke', v: this.spec.speed(0.8), hold: this.spec.hold });
    else if (!on) this.send({ t: 'release' });
  }
  setMic() {}
  clear() { this.send({ t: 'clear' }); }
  onWorklet(d) {
    if (d.t !== 'vis') return;
    this.env.load(this, d.load, null);
    if (!d.asleep) this.surface = d;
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
