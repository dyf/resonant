/**
 * The band as the page plays it, on the engine (docs/native.md, step 4): the session and the GPU's voices in the
 * page's module (dist/runtime/engine-page.mjs, runtime/engine/page.cpp); the mix in the audio worklet and the CPU
 * voices there or in threads of the pool (src/cpu/worklet.js, src/cpu/voice-worker.js); the modes in the modes
 * worker (src/modal/worker.js). What the session sends leaves its module as bytes, and this routes them as the
 * JavaScript runtime placed its voices before step 4: a CPU voice simulates in a thread of the pool when the page
 * may have threads (playing through a port voice in the worklet), else in the worklet; the rest goes to the worklet.
 *
 * The page sees what it saw of the JavaScript's session: settingsFor, build, voiceFor, voices (piece -> voice), perform,
 * play, postMaster, tick, fromAudio; and of each voice what it draws and says (grid, surface, strings, mic, finger,
 * engine, backend, busy, pitch(), status(), gridLabel()). Settings live here as they did, each write stored in the
 * session too; the page applies a control's change as the control says (update, a setter, a rebuild).
 *
 * env: { audio (src/app/audio.js), gpu (openGpu's), wasm (engine.wasm), pool() (src/app/pool.js, or null),
 *        place(piece, spec), modes() (a modes worker),
 *        load(v, wall, gpu), changed(v), under(), threadFailed(v) }.
 */
import createPage from '../../dist/runtime/engine-page.mjs';
import { INSTRUMENTS } from '../instruments/index.js';
import { kick } from '../instruments/kick.js';
import { tom } from '../instruments/tom.js';
import { snare } from '../instruments/snare.js';
import { bass, guitar } from '../instruments/strings.js';
import { defaultsFor } from '../instruments/controls.js';
import { PIECES } from '../core/kit.js';
import { Engine, head, MIX } from '../engine/host.js';

export const ALL_INSTRUMENTS = { ...INSTRUMENTS, snare, kick, tom, bass, guitar };
export const specOf = (piece) => {
  const p = PIECES[piece];
  if (!p) throw new Error(`no piece ${piece} in the kit (${Object.keys(PIECES).join(', ')})`);
  return ALL_INSTRUMENTS[p.inst];
};
/** A CPU voice's share of a thread, before it has said (src/instruments: spec.cpuCost). */
export const cpuCost = (spec) => spec.cpuCost ?? 0.3;
/** Settings every piece shares (each piece's own fall back to these). */
export const SHARED_DEFAULTS = { backend: 'auto', simRate: 48000, vol: 0.6, room: 0.15, foot: false };
/** The most simulation samples one GPU batch produces (runtime/include/resonant/gpu.hpp TAPE_CAPACITY). */
export const TAPE_CAPACITY = 4096;

const NOTES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
const TO_MIX = 0;
const FROM = { report: 0, under: 1 };
const dec = new TextDecoder();
const idOf = (b) => dec.decode(b.subarray(5, 5 + new DataView(b.buffer, b.byteOffset).getUint32(1, true)));

/** The page's module, once: its calls with strings and bytes handled. */
let made = null;
function engineModule() {
  return (made ??= createPage().then((M) => {
    const call = (name, ...args) => {
      const strs = [];
      const a = args.map((x) => (typeof x === 'string' ? (strs.push(M.stringToNewUTF8(x)), strs.at(-1)) : x));
      try { return M[`_${name}`](...a); } finally { for (const p of strs) M._free(p); }
    };
    const bytes = (b, f) => { const q = M._malloc(Math.max(1, b.length)); M.HEAPU8.set(b, q); try { return f(q, b.length); } finally { M._free(q); } };
    return { M, call, bytes, str: (p) => M.UTF8ToString(p), json: (p) => JSON.parse(M.UTF8ToString(p)) };
  }));
}

/** The GPU as the page's module opened it: { name, software, maxGrid(spec), error() }, or null without one. */
export async function openGpu() {
  const E = await engineModule();
  if (!globalThis.navigator?.gpu) return null;
  const p = E.page ?? (E.page = E.call('pg_new', 48000, 1, 0));
  E.call('pg_gpu_open', p);
  while (E.M._pg_gpu_state(p) === 0) await new Promise((r) => setTimeout(r, 10));
  if (E.M._pg_gpu_state(p) < 0) { console.info('no GPU:', E.str(E.M._pg_gpu_name(p))); return null; }
  return {
    name: E.str(E.M._pg_gpu_name(p)), software: !!E.M._pg_gpu_software(p),
    maxGrid: (spec) => E.call('pg_gpu_max_grid', p, spec.id),
    error: () => E.str(E.M._pg_gpu_error(p)),
  };
}

/**
 * The modes worker (src/modal/worker.js, from its bundled source), given the engine's bytes: a Worker, or where the
 * page may have none, the same work in this thread (answering after the current task, as a worker would).
 */
export function modesWorker(src, bytes) {
  for (const url of [() => URL.createObjectURL(new Blob([src], { type: 'application/javascript' })), () => 'data:application/javascript;charset=utf-8,' + encodeURIComponent(src)]) {
    try { const w = new Worker(url()); w.postMessage({ t: 'init', bytes }); return w; } catch { /* the next way */ }
  }
  const en = new Engine(new WebAssembly.Module(bytes)), heard = [];
  return {
    addEventListener: (_, f) => heard.push(f),
    postMessage(d) {
      let m;
      try {
        en.with([d.inst, d.shape], (a, na, s, ns) => en.check(en.x.en_solve(a, na, d.G, d.R, s, ns)));
        m = { key: d.key, b: en.out()[0] };
      } catch (err) { m = { key: d.key, error: String(err?.stack || err) }; }
      setTimeout(() => { for (const f of heard) f({ data: m }); });
    },
  };
}

export class Band {
  /** shared: the page's shared settings (written through to the session). */
  constructor(env, { shared = {} } = {}) {
    this.env = env;
    this.voices = new Map();
    this.settings = {};
    this.threads = new Map();   // voice id -> its slot in the pool
    this.solving = 0;           // modes requests not yet answered
    const raw = Object.assign(shared, { ...SHARED_DEFAULTS, ...shared });
    this.raw = raw;   // the page also writes it directly (the engine, the rate): given to the session at each build
    this.shared = this.writeThrough(raw, (k, v) => this.putShared({ [k]: v }));
    this.ready = engineModule().then((E) => {
      this.E = E;
      // the session is the GPU's page (opened by openGpu) or a new one
      this.p = E.page ?? (E.page = E.call('pg_new', 48000, 1, 0));
      this.putShared(raw);
      for (const [piece, s] of Object.entries(this.settings)) this.putAll(piece, s);
    });
  }

  /* ------------------------------ settings ------------------------------ */

  /**
   * obj, its writes also given to put(key, value). A write to an object that inherits from it (a piece's settings,
   * from the shared ones) and has no such key of its own lands on that object, as it would without the proxy.
   */
  writeThrough(obj, put) {
    const p = new Proxy(obj, {
      set: (o, k, v, r) => {
        if (r !== p) return Reflect.set(o, k, v, r);
        o[k] = v; put(k, v);
        return true;
      },
    });
    return p;
  }
  putShared(values) {
    if (!this.E) return;
    const v = Object.fromEntries(Object.entries(values).filter(([k, x]) => x != null && typeof x !== 'object' && k !== 'inst'));
    if (!this.E.call('pg_put_shared', this.p, JSON.stringify(v))) console.warn('settings:', this.E.str(this.E.M._pg_error()));
  }
  put(piece, values) {
    if (!this.E) return;
    const v = Object.fromEntries(Object.entries(values).filter(([k, x]) => x != null && (typeof x !== 'object' || k === 'mic' || k === 'gridSize')));
    if (!this.E.call('pg_put', this.p, piece, JSON.stringify(v))) console.warn('settings:', this.E.str(this.E.M._pg_error()));
  }
  putAll(piece, s) { const own = {}; for (const k of Object.keys(s)) own[k] = s[k]; this.put(piece, own); }
  /** A piece's settings: its instrument's control defaults, the piece's preset and mic, over the shared ones. */
  settingsFor(piece) {
    if (!this.settings[piece]) {
      const s = Object.assign(Object.create(this.shared), defaultsFor(specOf(piece)), PIECES[piece].preset, { mic: PIECES[piece].mic ?? [0.3, 0] });
      this.settings[piece] = this.writeThrough(s, (k, v) => this.put(piece, { [k]: v }));
      this.putAll(piece, s);
    }
    return this.settings[piece];
  }

  /* ------------------------------ the voices ------------------------------ */

  /** Where a piece's voice runs. */
  placeOf(piece) {
    const spec = specOf(piece);
    if (spec.cpuOnly) return 'cpu';
    if (this.env.place) return this.env.place(piece, spec);
    return this.settingsFor(piece).backend === 'gpu' ? 'gpu' : 'cpu';
  }
  /** (Re)build a piece's voice where the page places it: in place, or replaced when its engine changes. */
  async build(piece, backend = this.placeOf(piece)) {
    await this.ready;
    this.putShared(this.raw);
    const s = this.settingsFor(piece);
    // (written into, not to, by the page); under the piece's own sizes, the ones Auto chose for it (src/app/grids.js)
    this.put(piece, { mic: s.mic, gridSize: { ...(this.env.gridSize?.(piece) ?? {}), ...(s.gridSize ?? {}) } });
    const E = this.E, id = E.str(E.call('pg_build', this.p, piece, backend));
    this.route();
    if (!id) { const why = E.str(E.M._pg_error()); if (why) console.warn(`${piece}:`, why); this.voices.delete(piece); return null; }
    let v = this.voices.get(piece);
    if (!v || v.id !== id) { v = new Voice(this, piece, id); this.voices.set(piece, v); }
    v.refresh();
    return v;
  }
  async buildAll(first = null) {
    const ps = [...this.voices.keys()];
    if (first) await this.build(first);
    for (const p of ps) if (p !== first) await this.build(p);
  }
  async voiceFor(piece) { return this.voices.get(piece) ?? (await this.build(piece)); }
  /** A gesture for a piece (its time: e.at, audio time, or now): the voice, or null. */
  async perform(piece, e) {
    const v = await this.voiceFor(piece);
    if (!v || v.refresh().busy) return null;
    v.saw(e);
    this.now();
    const { at, ...rest } = e;
    const r = this.E.call('pg_perform', this.p, piece, JSON.stringify(at == null ? rest : { ...rest, t: at }));
    if (r < 0) console.warn(`${piece}:`, this.E.str(this.E.M._pg_error()));
    this.route();
    return r > 0 ? v : null;
  }
  /**
   * A change to a piece's settings, applied as its controls' declarations say (the session's set: new parameters,
   * a rebuild where it runs, a call, a gesture for a rod at its time at). The piece's voice after it (new if it
   * was rebuilt), or null.
   */
  async set(piece, values, at) {
    await this.ready;
    this.now();
    if (!this.E.call('pg_set', this.p, piece, JSON.stringify(values), at ?? -1)) console.warn(`${piece}:`, this.E.str(this.E.M._pg_error()));
    this.route();
    let v = this.voices.get(piece);
    if (!v) return null;
    v.refresh();
    if (v.info.id && v.info.id !== v.id) { v = new Voice(this, piece, v.info.id); this.voices.set(piece, v); v.refresh(); }
    return v;
  }
  /** A piece struck where its player lands (where: a place of the player's own), scattered a little. */
  async play(piece, vel, at, where) {
    const v = await this.voiceFor(piece);
    if (!v) return null;
    this.now();
    const r = this.E.call('pg_play', this.p, piece, vel, at ?? -1, where ? 1 : 0, where?.[0] ?? 0, where?.[1] ?? 0);
    this.route();
    return r > 0 ? v : null;
  }
  /**
   * A score (an object, or its JSON text) as the native renderers read it: checked (throws what is wrong), its patterns
   * turned into events. A note given by string and fret gets its pitch, which letting it go needs.
   */
  async readScore(score) {
    await this.ready;
    const text = this.E.str(this.E.call('pg_score', this.p, typeof score === 'string' ? score : JSON.stringify(score)));
    if (!text) throw new Error(this.E.str(this.E.M._pg_error()));
    const s = JSON.parse(text);
    for (const e of s.events ?? []) if (e.gesture === 'note' && e.pitch == null && e.s != null) e.pitch = specOf(e.piece).open[e.s] + (e.fret ?? 0);
    return s;
  }
  /** The audio clock, to the session: a gesture is placed from it (the page may not have ticked for a while). */
  now() {
    const a = this.env.audio;
    if (!this.E || !a?.ready || this.capture) return;
    this.E.M._pg_now(this.p, a.now);
    // no tick for a while (a long build held the page: a kit kernel compiling): one now, so each GPU voice's clock of
    // what it has produced is current and the gesture lands where it was played, not that long after
    if (this.lastClock && performance.now() - this.lastTick > 100) this.tick({ ...this.lastClock, now: a.now });
  }
  /** The sound card's rate, once the sound has started. */
  setRate(rate) { if (this.E) this.E.M._pg_rate(this.p, rate); }
  postMaster() { if (!this.E) return; this.putShared(this.raw); this.E.M._pg_master(this.p); this.route(); }
  drop(piece) { if (!this.E) return; this.E.call('pg_drop', this.p, piece); this.voices.delete(piece); this.route(); }
  close() { for (const p of [...this.voices.keys()]) this.drop(p); }
  /** Every GPU voice's next batch: clock { running, now, rate, ahead, maxBatch }. */
  tick(c) {
    if (!this.E) return;
    if (!this.capture) { this.lastClock = c; this.lastTick = performance.now(); }
    this.E.M._pg_now(this.p, c.now);
    this.E.M._pg_tick(this.p, c.running ? 1 : 0, c.now, c.rate, c.ahead, c.maxBatch);
    this.route();
    // a GPU voice's newly timed batches: its load, to the page
    for (const v of this.voices.values()) {
      if (v.backend !== 'gpu') continue;
      const { timings, modes, engine, tones } = v.info;
      v.refresh();
      if (v.info.timings !== timings) this.env.load?.(v, v.info.load, v.info.gpuLoad >= 0 ? v.info.gpuLoad : null);
      // a new model took over (between batches), or the engine changed: what the page says of it
      if (v.info.modes !== modes || v.info.engine !== engine || v.info.tones?.boom !== tones?.boom) this.env.changed?.(v);
    }
  }

  /* ------------------------------ the messages ------------------------------ */

  /** What the session said: to the mix (routed), modes requests (to the modes worker). */
  route() {
    const { M } = this.E, p = this.p, n = M._pg_out_count(p);
    for (let i = 0; i < n; i++) {
      const q = M._pg_out_ptr(p, i), b = M.HEAPU8.slice(q, q + M._pg_out_len(p, i));
      if (M._pg_out_tag(p, i) === TO_MIX) this.toMix(b);
      else this.solve(b);
    }
    M._pg_out_clear(p);
  }
  /** A message for the mix: to the worklet, or to the voice's thread. */
  toMix(b) {
    if (this.capture) { this.capture.push(b); return; }   // the benchmark's (src/app/bench.js)
    const audio = this.env.audio;
    if (!audio.ready) return;   // made once audio starts (the page rebuilds every voice then)
    const h = head(b), slot = h.id != null ? this.threads.get(h.id) : null;
    if (h.kind === MIX.voice && h.setup !== 0) {   // a voice that simulates: in a thread when it may
      const t = slot ?? this.openThread(h.id);
      if (t) { t.postMessage({ t: 'b', b }, [b.buffer]); return; }
    } else if (h.kind === MIX.to && slot) { slot.postMessage({ t: 'b', b }, [b.buffer]); return; }
    else if (h.kind === MIX.drop && slot) { slot.terminate(); this.threads.delete(h.id); }
    audio.post({ t: 'b', b }, [b.buffer]);
  }
  /** A thread of the pool for a voice (playing through a port voice in the worklet), or null. */
  openThread(id) {
    const v = [...this.voices.values()].find((x) => x.id === id);
    const ch = new MessageChannel(), t = this.env.pool?.()?.open(ch.port2, cpuCost(v ? v.spec : {}));
    if (!t) return null;
    this.threads.set(id, t);
    this.env.audio.post({ t: 'port', id, port: ch.port1 }, [ch.port1]);
    t.onmessage = (e) => (e.data.t === 'err' ? console.warn('voice thread:', e.data.m) : e.data.b && this.fromMix(e.data.b));
    t.onerror = (e) => {
      console.warn('voice thread failed', e.message);
      if (this.threads.get(id) !== t) return;
      this.threads.delete(id);
      const piece = [...this.voices].find(([, x]) => x.id === id)?.[0];
      this.env.threadFailed?.(this.voices.get(piece));
      if (piece) this.build(piece);   // in the audio thread now
    };
    return t;
  }
  /** Bytes from the mix or a voice thread: a report (to its voice), a ring that ran dry. */
  fromMix(b) {
    if (b[0] === FROM.under) { this.env.under?.(); return; }
    this.E.bytes(b, (q, n) => this.E.M._pg_receive(this.p, q, n));
    const id = idOf(b), v = [...this.voices.values()].find((x) => x.id === id);
    if (!v) return;
    const { modes, engine } = v.info;
    v.refresh();
    this.env.load?.(v, v.info.load, null);
    if (v.info.modes !== modes || v.info.engine !== engine) this.env.changed?.(v);   // what the page says of it
  }
  /** A message from the worklet. */
  fromAudio(d) { if (d.t === 'b') this.fromMix(d.b); }
  /** A modes request: { key, inst, G, R, shape }, to the modes worker; the answer goes to the session. */
  solve(b) {
    const dv = new DataView(b.buffer), s = (o) => { const n = dv.getUint32(o, true); return [dec.decode(b.subarray(o + 4, o + 4 + n)), o + 4 + n]; };
    const [key, o1] = s(0), [inst, o2] = s(o1), G = dv.getUint32(o2, true), R = dv.getFloat64(o2 + 4, true), [shape] = s(o2 + 12);
    const w = this.env.modes();
    if (!this.modesHeard) {
      this.modesHeard = true;
      w.addEventListener('message', (e) => {
        const d = e.data;
        this.solving--;
        if (d.error) { console.warn('modes unavailable', d.error); return; }
        if (!this.E.bytes(d.b, (q, n) => this.E.call('pg_provide', this.p, d.key, q, n))) console.warn('modes:', this.E.str(this.E.M._pg_error()));
        this.route();
        for (const v of this.voices.values()) { v.refresh(); this.env.changed?.(v); }
      });
    }
    this.solving++;
    w.postMessage({ key, inst, G, R, shape });
  }
}

/** A piece's voice as the page sees it: what the session says of it, kept fresh by refresh(). */
class Voice {
  constructor(band, piece, id) {
    Object.assign(this, { band, piece, id, spec: specOf(piece), name: PIECES[piece].name, finger: null, cpuLoad: null, info: {}, gridKey: null });
    this.grid = null;
  }
  get E() { return this.band.E; }
  get p() { return this.band.p; }
  get ui() { return this.band.settingsFor(this.piece); }
  /** What the session says of it now (and its grid, when that changed). */
  refresh() {
    const E = this.E, info = E.json(E.call('pg_info', this.p, this.piece));
    if (!info) return this;
    this.info = info;
    const key = `${info.id}:${info.cfg}:${info.G}:${info.R}:${this.ui.shape}`;
    if (this.spec.kind !== 'strings' && key !== this.gridKey && info.NN) {
      this.gridKey = key;
      const { M } = E, NN = info.NN;
      const at = (f, n, T = Uint8Array) => { const q = E.call(f, this.p, this.piece); return new T(M.HEAPU8.buffer, q, n).slice(); };
      this.grid = { G: info.G, R: info.R, NN, inside: at('pg_grid_inside', NN), ix: at('pg_grid_ix', info.cells, Uint32Array), tex: at('pg_grid_tex', 4 * NN) };
    }
    return this;
  }
  get backend() { return this.info.backend; }
  get busy() { return this.info.busy ?? true; }
  get engine() { return this.info.engine || 'grid'; }
  get asleep() { return !!this.info.asleep; }
  get maxG() { return this.info.maxG; }
  /** How finely it runs, as Auto's options count it: its grid's cells across, or its detail in kHz (spec.detail). */
  get size() { return this.info.detail || this.info.G || null; }
  get fs() { return this.info.fs; }
  get mic() { return this.ui.mic; }
  /** A new picture since the last look, or null (the page sets it to null once drawn). */
  get surface() {
    if (this.picture) return this.picture;
    const E = this.E;
    if (!E.call('pg_fresh', this.p, this.piece)) return null;
    const n = E.call('pg_surface_n', this.p, this.piece), { M } = E;
    if (!n) return null;
    const f = (name) => { const q = E.call(name, this.p, this.piece); return new Float32Array(M.HEAPU8.buffer, q, n).slice(); };
    return (this.picture = { u: f('pg_surface_u'), e: f('pg_surface_e') });
  }
  set surface(v) { this.picture = v; }
  /** A string instrument's strings: [{ fret, y }] (null asleep). */
  get strings() {
    const E = this.E, n = E.call('pg_strings', this.p, this.piece);
    if (!n) return null;
    return Array.from({ length: n }, (_, s) => {
      const q = E.call('pg_string_y', this.p, this.piece, s);
      return { fret: E.call('pg_string_fret', this.p, this.piece, s), y: new Float32Array(E.M.HEAPU8.buffer, q, 48).slice() };
    });
  }
  insideAt(u) {
    const g = this.grid;
    if (!g) return false;
    const x = u[0] * g.R + g.G / 2, y = u[1] * g.R + g.G / 2, i = Math.floor(x), j = Math.floor(y);
    return i >= 0 && j >= 0 && i < g.G && j < g.G && g.inside[j * g.G + i] === 1;
  }
  /** What a gesture changes of what the page shows: the finger, the note or chord played. */
  saw(e) {
    if (e.gesture === 'press') this.finger = e.on ? e.u : null;
    if (e.gesture === 'note' && e.on) { this.notePlayed = e.pitch; this.chordOn = null; this.band.env.changed?.(this); }
    if (e.gesture === 'chord') {
      if (!e.on) { this.chordOn = null; return; }   // (the page keeps showing the chord until something else plays)
      const s0 = e.frets.findIndex((f) => f != null);
      this.chordOn = { name: e.name, frets: e.frets, mute: e.mute };
      if (s0 >= 0) this.notePlayed = this.spec.open[s0] + e.frets[s0];
      this.band.env.changed?.(this);
    }
  }

  /* the controls (the page has written the settings) */
  call(name) { this.E.call('pg_call', this.p, this.piece, name); this.band.route(); this.refresh(); }
  update() { this.E.call('pg_update', this.p, this.piece); this.band.route(); this.refresh(); }
  setMic(u) { this.band.put(this.piece, { mic: u }); this.E.call('pg_set_mic', this.p, this.piece); this.band.route(); }
  clear() { this.E.call('pg_clear', this.p, this.piece); this.band.route(); }
  setBeater() { this.call('setBeater'); }
  setKickMic() { this.call('setKickMic'); }
  setStrings() { this.call('setStrings'); }
  setAmp() { this.call('setAmp'); }

  /* what the page says of it */
  thread() {
    const t = this.band.threads.get(this.id);
    if (!t) return 'WebAssembly in the audio thread';
    const n = t.thread?.slots.size ?? 1;
    return n > 1 ? `WebAssembly in a thread shared with ${n - 1} other voice${n > 2 ? 's' : ''}` : 'WebAssembly in a thread of its own';
  }
  where() {
    if (this.backend !== 'gpu') return `CPU (${this.thread()})`;
    const g = this.band.env.gpu;
    return `GPU (${g?.name ?? 'WebGPU'}${g?.software ? ', software mode, will be slow' : ''})`;
  }
  modesText() {
    const m = this.info.modes;
    if (this.spec.kind === 'kick' || this.spec.kind === 'strings') return `${(m ?? 0).toLocaleString()} modes`;
    if (!this.spec.modal) return '';
    return m ? `${m.toLocaleString()} modes` : 'computing modes…';
  }
  pitch() {
    const s = this.spec, i = this.info;
    if (s.kind === 'kick') {
      const t = i.tones ?? {};
      if (s.verb === 'hit') return { hz: t.boom ? `${Math.round(t.boom)} Hz` : '—', text: 'fundamental, heads and air together' };
      return { hz: t.boom ? `${Math.round(t.boom)} Hz` : '—', text: t.punch ? `boom · punch near ${Math.round(t.punch)} Hz (air in the shell)` : 'boom' };
    }
    if (s.kind === 'strings') {
      const n = this.notePlayed, names = s.stringNames;
      if (n == null && !this.chordOn) return { hz: '—', text: 'play a note' };
      if (this.chordOn?.name) return { hz: this.chordOn.name, text: `${this.chordOn.mute ? 'scratch' : 'chord'}, ${this.chordOn.frets.map((f) => f ?? 'x').join(' ')}` };
      return { hz: `${s.hz(n).toFixed(1)} Hz`, text: `${s.noteName(n)}, ${names[i.string] ?? names[0]} string` };
    }
    // by name, with what only the host derives (_c): the engine's P is just the kernel's block
    const f = i.P ? s.pitch(this.ui, i.fs, i.K, i.R, s.setParams(this.ui, i.fs, i.K, i.R)) : null;
    if (!f) return { hz: s.noPitch[0], text: s.noPitch[1] };
    const n = Math.round(12 * Math.log2(f / 440) + 69);
    return { hz: Math.round(f) + ' Hz', text: `fundamental · near ${NOTES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}` };
  }
  status(gpuNote = '') {
    const s = this.spec, i = this.info, name = this.name ?? s.name, modes = this.modesText();
    if (s.kind === 'kick') {
      const tom = s.verb === 'hit';
      return `${name} on the ${this.where()}: both heads, the air in the shell and the room as ${modes}, ${i.fs.toLocaleString()} steps a second. ` +
        (tom ? 'Click to hit; the finger presses the stick into the head.' : 'Click or press space to kick; the finger buries the beater.');
    }
    if (s.kind === 'strings') {
      const n = s.open.length, guitar = s.id === 'guitar';
      return `${name} on the ${this.where()}: ${n} strings, both ways they swing, as ${modes}, ${i.fs.toLocaleString()} steps a second, ` +
        `through two pickups and an amp. Click a string at a fret to play it; ${guitar ? 'keys 1 to 0 strum chords, S scratches (shift: an upstroke)' : 'keys Z to / play a riff'}; ` +
        `MIDI notes on ${guitar ? 'channel 2' : 'any channel but 2 and 10'}.`;
    }
    const crash = s.coupling && modes === 'computing modes…' ? ' The crash (wash) starts once the modes are ready.' : '';
    return `${name} on the ${this.where()}: ${i.G}×${i.G} grid, ${i.cells.toLocaleString()} cells, ` +
      `${(i.fs * i.K).toLocaleString()} steps a second` + (modes ? `; ${modes} for clean ringing (the grid plays crashes and the finger).` : '.') + crash + gpuNote;
  }
  gridLabel() {
    if (this.spec.detail) return `bottom head to ${this.size} kHz`;
    if (this.spec.kind === 'kick') return 'drawing only';
    if (this.spec.kind === 'strings') return `${this.spec.open.length} strings`;
    return `${this.info.G}×${this.info.G} · ${this.info.cells.toLocaleString()} cells`;
  }
}
