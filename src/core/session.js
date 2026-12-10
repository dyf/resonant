/**
 * A session: the band as the engine sees it, with no page and no clock of its own. It keeps the kit's pieces
 * (src/core/kit.js), each piece's settings and its voice (src/core/voices.js), and turns gestures and control
 * changes into what the voices do. A driver runs it: the page in real time (src/app/main.js), or the offline
 * renderer (src/core/offline.js). See docs/headless.md.
 *
 * new Session(env, { shared }): env carries what differs between places:
 *   audio       where the voices' sound goes: post(m), ready, sampleRate, node (a new one rebuilds CPU voices)
 *   gpu         a GpuEngine, or null (a getter is fine: the page can lose its GPU)
 *   wasmMeta    the WebAssembly engine's grid limits (dist/wasm-meta.json)
 *   instance()  a Promise of a new WebAssembly instance;  solver()  a Promise of the ModeSolver
 *   pool()      worker threads for CPU voices, or null (they simulate in the mixer)
 *   place(piece, spec)  'cpu' or 'gpu' for a piece's voice (default: its settings' backend, the GPU if there is one)
 *   random()    for the scatter of strokes and strums (default Math.random);  immediate  apply retunings at once
 *   load(v, wall, gpu), changed(v), threadFailed(v), fail(message)   reports (all optional)
 */
import { INSTRUMENTS } from '../instruments/index.js';
import { kick } from '../instruments/kick.js';
import { tom } from '../instruments/tom.js';
import { bass, guitar } from '../instruments/strings.js';
import { defaultsFor } from '../instruments/controls.js';
import { PIECES } from './kit.js';
import { makeVoice } from './voices.js';
import { pow } from '../engine/math.js';

// the kick, toms, bass and guitar are modal assemblies (src/parts), outside the grid instruments' code generators
export const ALL_INSTRUMENTS = { ...INSTRUMENTS, kick, tom, bass, guitar };
export const specOf = (piece) => {
  const p = PIECES[piece];
  if (!p) throw new Error(`no piece ${piece} in the kit (${Object.keys(PIECES).join(', ')})`);
  return ALL_INSTRUMENTS[p.inst];
};
/** The master gain for a volume setting (0..1). */
export const masterGain = (vol) => 0.4 + 4 * pow(vol, 2);   // pow: portable (vol * vol), as the C++ session's
/** Settings every piece shares (each piece's own fall back to these). */
export const SHARED_DEFAULTS = { backend: 'auto', simRate: 48000, vol: 0.6, room: 0.15, foot: false };

/** A small seeded generator (mulberry32): the same seed, the same strokes. */
export function seeded(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Session {
  constructor(env, { shared = {} } = {}) {
    this.env = env;
    this.shared = Object.assign(shared, { ...SHARED_DEFAULTS, ...shared });
    this.settings = {};
    this.voices = new Map();
    this.vid = 0;
    this.random = env.random ?? Math.random;
    // what the voices share: the driver's env, with the reports defaulted
    const self = this;
    this.voiceEnv = {
      get gpu() { return env.gpu ?? null; }, get audio() { return env.audio; }, get wasmMeta() { return env.wasmMeta; },
      pool: () => env.pool?.() ?? null, instance: () => env.instance(), solver: () => env.solver(),
      random: this.random, immediate: !!env.immediate,
      load: (v, wall, gpu) => env.load?.(v, wall, gpu),
      changed: (v) => env.changed?.(v),
      threadFailed: (v) => { env.threadFailed?.(v); for (const [piece, x] of self.voices) if (x === v) self.build(piece); },
    };
  }

  /** A piece's settings: its instrument's control defaults, the piece's preset and mic, over the shared ones. */
  settingsFor(piece) {
    return (this.settings[piece] ??= Object.assign(Object.create(this.shared), defaultsFor(specOf(piece)), PIECES[piece].preset, { mic: PIECES[piece].mic ?? [0.3, 0] }));
  }
  /** Where a piece's voice runs. */
  placeOf(piece) {
    const spec = specOf(piece);
    if (this.env.place) return this.env.place(piece, spec);
    const want = this.settingsFor(piece).backend;
    return want === 'cpu' || !this.env.gpu ? 'cpu' : 'gpu';
  }

  /**
   * (Re)build a piece's voice: after a change of engine, shape, grid size or sample rate. The same kind of voice
   * rebuilds in place (keeping its id, level and pan); another replaces it. Resolves to the voice, or null if
   * the build failed or was superseded.
   */
  async build(piece, backend = this.placeOf(piece)) {
    const spec = specOf(piece), s = this.settingsFor(piece);
    let v = this.voices.get(piece);
    if (!v || v.backend !== backend) {
      if (v) v.drop();
      v = makeVoice(`v${++this.vid}`, spec, backend, this.voiceEnv);
      this.voices.set(piece, v);
      const k = PIECES[piece]; v.mix = { gain: k.gain, pan: k.pan }; v.name = k.name;
    }
    try { return (await v.configure(s, { mic: s.mic })) ? v : null; } catch (e) { if (this.env.fail) { this.env.fail(e.message); return null; } throw e; }
  }
  /** Rebuild every voice (the engine or the sample rate changed), first (if given) one piece. */
  async buildAll(first = null) {
    const pieces = [...this.voices.keys()];
    if (first) await this.build(first);
    for (const p of pieces) if (p !== first) await this.build(p);
  }
  /** Until every voice's modes are ready (a modal instrument plays its grid until then). */
  async settle() { await Promise.all([...this.voices.values()].map((v) => v.modesDone)); }
  /** A piece's voice, built if it has none yet. */
  async voiceFor(piece) { return this.voices.get(piece) ?? (await this.build(piece)); }

  /**
   * A gesture (src/instruments/gestures.js) for a piece, at audio time e.at (null: as soon as possible).
   * Resolves to the voice, or null if it could not play (still building).
   */
  async perform(piece, e) {
    const v = await this.voiceFor(piece);
    if (!v || v.busy) return null;
    v.gesture(e);
    return v;
  }
  /** A piece struck where its player usually lands (where: a place of the player's own), scattered a little as real sticks are. */
  async play(piece, vel, at, where) {
    const v = await this.voiceFor(piece);
    if (!v) return null;
    const [x, y] = where ?? PIECES[piece].at ?? [0.3, 0.1], j = 0.04;
    for (let n = 0; n < 20; n++) {
      const u = [x + j * (this.random() * 2 - 1), y + j * (this.random() * 2 - 1)];
      if (v.insideAt(u)) return this.perform(piece, { gesture: 'strike', u, vel, at });
    }
    return null;
  }

  /**
   * Change a piece's settings as its controls would (spec.controls: each says what a change needs): new
   * parameters, a rebuild, a pedal gesture, or one of the voice's own setters. Shared settings (backend,
   * simRate) rebuild every voice; vol and room go to the mix.
   */
  async set(piece, values, at = null) {
    const spec = specOf(piece), s = this.settingsFor(piece), controls = spec.controls ?? [];
    const needs = new Set();
    for (const [key, value] of Object.entries(values)) {
      if (key === 'vol' || key === 'room') { this.shared[key] = value; this.postMaster(); continue; }
      if (key === 'simRate') { this.shared.simRate = value; needs.add('all'); continue; }
      s[key] = value;
      const c = controls.find((x) => x.id === key);
      if (key === 'backend' || key === 'mic' || key === 'gridSize' || key === 'shape') needs.add(key === 'mic' ? 'mic' : 'rebuild');
      else if (c) needs.add(c.on === 'rod' ? `rod:${key}` : c.on);
    }
    if (needs.has('all')) return this.buildAll(piece);
    const v = this.voices.get(piece);
    if (!v) return;   // applied when it is built
    if (needs.has('rebuild')) return this.build(piece);
    for (const n of needs) {
      if (v.busy) break;
      if (n === 'params') v.update(s);
      else if (n === 'mic') v.setMic(s.mic);
      else if (n.startsWith('rod:')) v.gesture({ gesture: 'pedal', value: s[n.slice(4)], at });
      else if (n !== 'next') v[n]?.(s);
    }
  }
  /** The master level and room to the mix. */
  postMaster() {
    this.env.audio?.post({ t: 'gain', g: masterGain(this.shared.vol) });
    this.env.audio?.post({ t: 'room', v: this.shared.room });
  }

  /** A message from the mix (src/core/mixer.js): a voice's report goes to its voice; anything else is returned. */
  fromAudio(d) {
    if (d.t === 'vis' && d.id) { for (const v of this.voices.values()) if (v.id === d.id) v.onWorklet(d); return null; }
    return d;
  }

  /**
   * Advance the voices that simulate outside the mix (the GPU's, and modes run beside it) by the clock:
   * { running, now (s), rate, ahead (s), maxBatch }. Every GPU voice's batch goes in one submit.
   */
  tick(clock) {
    const gpu = this.env.gpu;
    gpu?.beginFrame();
    try { for (const v of this.voices.values()) v.tick(clock); } finally { gpu?.endFrame(); }
  }

  drop(piece) { this.voices.get(piece)?.drop(); this.voices.delete(piece); }
  close() { for (const p of [...this.voices.keys()]) this.drop(p); }
}
