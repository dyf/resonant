/**
 * The offline renderer: a session (src/core/session.js) driven by sample time rather than a sound card. The mix
 * runs in this thread, called directly; GPU voices are asked for each stretch and waited for; events reach the
 * voices with their times, which they place at the sample as they do live. The same score, backend and seed give
 * the same samples. See docs/headless.md for the score.
 *
 *   const r = await Offline.create({ wasm, meta, rate, gpu, seed });
 *   const { left, right, stems } = await r.render(score);
 */
import { Mixer } from './mixer.js';
import { Session, seeded } from './session.js';
import { PIECES } from './kit.js';
import { TAPE_CAPACITY } from './gpu.js';
import { ModeSolver } from '../modal/solver.js';

const BLOCK = 128;            // samples the mixer renders at a time: as the worklet does, so CPU voices take the same steps
const CHUNK = 8 * BLOCK;      // samples between GPU batches (and event deliveries)
const MARGIN = 256;           // samples GPU voices keep ready beyond the chunk
const LEAD = 2 * MARGIN;      // events go to the voices this many samples before their chunk, so none arrives late
const PASSES = 16;            // GPU ticks a chunk at most (each after the last's batches are delivered)

export class Offline {
  /**
   * wasm: the engine's bytes (dist/kit.wasm); meta: its grid limits (dist/wasm-meta.json); rate: output sample
   * rate; gpu: a GpuEngine or null; seed: for the scatter of strokes and strums.
   */
  static async create({ wasm, meta, rate = 48000, gpu = null, seed = 1 }) {
    return new Offline(await WebAssembly.compile(wasm), meta, rate, gpu, seed);
  }

  constructor(module, meta, rate, gpu, seed) {
    Object.assign(this, { module, meta, rate, gpu, n: 0, unders: 0, errors: [] });
    const host = { rate, now: () => this.n / rate };
    this.mixer = new Mixer(host, (m) => this.fromMixer(m));
    this.mixer.onMessage({ t: 'wasm', module });
    const self = this;
    this.audio = { ready: true, sampleRate: rate, node: this, get now() { return self.n / rate; }, post: (m) => this.mixer.onMessage(m) };
    let solver = null;
    this.session = new Session({
      audio: this.audio, gpu, wasmMeta: meta,
      instance: async () => new WebAssembly.Instance(module),
      solver: async () => (solver ??= new ModeSolver({ wasmInstance: new WebAssembly.Instance(module), workerSource: null })),
      place: (piece) => this.backendOf(piece),
      random: seeded(seed), immediate: true,
    }, { shared: { backend: 'cpu' } });
  }

  fromMixer(m) {
    const d = this.session.fromAudio(m);
    if (!d) return;
    if (d.t === 'under') this.unders++;   // a GPU voice's samples came late: should not happen here
    else if (d.t === 'err') this.errors.push(d.m);
  }
  /** A piece's backend: its settings' (from the score), checked against what there is. */
  backendOf(piece) {
    const b = this.session.settingsFor(piece).backend;
    if (b === 'gpu' && !this.gpu) throw new Error(`${piece}: the GPU engine was asked for, but there is no GPU`);
    return b === 'gpu' ? 'gpu' : 'cpu';
  }

  /**
   * Render a score: { seconds?, tail? (s after the last event, when seconds is not given; default 2), backend?,
   * master: { volume, room }, kit: { piece: settings }, events: [{ t, piece, gesture, ... } | { t, piece, set }] }.
   * Resolves to { left, right, stems: { piece: Float32Array }, rate } (stems: each piece before its level and pan).
   */
  async render(score, { stems = false, onProgress = null } = {}) {
    const s = this.session, rate = this.rate;
    if (score.backend) s.shared.backend = score.backend;
    if (score.master?.volume != null) s.shared.vol = score.master.volume;
    if (score.master?.room != null) s.shared.room = score.master.room;
    const events = (score.events ?? []).map((e, i) => ({ ...e, i })).sort((a, b) => a.t - b.t || a.i - b.i);
    const pieces = [...new Set([...Object.keys(score.kit ?? {}), ...events.map((e) => e.piece)])];
    for (const p of pieces) if (!PIECES[p]) throw new Error(`no piece ${p} in the kit (${Object.keys(PIECES).join(', ')})`);
    for (const p of pieces) Object.assign(s.settingsFor(p), score.kit?.[p] ?? {});
    for (const p of pieces) if (!(await s.build(p))) throw new Error(`${p}: could not build its voice`);
    await s.settle();
    s.postMaster();

    const last = events.length ? events.at(-1).t : 0;
    const total = Math.ceil((score.seconds ?? last + (score.tail ?? 2)) * rate);
    const left = new Float32Array(total), right = new Float32Array(total);
    const stemOut = {}, pieceOf = new Map();
    if (stems) {
      for (const p of pieces) stemOut[p] = new Float32Array(total);
      this.mixer.tap = (id, x, L) => {
        if (!pieceOf.has(id)) for (const [p, v] of s.voices) if (v.id === id) pieceOf.set(id, p);
        const buf = stemOut[pieceOf.get(id)], at = this.n;
        if (buf) buf.set(at + L <= total ? x : x.subarray(0, total - at), at);
      };
    }
    let next = 0;
    while (this.n < total) {
      const T = this.n / rate;
      // the events due by the end of this chunk (and a little beyond), with their times
      while (next < events.length && events[next].t * rate < this.n + CHUNK + LEAD) await this.apply(events[next++]);
      // a voice rebuilt or dropped rebuilds the GPU's kit behind it: until then it takes no batch (no dropouts here)
      await this.gpu?.kit?.building;
      // a batch cut short (at an event that must wait for the next) leaves its voice behind: with the batches
      // delivered, tick again until none goes out (a voice as far ahead as it wants sends nothing)
      const clock = { running: true, now: T, rate, ahead: (CHUNK + MARGIN) / rate, maxBatch: TAPE_CAPACITY };
      for (let pass = 0; pass < PASSES; pass++) {
        s.tick(clock);
        if (!this.gpu?.reading?.size) break;
        await this.gpu.settle();
      }
      const end = Math.min(total, this.n + CHUNK);
      while (this.n < end) {
        const [l, r] = this.mixer.render(BLOCK), m = Math.min(BLOCK, total - this.n);
        left.set(m < BLOCK ? l.subarray(0, m) : l, this.n); right.set(m < BLOCK ? r.subarray(0, m) : r, this.n);
        this.n += BLOCK;
      }
      onProgress?.(Math.min(1, this.n / total));
    }
    this.mixer.tap = null;
    if (this.errors.length) throw new Error(`the engine failed: ${this.errors[0]}`);
    return { left, right, stems: stemOut, rate, unders: this.unders };
  }

  /** One score event, at its time. */
  async apply(e) {
    const s = this.session, at = e.t;
    if (e.set) return s.set(e.piece, e.set, at);
    if (e.gesture === 'strike' && !e.u) return s.play(e.piece, e.vel ?? 1, at, e.where);
    return s.perform(e.piece, { ...e, at });
  }

  close() { this.session.close(); }
}

/** A WAV file of float32 channels (format 3, IEEE float), or 16- or 24-bit PCM (bits; pcm16 is bits: 16). */
export function wavBytes(channels, rate, { pcm16 = false, bits = pcm16 ? 16 : 32 } = {}) {
  const C = channels.length, N = channels[0].length, bps = bits / 8, data = N * C * bps, float = bits === 32;
  const buf = new ArrayBuffer(44 + data), v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + data, true); str(8, 'WAVE');
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, float ? 3 : 1, true); v.setUint16(22, C, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * C * bps, true); v.setUint16(32, C * bps, true); v.setUint16(34, bits, true);
  str(36, 'data'); v.setUint32(40, data, true);
  const full = 2 ** (bits - 1) - 1;
  let o = 44;
  for (let i = 0; i < N; i++) for (let c = 0; c < C; c++, o += bps) {
    const x = channels[c][i];
    if (float) { v.setFloat32(o, x, true); continue; }
    const q = Math.max(-full - 1, Math.min(full, Math.round(x * full)));
    if (bits === 16) v.setInt16(o, q, true); else { v.setUint8(o, q & 255); v.setUint8(o + 1, (q >> 8) & 255); v.setInt8(o + 2, q >> 16); }
  }
  return new Uint8Array(buf);
}

/** The channels of a WAV file that wavBytes writes (float32, 16- or 24-bit PCM) as Float32Arrays, and its rate. */
export function readWav(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const fmt = v.getUint16(20, true), C = v.getUint16(22, true), rate = v.getUint32(24, true), bits = v.getUint16(34, true);
  const bps = bits / 8, N = v.getUint32(40, true) / (C * bps), full = 2 ** (bits - 1) - 1;
  const ch = Array.from({ length: C }, () => new Float32Array(N));
  let o = 44;
  for (let i = 0; i < N; i++) for (let c = 0; c < C; c++, o += bps) {
    ch[c][i] = fmt === 3 ? v.getFloat32(o, true)
      : bits === 16 ? v.getInt16(o, true) / full
      : (v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16)) / full;
  }
  return { channels: ch, rate };
}
