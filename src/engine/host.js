/**
 * The engine's WebAssembly (runtime/engine/engine.cpp, dist/runtime/engine.wasm) as each of the page's threads holds
 * it: the audio worklet, a voice thread. Standalone: it asks only for a clock and to hear when
 * its memory grows, which works in an AudioWorklet too (no fetch, no Emscripten JavaScript). Bytes go in through
 * its memory; what it has to say comes out as messages (bytes) in its outbox.
 */
/**
 * UTF-8, by hand where the scope has no TextEncoder (an AudioWorklet's has none): ids and settings are short.
 */
export const utf8 = {
  encode(s) {
    if (globalThis.TextEncoder) return new TextEncoder().encode(s);
    const o = [];
    for (const ch of s) {
      const c = ch.codePointAt(0);
      if (c < 0x80) o.push(c);
      else if (c < 0x800) o.push(0xc0 | (c >> 6), 0x80 | (c & 63));
      else if (c < 0x10000) o.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
      else o.push(0xf0 | (c >> 18), 0x80 | ((c >> 12) & 63), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
    }
    return new Uint8Array(o);
  },
  decode(b) {
    if (globalThis.TextDecoder) return new TextDecoder().decode(b);
    let s = '';
    for (let i = 0; i < b.length;) {
      const x = b[i++];
      let c = x;
      if (x >= 0xf0) c = ((x & 7) << 18) | ((b[i++] & 63) << 12) | ((b[i++] & 63) << 6) | (b[i++] & 63);
      else if (x >= 0xe0) c = ((x & 15) << 12) | ((b[i++] & 63) << 6) | (b[i++] & 63);
      else if (x >= 0xc0) c = ((x & 31) << 6) | (b[i++] & 63);
      s += String.fromCodePoint(c);
    }
    return s;
  },
};
const enc = utf8, dec = utf8;
const clock = () => (globalThis.performance?.now?.() ?? Date.now()) * 1e6;   // ns (the worklet has no performance)

export class Engine {
  /** module: a WebAssembly.Module of engine.wasm (instantiated synchronously: the worklet may not wait). */
  constructor(module) {
    let mem;
    const imports = {
      env: { emscripten_notify_memory_growth: () => {} },
      wasi_snapshot_preview1: {
        clock_time_get: (_id, _precision, out) => { new DataView(mem.buffer).setBigUint64(out, BigInt(Math.round(clock())), true); return 0; },
      },
    };
    this.inst = new WebAssembly.Instance(module, imports);
    this.x = this.inst.exports;
    mem = this.x.memory;
    this.x._initialize();
  }
  get u8() { return new Uint8Array(this.x.memory.buffer); }
  get f32() { return new Float32Array(this.x.memory.buffer); }
  /** Copy bytes (or a string's UTF-8) into the engine's memory: [pointer, length]; free with free(). */
  put(b) {
    if (typeof b === 'string') b = enc.encode(b);
    const p = this.x.en_alloc(Math.max(1, b.byteLength));
    this.u8.set(b instanceof Uint8Array ? b : new Uint8Array(b.buffer ?? b, b.byteOffset ?? 0, b.byteLength), p);
    return [p, b.byteLength];
  }
  free(p) { this.x.en_free(p); }
  /** Call f with the bytes (or strings) in memory, as (pointer, length) pairs; frees them after. */
  with(args, f) {
    const put = args.map((a) => this.put(a));
    try { return f(...put.flat()); } finally { for (const [p] of put) this.free(p); }
  }
  /** Throw the engine's error if a call said it failed (0 or null). */
  check(ok) {
    if (!ok) throw new Error(dec.decode(this.cstr(this.x.en_error())));
    return ok;
  }
  cstr(p) { const u = this.u8; let e = p; while (u[e]) e++; return u.slice(p, e); }
  /** The messages the engine has to say since the last call, each its own copy of the bytes. */
  out() {
    const x = this.x, n = x.en_out_count(), list = [];
    for (let i = 0; i < n; i++) { const p = x.en_out_ptr(i); list.push(this.u8.slice(p, p + x.en_out_len(i))); }
    x.en_out_clear();
    return list;
  }
}

/* The head of a message to the mix (runtime/include/resonant/wire.hpp ToMix): its kind and voice, enough to route it. */
export const MIX = { voice: 0, to: 1, mix: 2, drop: 3, master: 4, room: 5 };
export const SETUP = { ring: 0, grid: 1, kick: 2, strings: 3 };
/** { kind, id, setup? (MixVoice: which setup), inst? (a grid's or string's instrument) } of a ToMix message. */
export function head(b) {
  const kind = b[0];
  if (kind === MIX.master || kind === MIX.room) return { kind };
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), n = dv.getUint32(1, true);
  const id = dec.decode(b.subarray(5, 5 + n)), h = { kind, id };
  if (kind === MIX.voice) {
    h.setup = b[5 + n];
    if (h.setup === SETUP.grid || h.setup === SETUP.strings) {   // their instrument comes first
      const m = dv.getUint32(6 + n, true);
      h.inst = dec.decode(b.subarray(10 + n, 10 + n + m));
    }
  }
  return h;
}
