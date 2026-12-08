/**
 * AudioWorklet processor (bundled separately and loaded from a string): a set of voices, mixed.
 *
 * Every voice has an id the page chose and is one of:
 *   ring  plays samples the page posts (the GPU engine, and modes run on the page);
 *   port  plays samples a voice in a worker thread of its own sends (src/cpu/voice-worker.js);
 *   grid, kick  simulate here, in the audio thread (src/cpu/sim.js): when worker threads are not available.
 * Each voice has a level and a pan; the mix gets a little room (a small Freeverb-style reverb), a DC blocker and
 * a look-ahead peak limiter (the band together turns down, not up into distortion), in stereo.
 *
 * Messages in:  wasm, gain (master), room (reverb send 0..1), voice {id, kind, ...setup} (adds or replaces),
 *               drop {id}, mix {id, gain, pan}, to {id, m} (a message for one voice: see each class's onMessage).
 *               peaks (reply: peaks {id: loudest sample since the last ask}, for tests).
 * Messages out: vis {id, ...} (displacement, energy, load, engine) about 30 times a second per simulating voice;
 *               under {id} (a ring voice's samples ran out); err.
 */
import { GridVoice, KickVoice, StringVoice } from './sim.js';
import { Limiter } from './limiter.js';

const RING = 32768;          // a ring voice's samples posted by the page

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

/**
 * Plays what a voice running in a worker thread of its own sends over its port (src/cpu/voice-worker.js), and
 * tells it after every block how far playback has got (so it keeps the right distance ahead, and knows which
 * audio time its next sample is for) and when its samples ran out.
 */
class PortVoice extends RingVoice {
  constructor(id, post, port) {
    super(id, post);
    this.port = port; this.played = 0;
    port.onmessage = (e) => this.onMessage(e.data);
  }
  close() { this.port.close(); }
  mixInto(mix, L) {
    if (this.fed && this.n < L) this.port.postMessage({ t: 'under' });
    const had = this.n;
    const m = Math.min(L, had);
    for (let i = 0; i < m; i++) { mix[i] += this.ring[this.r]; this.r = (this.r + 1) & (RING - 1); }
    this.n -= m; this.played += m;
    this.port.postMessage({ t: 'played', C: this.played, T: currentTime + L / sampleRate });
  }
}

class KitProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.voices = new Map(); this.levels = new Map(); this.peaks = new Map();
    this.gain = 1; this.send = 0.15; this.room = new Room(sampleRate); this.ro = [0, 0];
    this.x1 = [0, 0]; this.y1 = [0, 0]; this.mix = new Float32Array(128);
    this.post = (m) => this.port.postMessage(m);
    this.host = { rate: sampleRate, now: () => currentTime };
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
          : d.kind === 'port' ? new PortVoice(d.id, this.post, d.port)
          : d.kind === 'grid' ? new GridVoice(d.id, this.post, inst(), d, this.host)
          : d.kind === 'kick' ? new KickVoice(d.id, this.post, inst(), d, this.host)
          : d.kind === 'strings' ? new StringVoice(d.id, this.post, inst(), d, this.host) : null;
        if (!v) throw new Error(`unknown voice kind ${d.kind}`);
        this.voices.set(d.id, v);
        break;
      }
      case 'drop': this.voices.get(d.id)?.close?.(); this.voices.delete(d.id); this.levels.delete(d.id); break;
      case 'to': this.voices.get(d.id)?.onMessage(d.m); break;
      case 'peaks': this.post({ t: 'peaks', v: Object.fromEntries(this.peaks), limit: this.limiter?.minGain ?? 1 }); this.peaks.clear(); if (this.limiter) this.limiter.minGain = 1; break;   // for tests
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
      let pk = this.peaks.get(id) ?? 0; for (let i = 0; i < L; i++) pk = Math.max(pk, Math.abs(mix[i])); this.peaks.set(id, pk);
      // constant-power pan
      const lv = this.levels.get(id) ?? { gain: 1, pan: 0 }, a = ((lv.pan + 1) * Math.PI) / 4;
      const gl = lv.gain * Math.cos(a) * Math.SQRT2, gr = lv.gain * Math.sin(a) * Math.SQRT2;
      for (let i = 0; i < L; i++) { const x = mix[i]; l[i] += x * gl; r[i] += x * gr; wet[i] += x * lv.gain; }
    }
    const ro = this.ro, chans = Math.min(2, out.length);   // the node is made with two output channels
    for (let i = 0; i < L; i++) {
      this.room.tick(wet[i] * this.send, ro);
      for (let ch = 0; ch < 2; ch++) {
        const x = (ch ? r[i] : l[i]) + ro[ch];
        const y = x - this.x1[ch] + 0.996 * this.y1[ch]; this.x1[ch] = x; this.y1[ch] = y;   // DC blocker
        (ch ? r : l)[i] = y * this.gain;
      }
    }
    this.limiter ??= new Limiter(sampleRate);
    this.limiter.run(l, r);
    for (let ch = 0; ch < chans; ch++) out[ch].set(ch ? r : l);
  }
}
registerProcessor('kit', KitProcessor);
