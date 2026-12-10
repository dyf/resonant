/**
 * The band's mix: a set of voices, each with a level and a pan, through the master bus. It runs wherever the
 * sound is made: inside the AudioWorklet for the page (src/cpu/worklet.js), or called directly by the offline
 * renderer (src/core/offline.js).
 *
 * Every voice has an id the page chose and is one of:
 *   ring  plays samples posted to it (the GPU engine, and modes run on the page), at the simulation's rate
 *         (each post says which): here they go through the voice's pickup or amp, its gain, and the converter
 *         to the output rate, all in WebAssembly (src/dsp);
 *   port  plays samples a voice in a worker thread of its own sends (src/cpu/voice-worker.js);
 *   grid, kick, strings  simulate here (src/cpu/sim.js): in the audio thread when worker threads are not
 *         available, and always headless.
 * The mix gets a little room (a small Freeverb-style reverb), a DC blocker and a look-ahead peak limiter (the
 * band together turns down, not up into distortion), in stereo: src/dsp's Bus.
 *
 * host: { rate (output sample rate), now() (time, s, of the next sample out) }; post(m): messages out.
 *
 * Messages in:  wasm {bytes | module}, gain (master), room (reverb send 0..1), voice {id, kind, ...setup} (adds or
 *               replaces; a ring voice's setup: pickup {kind, gain, ref} or amp {kind, ...knobs}, gain),
 *               drop {id}, mix {id, gain, pan}, to {id, m} (a message for one voice: see each class's onMessage).
 *               peaks (reply: peaks {id: loudest sample since the last ask}, for tests).
 * Messages out: vis {id, ...} (displacement, energy, load, engine) about 30 times a second per simulating voice;
 *               under {id} (a ring voice's samples ran out); err.
 */
import { SIM_VOICES } from '../cpu/sim.js';
import { Bus, Pickup, Resampler, StringAmp, pickupGain } from '../dsp/dsp.js';
import { cos, sin } from '../engine/math.js';   // portable: the C++ mixer pans the same (runtime/src/session.cpp)

/** A voice's left and right gains for its level and pan (-1 left .. 1 right): constant power, 1 each at the centre. */
export const panGains = (gain, pan) => {
  const a = ((pan + 1) * Math.PI) / 4;
  return [gain * cos(a) * Math.SQRT2, gain * sin(a) * Math.SQRT2];
};

const RING = 32768;          // a ring voice's samples posted to it

/** Plays samples posted to it (d: the voice's setup; inst: a WebAssembly instance for its signal processing). */
class RingVoice {
  constructor(id, post, host, d = {}, inst = null) {
    this.id = id; this.post = post; this.host = host; this.ring = new Float32Array(RING); this.w = 0; this.r = 0; this.n = 0; this.fed = false;
    this.inst = inst; this.d = d; this.fs = 0; this.gain = d.gain ?? 1;
  }
  onMessage(d) {
    if (d.t === 'idle') { this.fed = false; return; }   // the engine is asleep: no samples is no dropout
    if (d.t === 'amp') { this.d.amp = { ...this.d.amp, ...d.amp }; this.amp?.set(d.amp); return; }
    if (d.t === 'gain') {
      this.gain = d.g;
      if (this.pick) this.pick.set(this.d.pickup.kind, pickupGain(this.d.pickup, this.fs) * this.gain);
      this.amp?.set({}, this.gain);
      return;
    }
    if (d.t === 'clear') { this.amp?.reset(); return; }
    if (d.t !== 'samples') return;
    this.fed = true;
    this.write(this.process(d.s, d.fs ?? this.host.rate));
  }
  /** Samples at rate fs: pickup or amp, gain, to the output rate. */
  process(s, fs) {
    if (!this.inst) return s;
    if (fs !== this.fs) {
      const { pickup, amp } = this.d, rate = this.host.rate;
      this.fs = fs;
      if (this.rs) this.rs.setRates(fs, rate); else this.rs = new Resampler(this.inst, fs, rate);
      if (pickup) { const g = pickupGain(pickup, fs) * this.gain; if (this.pick) this.pick.set(pickup.kind, g); else this.pick = new Pickup(this.inst, pickup.kind, g); }
      if (amp) { if (!this.amp || this.amp.fs !== fs) this.amp = new StringAmp(this.inst, fs, amp.kind); this.amp.set(amp, this.gain); }
    }
    if (this.pick) this.pick.run(s);
    else if (this.amp) this.amp.run(s);
    else if (this.gain !== 1) for (let i = 0; i < s.length; i++) s[i] *= this.gain;
    return this.rs.push(s);
  }
  write(s) {
    for (let i = 0; i < s.length; i++) { this.ring[this.w] = s[i]; this.w = (this.w + 1) & (RING - 1); }
    this.n = Math.min(RING, this.n + s.length);
  }
  /** Adds L samples into mix. */
  mixInto(mix, L) {
    // the samples ran out mid-stream (not just before the first): tell the sender to work further ahead
    const now = this.host.now();
    if (this.fed && this.n < L && now - (this.underAt ?? -1) > 0.25) { this.underAt = now; this.post({ t: 'under', id: this.id }); }
    const m = Math.min(L, this.n);
    for (let i = 0; i < m; i++) { mix[i] += this.ring[this.r]; this.r = (this.r + 1) & (RING - 1); }
    this.n -= m;
  }
}

/**
 * Plays what a voice running in a worker thread of its own sends over its port (src/cpu/voice-worker.js), and
 * tells it after every block how far playback has got (so it keeps the right distance ahead, and knows which
 * time its next sample is for) and when its samples ran out.
 */
class PortVoice extends RingVoice {
  constructor(id, post, host, port) {
    super(id, post, host);   // samples come at the output rate, done
    this.port = port; this.played = 0;
    port.onmessage = (e) => this.onMessage(e.data);
  }
  close() { this.port.close(); }
  mixInto(mix, L) {
    if (this.fed && this.n < L) this.port.postMessage({ t: 'under' });
    const m = Math.min(L, this.n);
    for (let i = 0; i < m; i++) { mix[i] += this.ring[this.r]; this.r = (this.r + 1) & (RING - 1); }
    this.n -= m; this.played += m;
    this.port.postMessage({ t: 'played', C: this.played, T: this.host.now() + L / this.host.rate });
  }
}

export class Mixer {
  constructor(host, post) {
    this.host = host; this.post = post;
    this.voices = new Map(); this.levels = new Map(); this.peaks = new Map();
    this.gain = 1; this.send = 0.15; this.mix = new Float32Array(128);
    this.tap = null;   // (id, samples, L): each voice's own output, before its level and pan (the offline stems)
  }

  onMessage(d) {
    switch (d.t) {
      case 'gain': this.gain = d.g; this.bus?.set(this.gain, this.send); break;
      case 'room': this.send = d.v; this.bus?.set(this.gain, this.send); break;
      case 'mix': this.levels.set(d.id, { gain: d.gain ?? 1, pan: d.pan ?? 0 }); break;
      case 'wasm':
        this.module = d.module ?? new WebAssembly.Module(d.bytes);
        this.inst = new WebAssembly.Instance(this.module);   // the bus and the ring voices' processing
        this.bus = new Bus(this.inst, this.host.rate); this.bus.set(this.gain, this.send);
        break;
      case 'voice': {
        // each simulating voice gets its own WebAssembly instance: the modal and kick engines share one heap per instance
        const Sim = SIM_VOICES[d.kind];
        if (d.kind !== 'ring' && d.kind !== 'port' && !Sim) throw new Error(`unknown voice kind ${d.kind}`);
        const v = d.kind === 'ring' ? new RingVoice(d.id, this.post, this.host, d, this.inst)
          : d.kind === 'port' ? new PortVoice(d.id, this.post, this.host, d.port)
          : new Sim(d.id, this.post, new WebAssembly.Instance(this.module), d, this.host);
        this.voices.set(d.id, v);
        break;
      }
      case 'drop': this.voices.get(d.id)?.close?.(); this.voices.delete(d.id); this.levels.delete(d.id); break;
      case 'to': this.voices.get(d.id)?.onMessage(d.m); break;
      case 'peaks': this.post({ t: 'peaks', v: Object.fromEntries(this.peaks), limit: this.bus?.limiter.minGain ?? 1 }); this.peaks.clear(); if (this.bus) this.bus.limiter.minGain = 1; break;   // for tests
    }
  }

  /** The next L samples of the mix: [left, right], views valid until the next call (null before the module comes). */
  render(L) {
    if (!this.bus) return null;
    if (this.mix.length !== L) this.mix = new Float32Array(L);
    const mix = this.mix;
    let [l, r, wet] = this.bus.views(L);
    l.fill(0); r.fill(0); wet.fill(0);
    for (const [id, v] of this.voices) {
      mix.fill(0); v.mixInto(mix, L);
      if (l.buffer !== this.inst.exports.memory.buffer) [l, r, wet] = this.bus.views(L);   // a voice grew the heap
      this.tap?.(id, mix, L);
      let pk = this.peaks.get(id) ?? 0; for (let i = 0; i < L; i++) pk = Math.max(pk, Math.abs(mix[i])); this.peaks.set(id, pk);
      // constant-power pan
      const lv = this.levels.get(id) ?? { gain: 1, pan: 0 }, [gl, gr] = panGains(lv.gain, lv.pan);
      for (let i = 0; i < L; i++) { const x = mix[i]; l[i] += x * gl; r[i] += x * gr; wet[i] += x * lv.gain; }
    }
    this.bus.run(L);   // the room, the DC blocker, the gain, the limiter
    return this.bus.views(L).slice(0, 2);
  }
}
