/**
 * AudioWorklet processor (bundled separately and loaded from a string): a set of voices, mixed.
 *
 * Every voice has an id the page chose and is one of:
 *   ring  plays samples the page posts (the GPU engine, and modes run on the page), at the simulation's rate
 *         (each post says which): here they go through the voice's pickup or amp, its gain, and the converter
 *         to the sound card's rate, all in WebAssembly (src/dsp);
 *   port  plays samples a voice in a worker thread of its own sends (src/cpu/voice-worker.js);
 *   grid, kick  simulate here, in the audio thread (src/cpu/sim.js): when worker threads are not available.
 * Each voice has a level and a pan; the mix gets a little room (a small Freeverb-style reverb), a DC blocker and
 * a look-ahead peak limiter (the band together turns down, not up into distortion), in stereo: src/dsp's Bus.
 *
 * Messages in:  wasm, gain (master), room (reverb send 0..1), voice {id, kind, ...setup} (adds or replaces;
 *               a ring voice's setup: pickup {kind, gain, ref} or amp {kind, ...knobs}, gain),
 *               drop {id}, mix {id, gain, pan}, to {id, m} (a message for one voice: see each class's onMessage).
 *               peaks (reply: peaks {id: loudest sample since the last ask}, for tests).
 * Messages out: vis {id, ...} (displacement, energy, load, engine) about 30 times a second per simulating voice;
 *               under {id} (a ring voice's samples ran out); err.
 */
import { SIM_VOICES } from './sim.js';
import { Bus, Pickup, Resampler, StringAmp, pickupGain } from '../dsp/dsp.js';

const RING = 32768;          // a ring voice's samples posted by the page

/** Plays what the page sends (d: the voice's setup; inst: a WebAssembly instance for its signal processing). */
class RingVoice {
  constructor(id, post, d = {}, inst = null) {
    this.id = id; this.post = post; this.ring = new Float32Array(RING); this.w = 0; this.r = 0; this.n = 0; this.fed = false;
    this.inst = inst; this.d = d; this.fs = 0; this.gain = d.gain ?? 1;
  }
  onMessage(d) {
    if (d.t === 'idle') { this.fed = false; return; }   // the page's engine is asleep: no samples is no dropout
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
    this.write(this.process(d.s, d.fs ?? sampleRate));
  }
  /** The page's samples at rate fs: pickup or amp, gain, to the sound card's rate. */
  process(s, fs) {
    if (!this.inst) return s;
    if (fs !== this.fs) {
      const { pickup, amp } = this.d;
      this.fs = fs;
      if (this.rs) this.rs.setRates(fs, sampleRate); else this.rs = new Resampler(this.inst, fs, sampleRate);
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
    super(id, post);   // samples come at the sound card's rate, done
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
    this.gain = 1; this.send = 0.15; this.mix = new Float32Array(128);
    this.post = (m) => this.port.postMessage(m);
    this.host = { rate: sampleRate, now: () => currentTime };
    this.port.onmessage = (e) => { try { this.onMessage(e.data); } catch (err) { this.report(err); } };
  }
  report(err) { this.post({ t: 'err', m: String(err?.stack || err) }); }

  onMessage(d) {
    switch (d.t) {
      case 'gain': this.gain = d.g; this.bus?.set(this.gain, this.send); break;
      case 'room': this.send = d.v; this.bus?.set(this.gain, this.send); break;
      case 'mix': this.levels.set(d.id, { gain: d.gain ?? 1, pan: d.pan ?? 0 }); break;
      case 'wasm':
        this.module = new WebAssembly.Module(d.bytes);
        this.inst = new WebAssembly.Instance(this.module);   // the bus and the ring voices' processing
        this.bus = new Bus(this.inst, sampleRate); this.bus.set(this.gain, this.send);
        break;
      case 'voice': {
        // each simulating voice gets its own WebAssembly instance: the modal and kick engines share one heap per instance
        const inst = () => new WebAssembly.Instance(this.module);
        const Sim = SIM_VOICES[d.kind];
        if (d.kind !== 'ring' && d.kind !== 'port' && !Sim) throw new Error(`unknown voice kind ${d.kind}`);
        const v = d.kind === 'ring' ? new RingVoice(d.id, this.post, d, this.inst)
          : d.kind === 'port' ? new PortVoice(d.id, this.post, d.port)
          : new Sim(d.id, this.post, inst(), d, this.host);
        this.voices.set(d.id, v);
        break;
      }
      case 'drop': this.voices.get(d.id)?.close?.(); this.voices.delete(d.id); this.levels.delete(d.id); break;
      case 'to': this.voices.get(d.id)?.onMessage(d.m); break;
      case 'peaks': this.post({ t: 'peaks', v: Object.fromEntries(this.peaks), limit: this.bus?.limiter.minGain ?? 1 }); this.peaks.clear(); if (this.bus) this.bus.limiter.minGain = 1; break;   // for tests
    }
  }

  process(_inputs, outputs) {
    try { this.render(outputs[0]); } catch (err) { if (!this.failed) { this.failed = true; this.report(err); } }
    return true;
  }

  render(out) {
    const L = out[0].length, chans = Math.min(2, out.length);   // the node is made with two output channels
    if (!this.bus) { for (let ch = 0; ch < chans; ch++) out[ch].fill(0); return; }   // until the engine's module comes
    if (this.mix.length !== L) this.mix = new Float32Array(L);
    const mix = this.mix;
    let [l, r, wet] = this.bus.views(L);
    l.fill(0); r.fill(0); wet.fill(0);
    for (const [id, v] of this.voices) {
      mix.fill(0); v.mixInto(mix, L);
      if (l.buffer !== this.inst.exports.memory.buffer) [l, r, wet] = this.bus.views(L);   // a voice grew the heap
      let pk = this.peaks.get(id) ?? 0; for (let i = 0; i < L; i++) pk = Math.max(pk, Math.abs(mix[i])); this.peaks.set(id, pk);
      // constant-power pan
      const lv = this.levels.get(id) ?? { gain: 1, pan: 0 }, a = ((lv.pan + 1) * Math.PI) / 4;
      const gl = lv.gain * Math.cos(a) * Math.SQRT2, gr = lv.gain * Math.sin(a) * Math.SQRT2;
      for (let i = 0; i < L; i++) { const x = mix[i]; l[i] += x * gl; r[i] += x * gr; wet[i] += x * lv.gain; }
    }
    this.bus.run(L);   // the room, the DC blocker, the gain, the limiter
    [l, r] = this.bus.views(L);
    for (let ch = 0; ch < chans; ch++) out[ch].set(ch ? r : l);
  }
}
registerProcessor('kit', KitProcessor);
