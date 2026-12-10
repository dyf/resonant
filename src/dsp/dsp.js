/**
 * The signal processing after the simulation, run in WebAssembly (src/dsp/dsp.c, built into the engine's module):
 *
 *   Pickup     a grid instrument's pickup: displacement, velocity or acceleration (differences), times a gain
 *   StringAmp  a bass's or guitar's amp (filters designed here, at control rate; the per-sample work in C)
 *   Resampler  the simulation rate to the sound card's (windowed sinc; its table made here)
 *   Limiter    the look-ahead peak limiter
 *   Bus        the master bus: the room, a DC blocker, the gain, the limiter
 *
 * Each lives on the instance's heap (src/engine/heap.js), with its own scratch for samples that come from
 * JavaScript; samples already in the instance's memory are worked on where they are.
 */
import { heapAlloc } from '../engine/heap.js';

const SCRATCH = 4096;

class Native {
  constructor(instance, bytes, scratch = SCRATCH) {
    this.x = instance.exports;
    this.ptr = heapAlloc(instance, this, ((bytes + 15) & ~15) + 4 * scratch);
    if (!this.ptr) throw new Error('dsp: out of memory');
    this.sp = this.ptr + ((bytes + 15) & ~15); this.scap = scratch;
  }
  get mem() { return this.x.memory.buffer; }
  f32(ptr, n) { return new Float32Array(this.mem, ptr, n); }
  /** fn(ptr, n) over x, in place: where it is when x is in the instance's memory, else through the scratch. */
  inPlace(x, fn) {
    if (x.buffer === this.mem) { fn(x.byteOffset, x.length); return x; }
    for (let i = 0; i < x.length; i += this.scap) {
      const n = Math.min(this.scap, x.length - i), s = this.f32(this.sp, n);
      s.set(x.subarray(i, i + n)); fn(this.sp, n); x.set(this.f32(this.sp, n), i);
    }
    return x;
  }
}

/** spec.output's pickup as numbers the worklet can be sent: kind 0..2, the gain at rate fs. */
export function pickupGain({ kind, gain, ref }, fs) { return gain * (fs / ref) ** kind; }

export class Pickup extends Native {
  constructor(instance, kind, g) { super(instance, instance.exports.dsp_pickup_size()); this.set(kind, g); }
  set(kind, g) { this.kind = kind; this.g = g; this.x.dsp_pickup_init(this.ptr, kind, g); }
  run(x) { return this.inPlace(x, (p, n) => this.x.dsp_pickup_run(this.ptr, p, n)); }
}

/**
 * What a string instrument's pickups go through: an amp.
 *
 *   bass     the pickups' resonance with the cable (a resonant low-pass: the tone knob), a preamp that saturates
 *            smoothly as it is driven, a cabinet (high-pass 40 Hz, low-pass 4 kHz)
 *   guitar   the pickups' resonance; a tight, mid-pushed input (a high-pass, a mid boost, as a drive pedal does);
 *            two gain stages, clipping softly then harder and a little asymmetrically, run at twice the rate so
 *            their harmonics don't fold back; a tone stack (bass, mids, treble); a 4x12 cabinet (the speakers'
 *            low resonance, their presence peak, a steep roll-off above 5 kHz)
 */
export class StringAmp extends Native {
  constructor(instance, fs, kind = 'bass') { super(instance, instance.exports.dsp_amp_size()); this.fs = fs; this.kind = kind; this.out = 1; this.reset(); this.set({}); }
  /** Knobs: tone, drive, mid, inGain; out: a gain after the amp. */
  set(p, out = this.out) {
    this.p = { ...this.p, ...p }; this.out = out;
    const c = ampDesign(this.fs, this.kind, this.p);
    this.x.dsp_amp_cfg(this.ptr, c.pre.length, c.os.length, c.post.length, c.stages, c.g, c.bias, c.level, this.p.inGain ?? 1, out);
    [...c.pre, ...c.os, ...c.post].forEach((f, k) => this.x.dsp_amp_bq(this.ptr, k, f.b0, f.b1, f.b2, f.a1, f.a2));
  }
  reset() { this.x.dsp_amp_reset(this.ptr); }
  /** x in place (and returned). */
  run(x) { return this.inPlace(x, (p, n) => this.x.dsp_amp_run(this.ptr, p, n)); }
}

/** About the most an amp with knobs p turns a quiet signal up (a bound, for telling when a voice is silent). */
export function ampGain(kind, p) {
  const c = ampDesign(48000, kind, p);
  return 2 * (p.inGain ?? 1) * c.g * c.level * (c.stages === 2 ? 1.8 : 1);
}

export function ampDesign(fs, kind, p) {
    let c;
    if (kind === 'bass') {
      const { tone = 0.6, drive = 0.2 } = p;
      c = { pre: [lp(fs, 700 * 8 ** tone, 0.9 + 0.8 * tone)], os: [], g: 1 + 14 * drive * drive, bias: 0.15 * drive, stages: 1,
        post: [hp(fs, 40, 0.7), lp(fs, 4000, 0.7)] };
    } else {
      const { tone = 0.55, drive = 0.6, mid = 0.5 } = p, F = 2 * fs;
      c = {
        pre: [lp(fs, 2500 + 3500 * tone, 1.6), hp(fs, 90 + 60 * drive, 0.7), peak(fs, 750, 0.8, 9 * drive)],
        os: [lp(F, 0.22 * F, 0.6), lp(F, 0.22 * F, 1.3)],   // around the clipping, at twice the rate
        g: 0.8 + 400 * drive ** 2.5, bias: 0.12, stages: 2,
        post: [shelfLo(fs, 120, 3 - 6 * mid), peak(fs, 650, 0.7, 10 * (mid - 0.5)), shelfHi(fs, 3000, -6 + 12 * tone),
          hp(fs, 75, 0.7), peak(fs, 110, 1.2, 4), peak(fs, 2600, 1.5, 3), lp(fs, 5200, 0.9), lp(fs, 6500, 0.6)],
      };
    }
    // about the same level whatever the drive (a clean amp is quieter than a clipping one: made up, in part)
    c.level = c.stages === 1 ? 0.6 / Math.tanh(c.g * 0.6) : 0.4 * (1 + 3 * (1 - (p.drive ?? 0.6)) ** 2);
    return c;
}

// biquads (RBJ cookbook), normalised
function norm(b0, b1, b2, a0, a1, a2) { return { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }; }
const W = (fs, f) => (2 * Math.PI * Math.min(f, 0.45 * fs)) / fs;
function lp(fs, f, Q) { const w = W(fs, f), a = Math.sin(w) / (2 * Q), c = Math.cos(w); return norm((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + a, -2 * c, 1 - a); }
function hp(fs, f, Q) { const w = W(fs, f), a = Math.sin(w) / (2 * Q), c = Math.cos(w); return norm((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + a, -2 * c, 1 - a); }
function peak(fs, f, Q, dB) { const w = W(fs, f), a = Math.sin(w) / (2 * Q), c = Math.cos(w), A = 10 ** (dB / 40); return norm(1 + a * A, -2 * c, 1 - a * A, 1 + a / A, -2 * c, 1 - a / A); }
function shelfLo(fs, f, dB) {
  const w = W(fs, f), c = Math.cos(w), A = 10 ** (dB / 40), a = Math.sin(w) / Math.SQRT2, s = 2 * Math.sqrt(A) * a;
  return norm(A * ((A + 1) - (A - 1) * c + s), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - s), (A + 1) + (A - 1) * c + s, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - s);
}
function shelfHi(fs, f, dB) {
  const w = W(fs, f), c = Math.cos(w), A = 10 ** (dB / 40), a = Math.sin(w) / Math.SQRT2, s = 2 * Math.sqrt(A) * a;
  return norm(A * ((A + 1) + (A - 1) * c + s), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - s), (A + 1) - (A - 1) * c + s, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - s);
}

/**
 * Streaming sample-rate converter, for when the simulation runs at a different rate from the sound card.
 * Windowed-sinc (Kaiser) interpolation from a polyphase table; the passband ends just below the lower of the two
 * Nyquist frequencies. push(x) returns a view of an internal buffer, valid until the next push.
 */
const TAPS = 32, PHASES = 256, BETA = 8;
function bessel0(x) { let s = 1, t = 1; for (let k = 1; k < 30; k++) { t *= (x / (2 * k)) ** 2; s += t; } return s; }
export function resampleTable(inRate, outRate) {
  const cut = 0.95 * Math.min(1, outRate / inRate), table = new Float32Array((PHASES + 1) * TAPS), i0b = bessel0(BETA);
  for (let p = 0; p <= PHASES; p++) {
    const frac = p / PHASES;
    let sum = 0;
    for (let t = 0; t < TAPS; t++) {
      const x = t - (TAPS / 2 - 1) - frac;            // distance from the output point, in input samples
      const sinc = x === 0 ? 1 : Math.sin(Math.PI * cut * x) / (Math.PI * cut * x);
      const w = bessel0(BETA * Math.sqrt(Math.max(0, 1 - (x / (TAPS / 2)) ** 2))) / i0b;
      const v = cut * sinc * w;
      table[p * TAPS + t] = v; sum += v;
    }
    for (let t = 0; t < TAPS; t++) table[p * TAPS + t] /= sum;   // unity gain at DC
  }
  return table;
}
const UP_MAX = 8;   // the most output samples per input sample
export class Resampler extends Native {
  constructor(instance, inRate, outRate) {
    const inMax = instance.exports.dsp_rs_in_max();
    super(instance, instance.exports.dsp_rs_size(), inMax * (1 + UP_MAX) + 8);
    Object.assign(this, { inMax, buf: new Float32Array(1024) });
    this.setRates(inRate, outRate);
  }
  /** Start again at other rates (in place: nothing new on the heap). */
  setRates(inRate, outRate) {
    if (outRate > UP_MAX * inRate) throw new Error(`resampler: ${inRate} to ${outRate} is too far up`);
    Object.assign(this, { inRate, outRate, step: inRate / outRate, same: inRate === outRate });
    this.x.dsp_rs_init(this.ptr, this.step);
    if (!this.same) this.f32(this.x.dsp_rs_table(this.ptr), (PHASES + 1) * TAPS).set(resampleTable(inRate, outRate));
  }
  push(x) {
    if (this.same) return x;
    const most = Math.ceil(x.length / this.step) + 4 * Math.ceil(x.length / this.inMax + 1);
    if (most > this.buf.length) this.buf = new Float32Array(2 * most);
    const inside = x.buffer === this.mem, ip = this.sp, op = this.sp + 4 * this.inMax;
    let no = 0;
    for (let i = 0; i < x.length; i += this.inMax) {
      const n = Math.min(this.inMax, x.length - i);
      let p = x.byteOffset + 4 * i;
      if (!inside) { this.f32(ip, n).set(x.subarray(i, i + n)); p = ip; }
      const got = this.x.dsp_rs_push(this.ptr, p, n, op);
      this.buf.set(this.f32(op, got), no); no += got;
    }
    return this.buf.subarray(0, no);
  }
}

/**
 * A look-ahead peak limiter, stereo-linked: the signal is delayed by `ahead` seconds, and the gain it needs to stay
 * under the ceiling is known that far in advance (the smallest needed over the window), so it can glide down in time
 * instead of clipping; it recovers over `release`. A last soft knee above 0.97 catches what rounding leaves.
 */
export class Limiter extends Native {
  constructor(instance, sr, { ahead = 0.003, release = 0.15, ceiling = 0.89 } = {}, at = null) {
    super(instance, at ? 0 : instance.exports.dsp_lim_size(), 2 * SCRATCH);
    this.lim = at ?? this.ptr;
    const L = Math.max(1, Math.round(ahead * sr));
    this.L = this.x.dsp_lim_init(this.lim, L, ceiling, 1 - Math.exp(-3 / L), 1 - Math.exp(-1 / (release * sr)));
  }
  get g() { return this.x.dsp_lim_gain(this.lim); }
  get minGain() { return this.x.dsp_lim_min(this.lim, 0); }
  set minGain(_v) { this.x.dsp_lim_min(this.lim, 1); }
  /** l, r in place. */
  run(l, r) {
    for (let i = 0; i < l.length; i += SCRATCH) {
      const n = Math.min(SCRATCH, l.length - i), a = this.f32(this.sp, n), b = this.f32(this.sp + 4 * SCRATCH, n);
      a.set(l.subarray(i, i + n)); b.set(r.subarray(i, i + n));
      this.x.dsp_lim_run(this.lim, this.sp, this.sp + 4 * SCRATCH, n);
      l.set(this.f32(this.sp, n), i); r.set(this.f32(this.sp + 4 * SCRATCH, n), i);
    }
  }
}

/** The master bus: l, r and wet are its own buffers (fill them, then run). */
export class Bus extends Native {
  constructor(instance, sr, block = 1024) {
    super(instance, instance.exports.dsp_bus_size(), 3 * block);
    this.block = block; this.x.dsp_bus_init(this.ptr, sr);
    this.limiter = new Limiter(instance, sr, {}, this.x.dsp_bus_lim(this.ptr));
  }
  set(gain, send) { this.x.dsp_bus_set(this.ptr, gain, send); }
  /** Views of the three buffers, n long (valid until the instance's memory grows). */
  views(n) {
    if (n > this.block) throw new Error('dsp: block too long');
    const b = this.block;
    return [this.f32(this.sp, n), this.f32(this.sp + 4 * b, n), this.f32(this.sp + 8 * b, n)];
  }
  run(n) { this.x.dsp_bus_run(this.ptr, this.sp, this.sp + 4 * this.block, this.sp + 8 * this.block, n); }
}
