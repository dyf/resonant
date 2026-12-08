/**
 * Streaming sample-rate converter, for when the simulation runs at a different
 * rate from the sound card. Windowed-sinc (Kaiser) interpolation from a
 * precomputed polyphase table; the passband ends just below the lower of the
 * two Nyquist frequencies.
 *
 *   const rs = new Resampler(40000, 48000);
 *   const out = rs.push(input);      // as many output samples as the input allows
 *
 * push() returns a view of an internal buffer, valid until the next push (the
 * audio thread calls it every block, so it allocates nothing once warmed up).
 */
const TAPS = 32, PHASES = 256, BETA = 8;

function bessel0(x) { let s = 1, t = 1; for (let k = 1; k < 30; k++) { t *= (x / (2 * k)) ** 2; s += t; } return s; }

export class Resampler {
  constructor(inRate, outRate) {
    this.inRate = inRate; this.outRate = outRate; this.same = inRate === outRate;
    this.step = inRate / outRate;                    // input samples per output sample
    const cut = 0.95 * Math.min(1, outRate / inRate); // cutoff relative to the input Nyquist
    // table[p][t]: weight of input sample (n - TAPS/2 + 1 + t) for an output at n + p / PHASES
    this.table = new Float32Array((PHASES + 1) * TAPS);
    const i0b = bessel0(BETA);
    for (let p = 0; p <= PHASES; p++) {
      const frac = p / PHASES;
      let sum = 0;
      for (let t = 0; t < TAPS; t++) {
        const x = t - (TAPS / 2 - 1) - frac;            // distance from the output point, in input samples
        const sinc = x === 0 ? 1 : Math.sin(Math.PI * cut * x) / (Math.PI * cut * x);
        const w = bessel0(BETA * Math.sqrt(Math.max(0, 1 - (x / (TAPS / 2)) ** 2))) / i0b;
        const v = cut * sinc * w;
        this.table[p * TAPS + t] = v; sum += v;
      }
      for (let t = 0; t < TAPS; t++) this.table[p * TAPS + t] /= sum;   // unity gain at DC
    }
    // hist[0, len): the input still needed (zeros before the first real input); pos: the next output position in it
    this.hist = new Float32Array(1024); this.len = TAPS; this.pos = TAPS;
    this.out = new Float32Array(1024);
  }

  push(x) {
    if (this.same) return x;
    if (this.len + x.length > this.hist.length) { const h = new Float32Array(2 * (this.len + x.length)); h.set(this.hist.subarray(0, this.len)); this.hist = h; }
    const all = this.hist; all.set(x, this.len); this.len += x.length;
    const most = Math.ceil(x.length / this.step) + 2;
    if (most > this.out.length) this.out = new Float32Array(2 * most);
    const out = this.out, T = this.table, last = this.len - TAPS / 2;
    let pos = this.pos, no = 0;
    while (pos + TAPS / 2 - 1 < last) {
      const n = Math.floor(pos), f = (pos - n) * PHASES, p = Math.floor(f), a = f - p;
      const r0 = p * TAPS, r1 = r0 + TAPS, base = n - (TAPS / 2 - 1);
      let s = 0;
      for (let t = 0; t < TAPS; t++) {
        const i = base + t;
        if (i >= 0) s += all[i] * (T[r0 + t] + a * (T[r1 + t] - T[r0 + t]));
      }
      out[no++] = s; pos += this.step;
    }
    // keep enough history for the next call
    const keep = Math.max(0, Math.floor(pos) - (TAPS - 1));
    all.copyWithin(0, keep, this.len); this.len -= keep; this.pos = pos - keep;
    return out.subarray(0, no);
  }
}
