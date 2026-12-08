/**
 * A look-ahead peak limiter, stereo-linked: the signal is delayed by `ahead` seconds, and the gain it needs to stay
 * under the ceiling is known that far in advance (the smallest needed over the window, kept by a monotonic queue),
 * so it can glide down in time instead of clipping; it recovers over `release`. A last soft knee above 0.97 catches
 * what rounding leaves. Gain reduction is reported for tests and the meter.
 */
export class Limiter {
  constructor(sr, { ahead = 0.003, release = 0.15, ceiling = 0.89 } = {}) {
    const L = Math.max(1, Math.round(ahead * sr));
    this.L = L; this.ceiling = ceiling;
    this.dl = [new Float32Array(L), new Float32Array(L)]; this.di = 0;   // L samples of delay
    // the window's needed gains: a queue of (gain, sample index), increasing gains
    this.qg = new Float32Array(L + 2); this.qt = new Float64Array(L + 2); this.qh = 0; this.qn = 0; this.t = 0;
    this.g = 1;
    this.att = 1 - Math.exp(-3 / L);                       // most of the way there within the look-ahead
    this.rel = 1 - Math.exp(-1 / (release * sr));
    this.minGain = 1;
  }
  /** l, r in place. */
  run(l, r) {
    const { L, dl, qg, qt } = this, Q = qg.length;
    for (let i = 0; i < l.length; i++) {
      const a = l[i], b = r[i], pk = Math.max(Math.abs(a), Math.abs(b));
      const need = pk > this.ceiling ? this.ceiling / pk : 1, t = this.t++;
      // push: drop queued gains no smaller than this one (they can never be the window's minimum again)
      while (this.qn > 0 && qg[(this.qh + this.qn - 1) % Q] >= need) this.qn--;
      qg[(this.qh + this.qn) % Q] = need; qt[(this.qh + this.qn) % Q] = t; this.qn++;
      while (qt[this.qh] <= t - L - 1) { this.qh = (this.qh + 1) % Q; this.qn--; }
      const target = qg[this.qh];
      this.g += (target - this.g) * (target < this.g ? this.att : this.rel);
      if (this.g < this.minGain) this.minGain = this.g;
      // the delayed sample, at the gain worked out for it
      const j = this.di, y0 = dl[0][j] * this.g, y1 = dl[1][j] * this.g;
      dl[0][j] = a; dl[1][j] = b; this.di = (j + 1) % L;
      l[i] = knee(y0); r[i] = knee(y1);
    }
  }
}
const knee = (x) => { const a = Math.abs(x); return a < 0.97 ? x : Math.sign(x) * (0.97 + 0.03 * Math.tanh((a - 0.97) / 0.03)); };
