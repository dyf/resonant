/**
 * What a string instrument's pickups go through: an amp, as signal processing after the simulation. The same
 * code runs wherever the samples are made (a CPU thread, or the page for the GPU's), so both engines sound alike.
 *
 *   bass     the pickups' resonance with the cable (a resonant low-pass: the tone knob), a preamp that saturates
 *            smoothly as it is driven, a cabinet (high-pass 40 Hz, low-pass 4 kHz)
 *   guitar   the pickups' resonance; a tight, mid-pushed input (a high-pass, a mid boost, as a drive pedal does);
 *            two gain stages, clipping softly then harder and a little asymmetrically, run at twice the rate so
 *            their harmonics don't fold back; a tone stack (bass, mids, treble); a 4x12 cabinet (the speakers'
 *            low resonance, their presence peak, a steep roll-off above 5 kHz)
 */
export class StringAmp {
  constructor(fs, kind = 'bass') { this.fs = fs; this.kind = kind; this.z = new Float64Array(40); this.set({}); }

  set(p) {
    const fs = this.fs;
    this.p = { ...this.p, ...p };
    if (this.kind === 'bass') {
      const { tone = 0.6, drive = 0.2 } = this.p;
      this.chain = {
        pre: [lp(fs, 700 * 8 ** tone, 0.9 + 0.8 * tone)],
        g: 1 + 14 * drive * drive, bias: 0.15 * drive, stages: 1,
        post: [hp(fs, 40, 0.7), lp(fs, 4000, 0.7)],
      };
    } else {
      const { tone = 0.55, drive = 0.6, mid = 0.5 } = this.p, F = 2 * fs;
      this.chain = {
        pre: [lp(fs, 2500 + 3500 * tone, 1.6), hp(fs, 90 + 60 * drive, 0.7), peak(fs, 750, 0.8, 9 * drive)],
        os: [lp(F, 0.22 * F, 0.6), lp(F, 0.22 * F, 1.3)],   // around the clipping, at twice the rate
        g: 0.8 + 400 * drive ** 2.5, bias: 0.12, stages: 2,
        post: [shelfLo(fs, 120, 3 - 6 * mid), peak(fs, 650, 0.7, 10 * (mid - 0.5)), shelfHi(fs, 3000, -6 + 12 * tone),
          hp(fs, 75, 0.7), peak(fs, 110, 1.2, 4), peak(fs, 2600, 1.5, 3), lp(fs, 5200, 0.9), lp(fs, 6500, 0.6)],
      };
    }
    this.inGain = this.p.inGain ?? 1;
    const { g, bias, stages } = this.chain;
    // about the same level whatever the drive: a clipped stage's level grows like tanh of its gain
    // about the same level whatever the drive (a clean amp is quieter than a clipping one: made up, in part)
    this.post = stages === 1 ? 0.6 / Math.tanh(g * 0.6) : 0.4 * (1 + 3 * (1 - (this.p.drive ?? 0.6)) ** 2);
    this.b0 = Math.tanh(bias);
  }

  reset() { this.z.fill(0); }

  /** Process x in place. */
  run(x) {
    const c = this.chain, z = this.z, n = x.length;
    let zi = 0;
    const stage = (v, f) => { const y = f.b0 * v + z[zi]; z[zi] = f.b1 * v - f.a1 * y + z[zi + 1]; z[zi + 1] = f.b2 * v - f.a2 * y; zi += 2; return y; };
    for (let i = 0; i < n; i++) {
      zi = 0;
      let v = x[i] * this.inGain;
      for (const f of c.pre) v = stage(v, f);
      if (c.stages === 1) v = this.post * (Math.tanh(c.g * v + c.bias) - this.b0);
      else {
        // twice the rate: the sample and a zero (the low-passes fill in), clip, low-pass, keep every other;
        // both sub-samples go through the same filters' state, one after the other
        const z0 = zi;
        let out = 0;
        for (let k = 0; k < 2; k++) {
          zi = z0;
          let u = stage(k === 0 ? 2 * v : 0, c.os[0]);
          u = Math.tanh(c.g * u);                                   // the first stage: soft
          u = Math.tanh(1.8 * u + c.bias) - this.b0;                // the second: harder, a little lopsided
          u = stage(u, c.os[1]);
          if (k === 0) out = u;
        }
        zi = z0 + 4;
        v = this.post * out;
      }
      for (const f of c.post) v = stage(v, f);
      x[i] = v;
    }
    return x;
  }
}
export { StringAmp as BassAmp };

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
