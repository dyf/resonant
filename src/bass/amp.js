/**
 * The bass's signal after the pickups: the pickups' own resonance with the cable (a resonant low-pass, its corner
 * set by the tone knob), a preamp that saturates smoothly as it is driven, and a cabinet (a high-pass at 40 Hz,
 * a low-pass at 4 kHz). The same code runs wherever the bass's samples are made (a CPU thread, or the page for
 * the GPU's), so both engines sound alike.
 */
export class BassAmp {
  constructor(fs) { this.fs = fs; this.set({ tone: 0.6, drive: 0.2 }); this.z = new Float64Array(8); }
  /** tone 0 (dark) .. 1 (bright); drive 0 (clean) .. 1 (driven). */
  set({ tone = 0.6, drive = 0.2 }) {
    const fs = this.fs;
    this.lp = biquadLP(fs, 700 * 8 ** tone, 0.9 + 0.8 * tone);   // the pickup and cable: 700 Hz .. 5.6 kHz, a little peaked
    this.hp = biquadHP(fs, 40, 0.7);
    this.cab = biquadLP(fs, 4000, 0.7);
    this.pre = 1 + 14 * drive * drive;                               // into the saturation
    this.post = 1 / Math.tanh(this.pre * 0.6) * 0.6;                 // about the same level, clean or driven
    this.bias = 0.15 * drive;                                        // a little even-harmonic asymmetry when driven
  }
  /** Process x in place. */
  run(x) {
    const z = this.z, { lp, hp, cab, pre, post, bias } = this, b0 = Math.tanh(bias);
    for (let i = 0; i < x.length; i++) {
      let v = x[i];
      // pickup + cable (direct form II transposed)
      let y = lp.b0 * v + z[0]; z[0] = lp.b1 * v - lp.a1 * y + z[1]; z[1] = lp.b2 * v - lp.a2 * y; v = y;
      v = post * (Math.tanh(pre * v + bias) - b0);
      y = hp.b0 * v + z[2]; z[2] = hp.b1 * v - hp.a1 * y + z[3]; z[3] = hp.b2 * v - hp.a2 * y; v = y;
      y = cab.b0 * v + z[4]; z[4] = cab.b1 * v - cab.a1 * y + z[5]; z[5] = cab.b2 * v - cab.a2 * y;
      x[i] = y;
    }
    return x;
  }
  reset() { this.z.fill(0); }
}

function biquadLP(fs, f, Q) {
  const w = (2 * Math.PI * Math.min(f, 0.45 * fs)) / fs, a = Math.sin(w) / (2 * Q), c = Math.cos(w), a0 = 1 + a;
  return { b0: (1 - c) / 2 / a0, b1: (1 - c) / a0, b2: (1 - c) / 2 / a0, a1: (-2 * c) / a0, a2: (1 - a) / a0 };
}
function biquadHP(fs, f, Q) {
  const w = (2 * Math.PI * f) / fs, a = Math.sin(w) / (2 * Q), c = Math.cos(w), a0 = 1 + a;
  return { b0: (1 + c) / 2 / a0, b1: -(1 + c) / a0, b2: (1 + c) / 2 / a0, a1: (-2 * c) / a0, a2: (1 - a) / a0 };
}
