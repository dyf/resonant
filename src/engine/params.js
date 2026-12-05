/**
 * The parameter block shared by both backends. Its byte layout is identical in
 * the WGSL uniform struct and the C struct:
 *   hit[16]  four hits: x, y, width, peak force per step
 *   ht[16]   four hits: start step (relative to this batch), duration in steps
 *   steps K mk seed  (u32)
 *   fx fy fdamp frad pl0 pl1 rb0 rb1 edec  (f32)  finger and display
 *   ...instrument parameters (f32)
 */
export const ENGINE_U32 = ['steps', 'K', 'mk', 'seed'];
export const ENGINE_F32 = ['fx', 'fy', 'fdamp', 'frad', 'pl0', 'pl1', 'rb0', 'rb1', 'edec'];
export const ENGINE = {
  pressForce: 0.007,   // finger press, per audio-rate step
  rubForce: 0.004,     // finger rub noise
  pressTime: 0.006,    // seconds for a press to settle
  rubDecay: 0.06,      // seconds for rub energy to fade
  glowTime: 0.06,      // seconds for the vibration glow to fade
  fingerRadius: 0.05,  // in instrument radii
};

export function layout(spec) {
  const names = [...ENGINE_U32, ...ENGINE_F32, ...spec.params];
  const words = 32 + names.length;
  return { names, size: Math.ceil((words * 4) / 16) * 16, off: Object.fromEntries(names.map((n, i) => [n, 32 + i])) };
}

/** Excitation state: hits, finger, mic. Positions are in grid cells. */
export function makeExcitation() {
  return { hits: [], finger: false, fpos: [0, 0], frad: 2, press: 0, rub: 0, mk: 0, seed: 1, samp: 0 };
}

/**
 * Fill the parameter block for the next batch of `k` audio samples, then
 * advance the excitation state by k samples.
 */
export function packParams(spec, lay, ex, P, K, k, fs, f32, u32) {
  f32.fill(0);
  for (let h = 0; h < 4; h++) {
    const x = ex.hits[h];
    if (x) {
      const steps = x.durS * K;
      f32.set([x.x, x.y, Math.max(0.7, x.w), (x.amp / K) * 2 / steps], h * 4);
      f32.set([(x.startS - ex.samp) * K, steps], 16 + h * 4);
    } else f32.set([-1e9, 1], 16 + h * 4);
  }
  const O = lay.off;
  ex.seed = (ex.seed * 1664525 + 1013904223) >>> 0;
  u32[O.steps] = k * K; u32[O.K] = K; u32[O.mk] = ex.mk; u32[O.seed] = ex.seed;
  const { press1, rub1 } = fingerAfter(ex, k, fs);
  f32[O.fx] = ex.fpos[0]; f32[O.fy] = ex.fpos[1];
  f32[O.fdamp] = ex.finger ? spec.finger.damp / K : 0; f32[O.frad] = ex.frad;
  f32[O.pl0] = (ENGINE.pressForce * ex.press) / (K * K); f32[O.pl1] = (ENGINE.pressForce * press1) / (K * K);
  f32[O.rb0] = (ENGINE.rubForce * ex.rub) / K ** 1.5; f32[O.rb1] = (ENGINE.rubForce * rub1) / K ** 1.5;
  f32[O.edec] = Math.exp(-1 / (ENGINE.glowTime * fs * K));
  for (const n of spec.params) f32[O[n]] = P[n];
  advance(ex, k, fs);
}

function fingerAfter(ex, k, fs) {
  const on = ex.finger ? 1 : 0;
  return { press1: on + (ex.press - on) * Math.exp(-k / (ENGINE.pressTime * fs)), rub1: ex.rub * Math.exp(-k / (ENGINE.rubDecay * fs)) };
}

/** Move the excitation k samples on: finger press and rub settle, finished hits are dropped. */
export function advance(ex, k, fs) {
  const { press1, rub1 } = fingerAfter(ex, k, fs);
  ex.press = press1; ex.rub = rub1; ex.samp += k;
  ex.hits = ex.hits.filter((h) => h.startS + h.durS > ex.samp - 1);
}

/** Is the finger touching, or still settling or ringing from a rub? */
export const fingerActive = (ex) => ex.finger || ex.press > 1e-4 || ex.rub > 1e-4;

/** Add a hit; keeps at most four. `h` is {x, y, w, amp, durS} in grid units. */
export function addHit(ex, h, startS) {
  ex.hits.push({ ...h, startS });
  if (ex.hits.length > 4) ex.hits.shift();
}

/** Output stage: displacement or acceleration at the mic, times the instrument's gain. */
export function makeOutput(spec) {
  let a1 = 0, a2 = 0;
  const accel = spec.output.pickup === 'acceleration', g = spec.output.gain;
  return (x) => {
    const o = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) { const v = x[i]; o[i] = (accel ? v - 2 * a1 + a2 : v) * g; a2 = a1; a1 = v; }
    return o;
  };
}
