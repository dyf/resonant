/**
 * The parameter block shared by both backends. Its byte layout is identical in
 * the WGSL uniform struct and the C struct:
 *   hit[16]  four hits: x, y, width, peak force per step (a stick's: how hard, 0 to 1)
 *   ht[16]   four hits: start step (relative to this batch), duration in steps
 *   steps K mk seed  (u32)
 *   fx fy fdamp frad pl0 pl1 rb0 rb1 edec  (f32)  finger and display
 *   az0 av0 aT aw ah  (f32)  actuator (a hi-hat rod): position and speed at the batch start,
 *                    target, approach rate (critically damped), step length in seconds
 *   ...instrument parameters (f32)
 */
export const ENGINE_U32 = ['steps', 'K', 'mk', 'seed'];
export const ENGINE_F32 = ['fx', 'fy', 'fdamp', 'frad', 'pl0', 'pl1', 'rb0', 'rb1', 'edec', 'az0', 'av0', 'aT', 'aw', 'ah'];
/**
 * Forces and per-step losses are defined per step at 48 kHz with one step per
 * sample. stepScale(K, fs) is how many steps a 48 kHz sample is split into at
 * another simulation rate, so the physics (pitch, decay, how hard a hit lands)
 * does not depend on the simulation rate or the steps per sample.
 */
export const REF_RATE = 48000;
export const stepScale = (K, fs) => (K * fs) / REF_RATE;

export const ENGINE = {
  pressForce: 0.007,   // finger press, per audio-rate step
  rubForce: 0.004,     // finger rub noise
  pressTime: 0.006,    // seconds for a press to settle
  rubDecay: 0.06,      // seconds for rub energy to fade
  glowTime: 0.06,      // seconds for the vibration glow to fade
  fingerRadius: 0.05,  // in instrument radii
};

export function layout(spec) {
  const names = [...ENGINE_U32, ...ENGINE_F32, ...spec.params, ...(spec.ramps ?? []).map(rampName)];
  const words = 32 + names.length;
  return { names, size: Math.ceil((words * 4) / 16) * 16, off: Object.fromEntries(names.map((n, i) => [n, 32 + i])) };
}

/**
 * Ramps: an instrument's spec.ramps names parameters that change smoothly through a batch rather than at its
 * start (a bend, a slide, a tuning knob turned while it rings). The block carries each one's value at the
 * batch's start and its change per step; the update reads $name as their sum at its step, on both engines.
 * A ramp runs in samples, from where the parameter was to its new value over `over` seconds, whatever the
 * batches: the GPU and the CPU, batching differently, follow the same line.
 */
export const RAMP_TIME = 0.03;   // s: a control turned while the instrument rings glides this long
export const rampName = (n) => `${n}_step`;
const rampAt = (r, t) => (t >= r.t1 ? r.to : t <= r.t0 ? r.from : r.from + ((r.to - r.from) * (t - r.t0)) / (r.t1 - r.t0));
/**
 * New parameters P for an instrument (prev: the ones before): the ramped ones glide from where they are to P's
 * values over `over` seconds (fs: the simulation rate); a new step count (stepsChanged) jumps (the units change).
 */
export function rampTo(ex, spec, P, prev, fs, stepsChanged = false, over = RAMP_TIME) {
  if (!spec.ramps) return;
  const old = ex.ramps ?? {};
  ex.ramps = {};
  for (const n of spec.ramps) {
    const from = stepsChanged || !prev ? P[n] : old[n] ? rampAt(old[n], ex.samp) : prev[n];
    ex.ramps[n] = { from, to: P[n], t0: ex.samp, t1: ex.samp + Math.max(1, Math.round(over * fs)) };
  }
}

/** Excitation state: hits, finger, mic. Positions are in grid cells. */
export function makeExcitation() {
  // act: an actuator moving towards T, critically damped at rate w (1/s); z, v in displacement units and per second
  return { hits: [], finger: false, fpos: [0, 0], frad: 2, press: 0, rub: 0, mk: 0, seed: 1, samp: 0, act: { z: 0, v: 0, T: 0, w: 0 } };
}

/**
 * Fill the parameter block for the next batch of `k` audio samples, then
 * advance the excitation state by k samples.
 */
export function packParams(spec, lay, ex, P, K, k, fs, f32, u32) {
  f32.fill(0);
  // a stick stays in the place it landed in (its state is kept there from batch to batch: src/engine/stick.js)
  if (spec.stick) {
    for (let h = 0; h < 4; h++) f32.set([-1e9, 1], 16 + h * 4);
    for (const x of ex.hits) {
      f32.set([x.x, x.y, Math.max(0.6, x.w), x.amp], x.slot * 4);
      f32.set([(x.startS - ex.samp) * K, x.durS * K], 16 + x.slot * 4);
    }
  } else for (let h = 0; h < 4; h++) {
    const x = ex.hits[h];
    if (x) {
      const steps = x.durS * K;
      f32.set([x.x, x.y, Math.max(0.7, x.w), (x.amp / stepScale(K, fs)) * 2 / steps], h * 4);
      f32.set([(x.startS - ex.samp) * K, steps], 16 + h * 4);
    } else f32.set([-1e9, 1], 16 + h * 4);
  }
  const O = lay.off;
  ex.seed = (ex.seed * 1664525 + 1013904223) >>> 0;
  u32[O.steps] = k * K; u32[O.K] = K; u32[O.mk] = ex.mk; u32[O.seed] = ex.seed;
  const { press1, rub1 } = fingerAfter(ex, k, fs);
  f32[O.fx] = ex.fpos[0]; f32[O.fy] = ex.fpos[1];
  const r = stepScale(K, fs), push = spec.finger.push ?? 1;
  f32[O.fdamp] = ex.finger ? spec.finger.damp / r : 0; f32[O.frad] = ex.frad;
  f32[O.pl0] = (ENGINE.pressForce * push * ex.press) / (r * r); f32[O.pl1] = (ENGINE.pressForce * push * press1) / (r * r);
  f32[O.rb0] = (ENGINE.rubForce * push * ex.rub) / r ** 1.5; f32[O.rb1] = (ENGINE.rubForce * push * rub1) / r ** 1.5;
  f32[O.edec] = Math.exp(-1 / (ENGINE.glowTime * fs * K));
  const a = ex.act ?? { z: 0, v: 0, T: 0, w: 0 };
  f32[O.az0] = a.z; f32[O.av0] = a.v; f32[O.aT] = a.T; f32[O.aw] = a.w; f32[O.ah] = 1 / (fs * K);
  for (const n of spec.params) f32[O[n]] = P[n];
  // ramped parameters: their value at the batch's start, and a step's change towards their value at its end
  for (const n of spec.ramps ?? []) {
    const r = ex.ramps?.[n], v0 = r ? rampAt(r, ex.samp) : P[n], v1 = r ? rampAt(r, ex.samp + k) : P[n];
    f32[O[n]] = v0; f32[O[rampName(n)]] = (v1 - v0) / (k * K);
  }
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
  if (ex.act) Object.assign(ex.act, actuatorAt(ex.act, k / fs));
  ex.hits = ex.hits.filter((h) => h.startS + h.durS > ex.samp - 1);
}

/** The actuator t seconds on: z = T + (A + B t) e^(-w t), A = z0 - T, B = v0 + w A (the kernels use the same form). */
export function actuatorAt(a, t) {
  const A = a.z - a.T, B = a.v + a.w * A, e = Math.exp(-a.w * t);
  return { z: a.T + (A + B * t) * e, v: (B - a.w * (A + B * t)) * e };
}

/** Is the finger touching, or still settling or ringing from a rub? */
export const fingerActive = (ex) => ex.finger || ex.press > 1e-4 || ex.rub > 1e-4;

/** Add a hit; keeps at most four. `h` is {x, y, w, amp, durS} in grid units. */
export function addHit(ex, h, startS) {
  if (ex.hits.length > 3) ex.hits.shift();
  const slot = [0, 1, 2, 3].find((i) => !ex.hits.some((o) => o.slot === i));
  ex.hits.push({ ...h, startS, slot }); ex.lastHit = Math.max(ex.lastHit ?? -1e9, startS);
}

/**
 * Output stage: displacement, velocity or acceleration at the mic, times the instrument's gain. Velocity and
 * acceleration are differences per 48 kHz sample, so the level doesn't change with the simulation rate.
 * Returns a view of its own buffer, valid until the next call.
 */
export function makeOutput(spec, fs = REF_RATE) {   // (the engine's Pickup does this; tests use this one)
  let a1 = 0, a2 = 0, l1 = 0, l2 = 0, buf = new Float32Array(1024);
  const kind = { displacement: 0, velocity: 1, acceleration: 2 }[spec.output.pickup];
  const g = spec.output.gain * (fs / REF_RATE) ** kind, near = (2 * Math.PI * (spec.output.near ?? 0)) / fs;   // near, cancel: src/dsp/dsp.c
  const cancel = 1 - Math.exp((-2 * Math.PI * (spec.output.cancel ?? 0)) / fs);
  return (x) => {
    if (x.length > buf.length) buf = new Float32Array(2 * x.length);
    const o = buf.subarray(0, x.length);
    for (let i = 0; i < x.length; i++) { const v = x[i]; o[i] = (kind === 2 ? v - 2 * a1 + a2 + near * (v - a1) : kind === 1 ? v - a1 : v) * g; a2 = a1; a1 = v; }
    if (cancel) for (let i = 0; i < x.length; i++) { l1 += cancel * (o[i] - l1); const y = o[i] - l1; l2 += cancel * (y - l2); o[i] = y - l2; }
    return o;
  };
}

/**
 * Keep the motion when the simulation step changes length (another step count
 * or rate): the state is the displacement now and one step ago, so the earlier
 * one is moved to keep the velocity. ratio = old step length / new step length.
 */
export function retime(cur, prev, ratio) {
  const p = new Float32Array(prev.length);
  for (let i = 0; i < p.length; i++) p[i] = cur[i] - (cur[i] - prev[i]) / ratio;
  return p;
}

/** The engines' 5-point Laplacian over inside cells (outside cells are zero), for carried values. */
export function gridLaplacian(grid, v) {
  const { G, ix } = grid, o = new Float32Array(v.length);
  for (const k of ix) o[k] = v[k - 1] + v[k + 1] + v[k - G] + v[k + G] - 4 * v[k];
  return o;
}

/** Carried values for a grid state: the previous step's Laplacian, for an instrument that keeps it (as the engine's lastLaplacian). */
export const carriesFor = (spec, grid, cur, prev) => (spec.carries.includes('lp') ? { lp: gridLaplacian(grid, prev) } : {});
