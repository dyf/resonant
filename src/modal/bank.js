/**
 * Coefficient tables that make the modal engine reproduce the explicit scheme
 * mode by mode. Per simulation step, mode i obeys the instrument's own linear
 * recursion (see spec.modal):
 *   (1 + s0) q' = (2 - k lambda - s1 ell - s2 lambda) q - (1 - s0 - s1 ell - s2 lambda) q_
 * i.e. [q', q] = S [q, q_] with S = [a -b; 1 0]. One audio sample is K steps,
 * so the per-sample transition is S^K, and the mic, which the explicit engines
 * average over the K steps of each sample, sees row 0 of S^0 ... S^(K-1).
 * The only approximation is that L is taken as diagonal in the mode basis
 * (ell_i = -phi_i' L phi_i); its weight s1 is tiny.
 */
export const AUDIBLE_HZ = 20000;          // modes above this are dropped
export const SIM_RATES = [32000, 40000, 44100, 48000];   // simulation rates the page offers

/**
 * Largest eigenvalue that can ever be audible: the softest stiffness, over every
 * simulation rate and step count the instrument may use.
 */
export function lambdaBound(spec) {
  let b = 0;
  for (const fs of SIM_RATES) for (let K = 1; K <= 8; K++) {
    const th = Math.min(Math.PI * 0.95, (2 * Math.PI * AUDIBLE_HZ) / fs) / K;
    b = Math.max(b, (2 - 2 * Math.cos(th)) / spec.modal.kMin(K, fs));
  }
  return b;
}

const mul = (A, B) => [A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3], A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3]];

/**
 * Tables for modes 0..M-1 (M = how many are below AUDIBLE_HZ and stable).
 *   C     Float32Array(6M): p00 p01 p10 p11 (per sample) and o0 o1 (mic, before the mic weight)
 *   kin   Float32Array(2K M), kout Float32Array(K M)  (kout before the mic weight)
 *   cos, inv  per-step cos(theta) and 1/sin^2(theta), for amplitude estimates
 * All in mode-major SoA layout matching md_run.
 */
export function makeBank(modes, coef, K, fs) {
  const { k, s0, s1, s2 = 0 } = coef;
  const wMax = Math.min(Math.PI * 0.95, (2 * Math.PI * AUDIBLE_HZ) / fs);
  let M = 0;
  const stepMats = [];
  for (let i = 0; i < modes.count; i++) {
    const loss = s1 * modes.ell[i] + s2 * modes.lambda[i];
    const a = (2 - k * modes.lambda[i] - loss) / (1 + s0), b = (1 - s0 - loss) / (1 + s0);
    if (a * a >= 4 * b) break;                             // not oscillatory (beyond the scheme's limit)
    const theta = Math.acos(a / (2 * Math.sqrt(b)));
    if (K * theta >= wMax) break;                          // modes are sorted, so the rest are higher
    stepMats.push([a, -b, 1, 0]); M++;
  }
  const C = new Float32Array(6 * M), kin = new Float32Array(2 * K * M), kout = new Float32Array(K * M);
  const cos = new Float32Array(M), inv = new Float32Array(M);
  for (let i = 0; i < M; i++) {
    const S = stepMats[i], pw = [[1, 0, 0, 1]];
    for (let s = 1; s <= K; s++) pw.push(mul(S, pw[s - 1]));
    const P = pw[K];
    C[i] = P[0]; C[M + i] = P[1]; C[2 * M + i] = P[2]; C[3 * M + i] = P[3];
    let o0 = 0, o1 = 0;
    for (let s = 0; s < K; s++) { o0 += pw[s][0]; o1 += pw[s][1]; }
    C[4 * M + i] = o0 / K; C[5 * M + i] = o1 / K;
    for (let s = 0; s < K; s++) {
      const T = pw[K - 1 - s];                              // a kick lands on the displacement after step s
      kin[2 * s * M + i] = T[0]; kin[(2 * s + 1) * M + i] = T[2];
      let o = 0;
      for (let r = s + 1; r < K; r++) o += pw[r - s - 1][0];
      kout[s * M + i] = o / K;
    }
    const c = S[0] / (2 * Math.sqrt(-S[1]));
    cos[i] = c; inv[i] = 1 / (1 - c * c);
  }
  return { M, K, fs, C, kin, kout, cos, inv };
}
