/**
 * Bessel functions of the first kind for integer order, and zeros of J_m and J_m'.
 * besselJAll(x, M): J_0..J_M at x by Miller's backward recurrence (normalised
 * with J_0 + 2 J_2 + 2 J_4 + ... = 1), accurate to ~1e-14 for x up to several hundred.
 */
export function besselJAll(x, M) {
  const out = new Float64Array(M + 1);
  if (x === 0) { out[0] = 1; return out; }
  const ax = Math.abs(x);
  let N = 2 * Math.floor((Math.max(M, ax) + 20 + Math.sqrt(40 * Math.max(M, ax))) / 2);
  let jp1 = 0, j = 1e-300, norm = 0;
  for (let k = N; k > 0; k--) {
    const jm1 = ((2 * k) / ax) * j - jp1;
    jp1 = j; j = jm1;
    if (k - 1 <= M) out[k - 1] = j;
    if ((k - 1) % 2 === 0 && k - 1 > 0) norm += 2 * j;
    if (Math.abs(j) > 1e250) {                      // rescale to avoid overflow
      j *= 1e-250; jp1 *= 1e-250; norm *= 1e-250;
      for (let i = k - 1; i <= M; i++) out[i] *= 1e-250;
    }
  }
  norm += j;   // J_0
  for (let i = 0; i <= M; i++) out[i] /= norm;
  if (x < 0) for (let i = 1; i <= M; i += 2) out[i] = -out[i];
  return out;
}

export const besselJ = (m, x) => besselJAll(x, m + 1)[m];

/** Derivative J_m'(x) = (J_{m-1} - J_{m+1}) / 2, with J_{-1} = -J_1. */
export function besselJp(m, x) {
  const J = besselJAll(x, m + 1);
  return m === 0 ? -J[1] : 0.5 * (J[m - 1] - J[m + 1]);
}

/** Positive zeros of f below xmax, found by scanning in steps of h then bisection + secant. */
function zeros(f, xmax, x0 = 1e-6, h = 0.05) {
  const out = [];
  let a = x0, fa = f(a);
  for (let b = a + h; b <= xmax + h; b += h) {
    const fb = f(b);
    if (fa === 0) out.push(a);
    else if (fa * fb < 0) {
      let lo = a, hi = b, flo = fa;
      for (let it = 0; it < 60; it++) {
        const mid = 0.5 * (lo + hi), fm = f(mid);
        if (flo * fm <= 0) hi = mid; else { lo = mid; flo = fm; }
        if (hi - lo < 1e-13 * hi) break;
      }
      out.push(0.5 * (lo + hi));
    }
    a = b; fa = fb;
  }
  return out.filter((z) => z <= xmax);
}

/** Zeros j_{m,1}, j_{m,2}, ... of J_m below xmax. */
export const besselJZeros = (m, xmax) => zeros((x) => besselJ(m, x), xmax, m === 0 ? 1e-6 : Math.max(1e-6, m * 0.9));

/** Zeros of J_m' below xmax (for m = 0 the trivial zero at 0 is not included). */
export const besselJpZeros = (m, xmax) => zeros((x) => besselJp(m, x), xmax, m === 0 ? 0.1 : Math.max(1e-3, m * 0.8));

/**
 * J_m on a uniform grid 0..xmax for m = 0..M, for fast interpolated lookups:
 * table.at(m, x).
 */
export function besselTable(M, xmax, dx = 0.02) {
  const n = Math.ceil(xmax / dx) + 3, T = new Float64Array((M + 1) * n);
  for (let i = 0; i < n; i++) {
    const J = besselJAll(i * dx, M);
    for (let m = 0; m <= M; m++) T[m * n + i] = J[m];
  }
  return {
    at(m, x) {
      const t = x / dx, i = Math.min(n - 3, Math.max(1, Math.floor(t))), f = t - i, o = m * n + i;
      // cubic (Catmull-Rom) interpolation
      const p0 = T[o - 1], p1 = T[o], p2 = T[o + 1], p3 = T[o + 2];
      return p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)));
    },
  };
}
