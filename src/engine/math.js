/**
 * sin, cos and exp the same to the bit in every JavaScript engine and in the C++ runtime
 * (runtime/include/resonant/pmath.hpp, the same code), like the language's hypot (src/lang/geometry.js).
 * Math.sin, Math.cos and Math.exp are not: engines and C libraries differ in the last bit (V8 against musl,
 * Emscripten's C library: exp on 10% of arguments, sin and cos on 1%), and model design that sums thousands of
 * them would then differ between the page and the engine.
 *
 * Only IEEE-rounded +, -, *, / (the C++ is built without fused multiply-adds), after fdlibm:
 *   sin, cos  musl's argument reduction by pi/2 (Cody-Waite, two rounds; good for |x| < 2^20 pi/2, which is
 *             far more than the models need) and fdlibm's kernels; within 1 ulp, and the same as musl's there
 *   exp       fdlibm's e_exp.c (as V8's Math.exp); within 1 ulp
 */
const F64 = new Float64Array(1), U32 = new Uint32Array(F64.buffer);
const LITTLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1, HI = LITTLE ? 1 : 0, LO = 1 - HI;
const hiWord = (x) => { F64[0] = x; return U32[HI]; };
const fromWords = (hi, lo) => { U32[HI] = hi; U32[LO] = lo; return F64[0]; };

const S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03, S3 = -1.98412698298579493134e-04,
  S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
const C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03, C3 = 2.48015872894767294178e-05,
  C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;

function kSin(x, y, iy) {
  const z = x * x, w = z * z, r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6), v = z * x;
  if (iy === 0) return x + v * (S1 + z * r);
  return x - ((z * (0.5 * y - v * r) - y) - v * S1);
}
function kCos(x, y) {
  const z = x * x, w = z * z, r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
  const hz = 0.5 * z, w1 = 1.0 - hz;
  return w1 + (((1.0 - w1) - hz) + (z * r - x * y));
}

const TOINT = 1.5 / 2 ** -52, PIO4 = 0.785398163397448279, INVPIO2 = 6.36619772367581382433e-01,
  PIO2_1 = 1.57079632673412561417e+00, PIO2_1T = 6.07710050650619224932e-11,
  PIO2_2 = 6.07710050630396597660e-11, PIO2_2T = 2.02226624879595063154e-21,
  PIO2_3 = 2.02226624871116645580e-21, PIO2_3T = 8.47842766036889956997e-32;
const Y = [0, 0];
/** x = n pi/2 + Y[0] + Y[1]; returns n (musl's __rem_pio2, medium case). */
function remPio2(x) {
  let fn = x * INVPIO2 + TOINT - TOINT, r = x - fn * PIO2_1, w = fn * PIO2_1T;
  if (r - w < -PIO4) { fn--; r = x - fn * PIO2_1; w = fn * PIO2_1T; } else if (r - w > PIO4) { fn++; r = x - fn * PIO2_1; w = fn * PIO2_1T; }
  Y[0] = r - w;
  const ex = (hiWord(x) >>> 20) & 0x7ff;
  let ey = (hiWord(Y[0]) >>> 20) & 0x7ff;
  if (ex - ey > 16) {                               // a second round, good to 118 bits
    let t = r;
    w = fn * PIO2_2; r = t - w; w = fn * PIO2_2T - ((t - r) - w); Y[0] = r - w;
    ey = (hiWord(Y[0]) >>> 20) & 0x7ff;
    if (ex - ey > 49) { t = r; w = fn * PIO2_3; r = t - w; w = fn * PIO2_3T - ((t - r) - w); Y[0] = r - w; }   // a third
  }
  Y[1] = (r - Y[0]) - w;
  return fn;
}

export function sin(x) {
  const ix = hiWord(x) & 0x7fffffff;
  if (ix <= 0x3fe921fb) return ix < 0x3e500000 ? x : kSin(x, 0, 0);   // |x| < pi/4; tiny
  if (ix >= 0x7ff00000) return NaN;
  const n = remPio2(x) & 3;
  return n === 0 ? kSin(Y[0], Y[1], 1) : n === 1 ? kCos(Y[0], Y[1]) : n === 2 ? -kSin(Y[0], Y[1], 1) : -kCos(Y[0], Y[1]);
}

export function cos(x) {
  const ix = hiWord(x) & 0x7fffffff;
  if (ix <= 0x3fe921fb) return ix < 0x3e46a09e ? 1.0 : kCos(x, 0);
  if (ix >= 0x7ff00000) return NaN;
  const n = remPio2(x) & 3;
  return n === 0 ? kCos(Y[0], Y[1]) : n === 1 ? -kSin(Y[0], Y[1], 1) : n === 2 ? -kCos(Y[0], Y[1]) : kSin(Y[0], Y[1], 1);
}

const LN2HI = 6.93147180369123816490e-01, LN2LO = 1.90821492927058770002e-10, INVLN2 = 1.44269504088896338700e+00,
  P1 = 1.66666666666666019037e-01, P2 = -2.77777777770155933842e-03, P3 = 6.61375632143793436117e-05,
  P4 = -1.65339022054652515390e-06, P5 = 4.13813679705723846039e-08, TWOM1000 = 9.33263618503218878990e-302,
  TWO1023 = 8.988465674311579539e307;

export function exp(x0) {
  let x = x0, hi = 0, lo = 0, k = 0;
  const hx0 = hiWord(x), xsb = hx0 >>> 31, hx = hx0 & 0x7fffffff;
  if (hx >= 0x40862e42) {                            // |x| >= 709.78...
    if (hx >= 0x7ff00000) return x !== x ? x : xsb ? 0 : Infinity;
    if (x > 7.09782712893383973096e+02) return Infinity;
    if (x < -7.45133219101941108420e+02) return 0;
  }
  if (hx > 0x3fd62e42) {                             // |x| > ln2 / 2
    if (hx < 0x3ff0a2b2) {                           // and < 1.5 ln2
      if (x === 1.0) return 2.718281828459045;
      hi = x - (xsb ? -LN2HI : LN2HI); lo = xsb ? -LN2LO : LN2LO; k = 1 - xsb - xsb;
    } else {
      k = Math.trunc(INVLN2 * x + (xsb ? -0.5 : 0.5));
      hi = x - k * LN2HI; lo = k * LN2LO;
    }
    x = hi - lo;
  } else if (hx < 0x3e300000) {                      // |x| < 2^-28
    return 1 + x;
  }
  const t = x * x, c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
  if (k === 0) return 1 - ((x * c) / (c - 2.0) - x);
  const y = 1 - ((lo - (x * c) / (2.0 - c)) - hi);
  if (k >= -1021) return k === 1024 ? y * 2.0 * TWO1023 : y * fromWords((0x3ff00000 + (k << 20)) >>> 0, 0);
  return y * fromWords((0x3ff00000 + ((k + 1000) << 20)) >>> 0, 0) * TWOM1000;
}

/** 2^x: exact at whole x (fret lengths at frets, octaves), exp's accuracy between. (Engines' pow differ too.) */
export function pow2(x) {
  const k = Math.floor(x), f = x - k;
  return (f === 0 ? 1 : exp(f * Math.LN2)) * 2 ** k;
}

const LG1 = 6.666666666666735130e-01, LG2 = 3.999999999940941908e-01, LG3 = 2.857142874366239149e-01,
  LG4 = 2.222219843214978396e-01, LG5 = 1.818357216161805012e-01, LG6 = 1.531383769920937332e-01,
  LG7 = 1.479819860511658591e-01, TWO54 = 1.80143985094819840000e+16;
const loWord = (x) => { F64[0] = x; return U32[LO]; };

/** The natural logarithm: fdlibm's e_log.c; within 1 ulp. */
export function log(x0) {
  let x = x0, hx = hiWord(x) | 0, k = 0;
  const lx = loWord(x);
  if (hx < 0x00100000) {                              // x < 2^-1022
    if (((hx & 0x7fffffff) | lx) === 0) return -Infinity;
    if (hx < 0) return NaN;
    k -= 54; x *= TWO54; hx = hiWord(x) | 0;        // subnormal: scale up
  }
  if (hx >= 0x7ff00000) return x + x;
  k += (hx >> 20) - 1023;
  hx &= 0x000fffff;
  const i0 = (hx + 0x95f64) & 0x100000;
  x = fromWords((hx | (i0 ^ 0x3ff00000)) >>> 0, loWord(x));   // x or x/2, normalised
  k += i0 >> 20;
  const f = x - 1.0;
  if ((0x000fffff & (2 + hx)) < 3) {                // |f| < 2^-20
    if (f === 0) return k === 0 ? 0 : k * LN2HI + k * LN2LO;
    const R = f * f * (0.5 - 0.33333333333333333 * f);
    return k === 0 ? f - R : k * LN2HI - ((R - k * LN2LO) - f);
  }
  const s = f / (2.0 + f), z = s * s, w = z * z;
  const t1 = w * (LG2 + w * (LG4 + w * LG6)), t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7))), R = t2 + t1;
  if (((hx - 0x6147a) | (0x6b851 - hx)) > 0) {
    const hfsq = 0.5 * f * f;
    return k === 0 ? f - (hfsq - s * (hfsq + R)) : k * LN2HI - ((hfsq - (s * (hfsq + R) + k * LN2LO)) - f);
  }
  return k === 0 ? f - s * (f - R) : k * LN2HI - ((s * (f - R) - k * LN2LO) - f);
}

/**
 * a^b: by squaring for whole b up to 64 (x^2 is x*x exactly), exp(b log a) otherwise, which is within a few ulp
 * for the controls' formulas. A negative a with a fractional b is NaN, as Math.pow.
 */
export function pow(a, b) {
  if (Number.isInteger(b) && Math.abs(b) <= 64) {
    let r = 1, base = a, n = Math.abs(b);
    while (n > 0) { if (n % 2 === 1) r *= base; n = Math.floor(n / 2); if (n > 0) base *= base; }
    return b < 0 ? 1 / r : r;
  }
  if (a !== a || b !== b || a < 0) return NaN;
  if (a === 0) return b > 0 ? 0 : Infinity;
  return exp(b * log(a));
}
