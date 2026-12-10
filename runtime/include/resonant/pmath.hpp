// sin, cos and exp the same to the bit as src/engine/math.js (which says why): fdlibm's algorithms in IEEE-rounded
// +, -, *, / only. The runtime is built with -ffp-contract=off, so nothing is fused.
#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace resonant::pm {

namespace detail {
inline std::uint32_t hiWord(double x) { return std::uint32_t(std::bit_cast<std::uint64_t>(x) >> 32); }
inline double fromHi(std::uint32_t hi) { return std::bit_cast<double>(std::uint64_t(hi) << 32); }

inline double kSin(double x, double y, int iy) {
  constexpr double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03, S3 = -1.98412698298579493134e-04,
                   S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
  const double z = x * x, w = z * z, r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6), v = z * x;
  if (iy == 0) return x + v * (S1 + z * r);
  return x - ((z * (0.5 * y - v * r) - y) - v * S1);
}
inline double kCos(double x, double y) {
  constexpr double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03, C3 = 2.48015872894767294178e-05,
                   C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
  const double z = x * x, w = z * z, r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
  const double hz = 0.5 * z, w1 = 1.0 - hz;
  return w1 + (((1.0 - w1) - hz) + (z * r - x * y));
}
/** x = n pi/2 + y0 + y1; returns n. */
inline int remPio2(double x, double &y0, double &y1) {
  constexpr double TOINT = 1.5 / 0x1p-52, PIO4 = 0.785398163397448279, INVPIO2 = 6.36619772367581382433e-01,
                   PIO2_1 = 1.57079632673412561417e+00, PIO2_1T = 6.07710050650619224932e-11,
                   PIO2_2 = 6.07710050630396597660e-11, PIO2_2T = 2.02226624879595063154e-21,
                   PIO2_3 = 2.02226624871116645580e-21, PIO2_3T = 8.47842766036889956997e-32;
  double fn = x * INVPIO2 + TOINT - TOINT, r = x - fn * PIO2_1, w = fn * PIO2_1T;
  if (r - w < -PIO4) {
    fn--;
    r = x - fn * PIO2_1;
    w = fn * PIO2_1T;
  } else if (r - w > PIO4) {
    fn++;
    r = x - fn * PIO2_1;
    w = fn * PIO2_1T;
  }
  y0 = r - w;
  const int ex = int((hiWord(x) >> 20) & 0x7ff);
  int ey = int((hiWord(y0) >> 20) & 0x7ff);
  if (ex - ey > 16) {
    double t = r;
    w = fn * PIO2_2;
    r = t - w;
    w = fn * PIO2_2T - ((t - r) - w);
    y0 = r - w;
    ey = int((hiWord(y0) >> 20) & 0x7ff);
    if (ex - ey > 49) {
      t = r;
      w = fn * PIO2_3;
      r = t - w;
      w = fn * PIO2_3T - ((t - r) - w);
      y0 = r - w;
    }
  }
  y1 = (r - y0) - w;
  return int(fn);
}
}  // namespace detail

inline double sin(double x) {
  using namespace detail;
  const std::uint32_t ix = hiWord(x) & 0x7fffffff;
  if (ix <= 0x3fe921fb) return ix < 0x3e500000 ? x : kSin(x, 0, 0);
  if (ix >= 0x7ff00000) return std::numeric_limits<double>::quiet_NaN();
  double y0, y1;
  switch (remPio2(x, y0, y1) & 3) {
    case 0: return kSin(y0, y1, 1);
    case 1: return kCos(y0, y1);
    case 2: return -kSin(y0, y1, 1);
    default: return -kCos(y0, y1);
  }
}

inline double cos(double x) {
  using namespace detail;
  const std::uint32_t ix = hiWord(x) & 0x7fffffff;
  if (ix <= 0x3fe921fb) return ix < 0x3e46a09e ? 1.0 : kCos(x, 0);
  if (ix >= 0x7ff00000) return std::numeric_limits<double>::quiet_NaN();
  double y0, y1;
  switch (remPio2(x, y0, y1) & 3) {
    case 0: return kCos(y0, y1);
    case 1: return -kSin(y0, y1, 1);
    case 2: return -kCos(y0, y1);
    default: return kSin(y0, y1, 1);
  }
}

inline double exp(double x) {
  using namespace detail;
  constexpr double LN2HI = 6.93147180369123816490e-01, LN2LO = 1.90821492927058770002e-10,
                   INVLN2 = 1.44269504088896338700e+00, P1 = 1.66666666666666019037e-01,
                   P2 = -2.77777777770155933842e-03, P3 = 6.61375632143793436117e-05,
                   P4 = -1.65339022054652515390e-06, P5 = 4.13813679705723846039e-08,
                   TWOM1000 = 9.33263618503218878990e-302, TWO1023 = 8.988465674311579539e307;
  double hi = 0, lo = 0;
  int k = 0;
  const std::uint32_t hx0 = hiWord(x), xsb = hx0 >> 31, hx = hx0 & 0x7fffffff;
  if (hx >= 0x40862e42) {
    if (hx >= 0x7ff00000) return x != x ? x : xsb ? 0 : std::numeric_limits<double>::infinity();
    if (x > 7.09782712893383973096e+02) return std::numeric_limits<double>::infinity();
    if (x < -7.45133219101941108420e+02) return 0;
  }
  if (hx > 0x3fd62e42) {
    if (hx < 0x3ff0a2b2) {
      if (x == 1.0) return 2.718281828459045;
      hi = x - (xsb ? -LN2HI : LN2HI);
      lo = xsb ? -LN2LO : LN2LO;
      k = 1 - int(xsb) - int(xsb);
    } else {
      k = int(std::trunc(INVLN2 * x + (xsb ? -0.5 : 0.5)));
      hi = x - k * LN2HI;
      lo = k * LN2LO;
    }
    x = hi - lo;
  } else if (hx < 0x3e300000) {
    return 1 + x;
  }
  const double t = x * x, c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
  if (k == 0) return 1 - ((x * c) / (c - 2.0) - x);
  const double y = 1 - ((lo - (x * c) / (2.0 - c)) - hi);
  if (k >= -1021) return k == 1024 ? y * 2.0 * TWO1023 : y * fromHi(std::uint32_t(0x3ff00000 + (k << 20)));
  return y * fromHi(std::uint32_t(0x3ff00000 + ((k + 1000) << 20))) * TWOM1000;
}

/** 2^x as src/engine/math.js pow2: exact at whole x. */
inline double pow2(double x) {
  const double k = std::floor(x), f = x - k;
  return std::ldexp(f == 0 ? 1.0 : exp(f * 0.6931471805599453), int(k));
}

}  // namespace resonant::pm
