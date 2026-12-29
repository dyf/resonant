// What the instruments' steps share (string_step.cpp, drum_step.cpp, drum_wires_step.cpp, piano_step.cpp): the code that runs
// every sample, compiled as the kernels are (runtime/CMakeLists.txt: wide vectors and -ffast-math, so sums may be taken in any order).
#pragma once
#include <bit>
#include <cstdint>

/** The loop after it: no turn of it reads what another writes, whatever clang can tell of the pointers. */
#define SIDE_BY_SIDE _Pragma("clang loop vectorize(assume_safety)")
/** The same, over counts that are multiples of eight: eight at once, and no more (more code, and no faster on rows this short). */
#define BY_EIGHTS _Pragma("clang loop vectorize(assume_safety) vectorize_width(8) interleave_count(1)")

namespace resonant {

/**
 * A mode a step on: u now, up a step ago, g what pushes it. In the order written: -ffast-math would fold it back into
 * (2 - K1) u - (1 - K2) up, where float32 rounds away the small K1, K2 and with them the pitch of low modes (cents at 40 Hz).
 */
inline float modeStep(float u, float up, float K1, float K2, float g) {
#pragma clang fp reassociate(off) contract(off)
  return ((u + (u - up)) - K1 * u) + K2 * up + g;
}

template <class T> inline T most(T a, T b) { return a > b ? a : b; }   // (fmaxf may be a call)
template <class T> inline T least(T a, T b) { return a < b ? a : b; }
template <class T> inline T size(T a) { return a < 0 ? -a : a; }

/** x^p for x > 0, without the C library: exp(p log x). */
inline float power(float x, float p) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
  const float e = float(int((bits >> 23) & 255u)) - 127.0f, m = std::bit_cast<float>((bits & 0x007fffffu) | 0x3f800000u);   // m: in [1, 2)
  const float t = (m - 1.0f) / (m + 1.0f), t2 = t * t;
  const float lg = 2.0f * t * (1.0f + t2 * (0.33333333f + t2 * (0.2f + t2 * (0.14285714f + t2 * 0.11111111f))));
  float y = p * (lg + e * 0.69314718f);
  if (y < -80.0f) return 0.0f;
  if (y > 80.0f) y = 80.0f;
  const float k = __builtin_floorf(y * 1.44269504f), f = y - k * 0.69314718f;
  const float ex = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.04166667f + f * (0.00833333f + f * 0.00138889f)))));
  return ex * std::bit_cast<float>(std::uint32_t(int(k) + 127) << 23);
}

/** What has all but died away is let go: numbers this small are slow. */
inline void settleTiny(float *__restrict u, float *__restrict up, unsigned n) {
  SIDE_BY_SIDE
  for (unsigned i = 0; i < n; i++) {
    const bool gone = size(u[i]) < 1e-20f && size(up[i]) < 1e-20f;
    u[i] = gone ? 0.0f : u[i];
    up[i] = gone ? 0.0f : up[i];
  }
}

}  // namespace resonant
