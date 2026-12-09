// The instrument language's geometry built-ins that the C++ standard library doesn't have (src/lang/geometry.js).
#pragma once
#include <cmath>
#include <cstdint>

namespace resonant {

/** A fixed pseudo-random number in [0, 1) for a place (in radii): the language's spot(x, y), as JavaScript's. */
inline double spot(double x, double y) {
  // Math.round (half up), then to int32, and Math.imul: unsigned arithmetic wraps the same way
  const auto i32 = [](double v) { return std::uint32_t(std::int32_t(std::floor(v + 0.5))); };
  std::uint32_t h = (i32(x * 4096) * 73856093u) ^ (i32(y * 4096) * 19349663u);
  h = (h ^ (h >> 16)) * 0x45d9f3bu;
  h = (h ^ (h >> 16)) * 0x45d9f3bu;
  h ^= h >> 16;
  return double(h) / 4294967296.0;
}

/** The language's hypot: sqrt(x*x + y*y), exactly rounded at every step, so the same as JavaScript's (geometry.js). */
inline double hypot(double x, double y) { return std::sqrt(x * x + y * y); }

}  // namespace resonant
