// Plane geometry the same to the bit with every C library.
#pragma once
#include <cmath>

namespace resonant {

/** sqrt(x*x + y*y), exactly rounded at every step (the C libraries' own hypots differ in the last bit). */
inline double hypot(double x, double y) { return std::sqrt(x * x + y * y); }

}  // namespace resonant
