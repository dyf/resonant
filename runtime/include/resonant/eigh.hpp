// The symmetric eigensolver the drums' models use (src/modal/eigh.js). Arithmetic is in double, in the JavaScript's
// order (and its Math.hypot's), so the two agree to the bit (test/runtime/eigh.test.js).
#pragma once
#include <cstddef>
#include <vector>

namespace resonant {

/** JavaScript's Math.hypot as V8 computes it (scaled by the largest, Kahan-summed): bit for bit. */
double jsHypot(const double *v, std::size_t n);
inline double jsHypot(double a, double b) {
  const double v[2] = {a, b};
  return jsHypot(v, 2);
}

/**
 * Symmetric eigensolver (Householder to tridiagonal, then implicit QL; src/modal/eigh.js). A is row-major n x n.
 * Values ascending; vectors as rows (vectors[k*n + i] is component i of vector k).
 */
struct Eigen {
  std::vector<double> values, vectors;
};
Eigen eigh(const double *A, unsigned n);

}  // namespace resonant
