// The symmetric eigensolver the drums' models use. Arithmetic is in double and in this order (with V8's hypot, below), so
// its answers are the same to the bit wherever the engine is built (test/runtime/eigh.test.js).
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
 * Dense symmetric eigensolver: Householder reduction to tridiagonal form, then the implicit QL method (after the
 * public-domain JAMA / EISPACK tred2 + tql2). A is row-major n x n. Values ascending; vectors as rows (vectors[k*n + i] is
 * component i of vector k), so the QL rotations touch two contiguous rows.
 */
struct Eigen {
  std::vector<double> values, vectors;
};
Eigen eigh(const double *A, unsigned n);

}  // namespace resonant
