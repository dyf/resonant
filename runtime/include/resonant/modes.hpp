// Mode shapes of an instrument's linear part (docs/native.md, step 3, module 5; src/modal/eigh.js and modes.js):
// probe the instrument's own update for its operators, split them by the grid's mirror symmetries, diagonalise
// each block.
//
// Arithmetic is in double, in the JavaScript's order (and its Math.hypot's), so the modes come out the same to the
// bit (test/runtime/modes.test.js).
#pragma once
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "resonant/grid.hpp"
#include "resonant/spec.hpp"

namespace resonant {

class Core;

/** A sparse matrix over the inside cells, compressed by rows. */
struct Csr {
  unsigned n = 0;
  std::vector<std::int32_t> ptr, col;   // n + 1; one per entry
  std::vector<double> val;
};
/** y = M x (y has M.n entries). */
void spmv(const Csr &M, const double *x, double *y);
std::vector<double> spmv(const Csr &M, const double *x);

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

/** The probed operators by name (spec.modal.operators: B the stiffness, L the losses). */
using Operators = std::map<std::string, Csr>;
/** Read the operators off single explicit steps of the instrument's kernels on spaced impulses (sets core up). */
Operators probeOperators(Core &core, const Grid &grid);

/** Orthonormal mode shapes, lowest first. */
struct Modes {
  unsigned count = 0, NI = 0;
  std::vector<double> lambda, ell;   // eigenvalue of B; loss weight -phi' L phi
  std::vector<float> phi;            // count x NI
  std::string symmetry;              // the mirrors used: some of "xyt", or "none"
};
/** The modes of B (with their weights under L) up to lambdaMax. */
Modes solveModes(const Csr &B, const Csr &L, const Grid &grid,
                 double lambdaMax = std::numeric_limits<double>::infinity());

/** The largest eigenvalue that can ever be audible for spec (src/modal/bank.js lambdaBound). */
inline double lambdaBound(const Spec &spec) { return spec.modal.lambdaMax; }

}  // namespace resonant
