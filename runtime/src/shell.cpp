#include "resonant/shell.hpp"

#include <cmath>

namespace resonant {

std::vector<float> shellShapes(const Grid &grid) {
  const std::size_t N = grid.ix.size();
  std::vector<std::vector<double>> q;
  std::vector<double> c(N, 1.0), s(N, 0.0);   // (x + i y)^n
  const auto take = [&](std::vector<double> v) {
    for (int twice = 0; twice < 2; twice++)   // (Gram-Schmidt, again for what rounding left)
      for (const auto &o : q) {
        double d = 0;
        for (std::size_t i = 0; i < N; i++) d += o[i] * v[i];
        for (std::size_t i = 0; i < N; i++) v[i] -= d * o[i];
      }
    double d = 0;
    for (double x : v) d += x * x;
    d = d > 0 ? 1 / std::sqrt(d) : 0;
    for (double &x : v) x *= d;
    q.push_back(std::move(v));
  };
  take(c);
  while (q.size() < SHELL_SHAPES) {
    for (std::size_t i = 0; i < N; i++) {
      const std::uint32_t k = grid.ix[i];
      const double x = (k % grid.G + 0.5 - grid.G / 2.0) / grid.R, y = (k / grid.G + 0.5 - grid.G / 2.0) / grid.R, t = c[i] * x - s[i] * y;
      s[i] = c[i] * y + s[i] * x;
      c[i] = t;
    }
    take(c);
    take(s);
  }
  std::vector<float> out(SHELL_SHAPES * grid.NN, 0.0f);
  for (unsigned a = 0; a < SHELL_SHAPES; a++) for (std::size_t i = 0; i < N; i++) out[a * grid.NN + grid.ix[i]] = float(q[a][i]);
  return out;
}

std::vector<float> shellInverse(const Grid &grid) {
  constexpr unsigned N = SHELL_SHAPES;
  std::vector<double> a(N * 2 * N, 0.0);   // the products, and beside them what becomes the inverse
  for (std::uint32_t k : grid.ix) {
    const double x = (k % grid.G + 0.5 - grid.G / 2.0) / (SHELL_UNIT * grid.G), y = (k / grid.G + 0.5 - grid.G / 2.0) / (SHELL_UNIT * grid.G);
    double b[N] = {1}, c = 1, s = 0;
    for (unsigned n = 1; 2 * n < N; n++) { const double t = c * x - s * y; s = c * y + s * x; c = t; b[2 * n - 1] = c; b[2 * n] = s; }
    for (unsigned i = 0; i < N; i++) for (unsigned j = 0; j < N; j++) a[i * 2 * N + j] += b[i] * b[j];
  }
  for (unsigned i = 0; i < N; i++) a[i * 2 * N + N + i] = 1;
  for (unsigned c = 0; c < N; c++) {   // (positive definite: no pivoting)
    const double d = 1 / a[c * 2 * N + c];
    for (unsigned j = 0; j < 2 * N; j++) a[c * 2 * N + j] *= d;
    for (unsigned i = 0; i < N; i++) {
      if (i == c) continue;
      const double f = a[i * 2 * N + c];
      for (unsigned j = 0; j < 2 * N; j++) a[i * 2 * N + j] -= f * a[c * 2 * N + j];
    }
  }
  std::vector<float> out(N * N);
  for (unsigned i = 0; i < N; i++) for (unsigned j = 0; j < N; j++) out[i * N + j] = float(a[i * 2 * N + N + j]);
  return out;
}

}  // namespace resonant
