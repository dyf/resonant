#include "resonant/shell.hpp"

#include <cmath>

namespace resonant {

ShellRows shellRows(const Grid &grid) {
  const std::size_t G = grid.G, NN = grid.NN;
  const auto place = [&](std::size_t i) { return (double(i) + 0.5 - double(G) / 2.0) / grid.R; };
  // orthonormal, each against those before it: over the inside cells, but worked out over the whole square, where they go on
  const auto take = [](std::vector<std::vector<double>> &q, std::vector<double> v, const auto &product) {
    for (int twice = 0; twice < 2; twice++)   // (Gram-Schmidt, again for what rounding left)
      for (const auto &o : q) {
        const double d = product(o, v);
        for (std::size_t i = 0; i < v.size(); i++) v[i] -= d * o[i];
      }
    const double d = product(v, v), by = d > 0 ? 1 / std::sqrt(d) : 0;
    for (double &x : v) x *= by;
    q.push_back(std::move(v));
  };
  const auto inside = [&](const std::vector<double> &a, const std::vector<double> &b) {
    double d = 0;
    for (std::uint32_t k : grid.ix) d += a[k] * b[k];
    return d;
  };
  const auto along = [](const std::vector<double> &a, const std::vector<double> &b) {
    double d = 0;
    for (std::size_t i = 0; i < a.size(); i++) d += a[i] * b[i];
    return d;
  };
  std::vector<std::vector<double>> shapes, powers;
  std::vector<double> c(NN, 1.0), s(NN, 0.0), x(G, 1.0);   // (x + i y)^n; x^n
  take(shapes, c, inside);
  while (shapes.size() < SHELL_SHAPES) {
    for (std::size_t k = 0; k < NN; k++) {
      const double across = place(k % G), down = place(k / G), t = c[k] * across - s[k] * down;
      s[k] = c[k] * down + s[k] * across;
      c[k] = t;
    }
    take(shapes, c, inside);
    take(shapes, s, inside);
  }
  for (unsigned m = 0; m < SHELL_POWERS; m++) {
    take(powers, x, along);
    for (std::size_t i = 0; i < G; i++) x[i] *= place(i);
  }
  ShellRows out{std::vector<float>(SHELL_POWERS * (G / 2)), std::vector<float>(G * SHELL_POWERS * SHELL_SIDE, 0.0f)};
  for (unsigned p = 0; p < SHELL_POWERS; p++) {
    const bool odd = p >= SHELL_EVEN;
    const std::vector<double> &power = powers[odd ? 2 * (p - SHELL_EVEN) + 1 : 2 * p];
    for (std::size_t i = 0; i < G / 2; i++) out.powers[p * (G / 2) + i] = float(power[G / 2 + i]);
    // r^n cos n(angle) is even across for an even n, r^n sin n(angle) for an odd one
    for (unsigned n = 0, at = 0; n <= SHELL_SHAPES / 2; n++) {
      if (n == 0 && odd) continue;
      const std::vector<double> &shape = shapes[n == 0 ? 0 : 2 * n - ((n % 2 == 0) != odd ? 1 : 0)];
      for (std::size_t j = 0; j < G; j++) {
        double d = 0;
        for (std::size_t i = 0; i < G; i++) d += shape[j * G + i] * power[i];
        out.has[(j * SHELL_POWERS + p) * SHELL_SIDE + at] = float(d);
      }
      at++;
    }
  }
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
