// A port of src/modal/eigh.js: see resonant/eigh.hpp.
#include "resonant/eigh.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace resonant {

namespace {

/* ------------------------------ eigh ------------------------------ */

void tred2(std::vector<double> &V, std::vector<double> &d, std::vector<double> &e, unsigned n) {
  for (unsigned j = 0; j < n; j++) d[j] = V[(n - 1) * n + j];
  for (unsigned i = n - 1; i > 0; i--) {
    double scale = 0, h = 0;
    for (unsigned k = 0; k < i; k++) scale += std::fabs(d[k]);
    if (scale == 0) {
      e[i] = d[i - 1];
      for (unsigned j = 0; j < i; j++) {
        d[j] = V[(i - 1) * n + j];
        V[i * n + j] = 0;
        V[j * n + i] = 0;
      }
    } else {
      for (unsigned k = 0; k < i; k++) {
        d[k] /= scale;
        h += d[k] * d[k];
      }
      double f = d[i - 1], g = std::sqrt(h);
      if (f > 0) g = -g;
      e[i] = scale * g;
      h -= f * g;
      d[i - 1] = f - g;
      for (unsigned j = 0; j < i; j++) e[j] = 0;
      for (unsigned j = 0; j < i; j++) {
        f = d[j];
        V[j * n + i] = f;
        g = e[j] + V[j * n + j] * f;
        for (unsigned k = j + 1; k + 1 <= i; k++) {
          g += V[k * n + j] * d[k];
          e[k] += V[k * n + j] * f;
        }
        e[j] = g;
      }
      f = 0;
      for (unsigned j = 0; j < i; j++) {
        e[j] /= h;
        f += e[j] * d[j];
      }
      const double hh = f / (h + h);
      for (unsigned j = 0; j < i; j++) e[j] -= hh * d[j];
      for (unsigned j = 0; j < i; j++) {
        f = d[j];
        g = e[j];
        for (unsigned k = j; k + 1 <= i; k++) V[k * n + j] -= f * e[k] + g * d[k];
        d[j] = V[(i - 1) * n + j];
        V[i * n + j] = 0;
      }
    }
    d[i] = h;
  }
  for (unsigned i = 0; i + 1 < n; i++) {
    V[(n - 1) * n + i] = V[i * n + i];
    V[i * n + i] = 1;
    const double h = d[i + 1];
    if (h != 0) {
      for (unsigned k = 0; k <= i; k++) d[k] = V[k * n + i + 1] / h;
      for (unsigned j = 0; j <= i; j++) {
        double g = 0;
        for (unsigned k = 0; k <= i; k++) g += V[k * n + i + 1] * V[k * n + j];
        for (unsigned k = 0; k <= i; k++) V[k * n + j] -= g * d[k];
      }
    }
    for (unsigned k = 0; k <= i; k++) V[k * n + i + 1] = 0;
  }
  for (unsigned j = 0; j < n; j++) {
    d[j] = V[(n - 1) * n + j];
    V[(n - 1) * n + j] = 0;
  }
  V[(n - 1) * n + n - 1] = 1;
  e[0] = 0;
}

void tql2(std::vector<double> &W, std::vector<double> &d, std::vector<double> &e, unsigned n) {
  for (unsigned i = 1; i < n; i++) e[i - 1] = e[i];
  e[n - 1] = 0;
  double f = 0, tst1 = 0;
  const double eps = 0x1p-52;
  for (unsigned l = 0; l < n; l++) {
    tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
    unsigned m = l;
    while (m < n) {
      if (std::fabs(e[m]) <= eps * tst1) break;
      m++;
    }
    if (m > l) {
      do {
        double g = d[l], p = (d[l + 1] - g) / (2 * e[l]), r = jsHypot(p, 1);
        if (p < 0) r = -r;
        d[l] = e[l] / (p + r);
        d[l + 1] = e[l] * (p + r);
        const double dl1 = d[l + 1];
        double h = g - d[l];
        for (unsigned i = l + 2; i < n; i++) d[i] -= h;
        f += h;
        p = d[m];
        double c = 1, c2 = c, c3 = c, s = 0, s2 = 0;
        const double el1 = e[l + 1];
        for (int i = int(m) - 1; i >= int(l); i--) {
          c3 = c2;
          c2 = c;
          s2 = s;
          g = c * e[i];
          h = c * p;
          r = jsHypot(p, e[i]);
          e[i + 1] = s * r;
          s = e[i] / r;
          c = p / r;
          p = c * d[i] - s * g;
          d[i + 1] = h + s * (c * g + s * d[i]);
          double *wa = &W[std::size_t(i) * n], *wb = wa + n;   // rotate eigenvector rows i and i+1
          for (unsigned k = 0; k < n; k++) {
            const double b = wb[k], a = wa[k];
            wb[k] = s * a + c * b;
            wa[k] = c * a - s * b;
          }
        }
        p = (-s * s2 * c3 * el1 * e[l]) / dl1;
        e[l] = s * p;
        d[l] = c * p;
      } while (std::fabs(e[l]) > eps * tst1);
    }
    d[l] += f;
    e[l] = 0;
  }
}

}  // namespace

/* ------------------------------ public ------------------------------ */

double jsHypot(const double *v, std::size_t n) {
  double max = 0;
  bool nan = false;
  for (std::size_t i = 0; i < n; i++) {
    if (std::isnan(v[i])) nan = true;
    else max = std::max(max, std::fabs(v[i]));
  }
  if (max == std::numeric_limits<double>::infinity()) return max;
  if (nan) return std::numeric_limits<double>::quiet_NaN();
  if (max == 0) return 0;
  // Kahan summation, normalised to the largest (V8's src/builtins/math.tq MathHypot)
  double sum = 0, compensation = 0;
  for (std::size_t i = 0; i < n; i++) {
    const double x = std::fabs(v[i]) / max, summand = x * x - compensation, preliminary = sum + summand;
    compensation = (preliminary - sum) - summand;
    sum = preliminary;
  }
  return std::sqrt(sum) * max;
}

Eigen eigh(const double *A, unsigned n) {
  Eigen out;
  if (n == 0) return out;
  std::vector<double> V(A, A + std::size_t(n) * n), d(n), e(n);
  tred2(V, d, e, n);
  std::vector<double> W(std::size_t(n) * n);   // transpose: eigenvector rows
  for (unsigned i = 0; i < n; i++)
    for (unsigned j = 0; j < n; j++) W[std::size_t(j) * n + i] = V[std::size_t(i) * n + j];
  tql2(W, d, e, n);
  std::vector<unsigned> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return d[a] < d[b]; });
  out.values.resize(n);
  out.vectors.resize(std::size_t(n) * n);
  for (unsigned r = 0; r < n; r++) {
    out.values[r] = d[order[r]];
    std::copy_n(&W[std::size_t(order[r]) * n], n, &out.vectors[std::size_t(r) * n]);
  }
  return out;
}

}  // namespace resonant
