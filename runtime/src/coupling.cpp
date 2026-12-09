// A port of the helpers in src/engine/coupling.js: see resonant/coupling.hpp.
#include "resonant/coupling.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace resonant {

namespace {

/** CSR product A' A, entries in the order the JavaScript's Maps keep them. */
Csr gram(const Csr &A) {
  const unsigned n = A.n;
  std::vector<std::vector<std::pair<std::int32_t, double>>> cols(n);
  for (unsigned r = 0; r < n; r++)
    for (std::int32_t s = A.ptr[r]; s < A.ptr[r + 1]; s++) {
      auto &c = cols[std::size_t(A.col[std::size_t(s)])];
      const double a = A.val[std::size_t(s)];
      for (std::int32_t t = A.ptr[r]; t < A.ptr[r + 1]; t++) {
        const std::int32_t j = A.col[std::size_t(t)];
        const double v = a * A.val[std::size_t(t)];
        auto it = std::find_if(c.begin(), c.end(), [&](const auto &p) { return p.first == j; });
        if (it == c.end()) c.emplace_back(j, 0 + v);
        else it->second += v;
      }
    }
  Csr M;
  M.n = n;
  M.ptr.assign(n + 1, 0);
  for (unsigned i = 0; i < n; i++) {
    for (const auto &[j, v] : cols[i]) {
      M.col.push_back(j);
      M.val.push_back(v);
    }
    M.ptr[i + 1] = std::int32_t(M.col.size());
  }
  return M;
}

/** The smoothed second differences as weight, dx, dy terms (nonzero weights only) and their scale. */
struct Term {
  double c;
  int dx, dy;
};
struct Stencil {
  std::vector<Term> terms;
  double scale;
};
const std::array<Stencil, 3> &stencils() {
  static const std::array<Stencil, 3> S = [] {
    const double X[5] = {1, 0, -2, 0, 1}, W[3] = {1, 2, 1}, D[5] = {-1, -2, 0, 2, 1};
    std::array<Stencil, 3> s{Stencil{{}, 1.0 / 16}, Stencil{{}, 1.0 / 16}, Stencil{{}, 1.0 / 64}};
    auto put = [](Stencil &st, double c, int i, int j) {
      if (c != 0) st.terms.push_back({c, i, j});
    };
    for (int j = -1; j <= 1; j++)
      for (int i = -2; i <= 2; i++) put(s[0], X[i + 2] * W[j + 1], i, j);
    for (int j = -2; j <= 2; j++)
      for (int i = -1; i <= 1; i++) put(s[1], W[i + 1] * X[j + 2], i, j);
    for (int j = -2; j <= 2; j++)
      for (int i = -2; i <= 2; i++) put(s[2], D[i + 2] * D[j + 2], i, j);
    return s;
  }();
  return S;
}

double d2(const Stencil &st, const float *u, long k, long G) {
  double s = 0;
  for (const Term &t : st.terms) s += t.c * double(u[k + t.dx + t.dy * G]);
  return s * st.scale;
}

}  // namespace

StressModes airyModes(const Csr &L, const Grid &grid, unsigned want, CouplingKind kind) {
  StressModes out;
  out.kind = kind;
  out.NI = unsigned(grid.ix.size());
  if (kind == CouplingKind::stretch) return out;
  const Modes all = solveModes(gram(L), L, grid);
  unsigned na = std::min(want, all.count);
  while (na > 0 && na < all.count && all.lambda[na] - all.lambda[na - 1] < 1e-6 * all.lambda[na]) na++;
  out.na = na;
  out.psi.resize(std::size_t(na) * all.NI);
  for (unsigned n = 0; n < na; n++) {
    const double s = 1 / std::sqrt(all.lambda[n]);
    for (std::size_t c = 0; c < all.NI; c++)
      out.psi[n * all.NI + c] = float(double(all.phi[n * all.NI + c]) * s);
  }
  return out;
}

double couplingEnergy(const StressModes *airy, const Grid &grid, const float *u, double gamma) {
  if (!(gamma > 0) || !airy) return 0;
  const long G = long(grid.G);
  if (airy->kind == CouplingKind::stretch) {
    double s = 0;
    for (unsigned k0 : grid.ix) {
      const long k = long(k0);
      const double gx = 0.5 * (double(u[k + 1]) - double(u[k - 1])), gy = 0.5 * (double(u[k + G]) - double(u[k - G])),
                   q = 0.5 * (gx * gx + gy * gy);
      s += q * q;
    }
    return 0.5 * gamma * s;
  }
  const auto &S = stencils();
  std::vector<double> g(airy->na, 0);
  for (std::size_t c = 0; c < grid.ix.size(); c++) {
    const long k = long(grid.ix[c]);
    const double xx = d2(S[0], u, k, G), yy = d2(S[1], u, k, G), xy = d2(S[2], u, k, G), N = 2 * (xx * yy - xy * xy);
    for (unsigned n = 0; n < airy->na; n++) g[n] += double(airy->psi[n * airy->NI + c]) * N;
  }
  double V = 0;
  for (double v : g) V += v * v;
  return 0.5 * gamma * V;
}

double linearEnergy(const Csr &B, double k, const Grid &grid, const float *u, const float *up) {
  const std::size_t NI = grid.ix.size();
  std::vector<double> a(NI), v(NI);
  for (std::size_t c = 0; c < NI; c++) {
    a[c] = u[grid.ix[c]];
    v[c] = double(u[grid.ix[c]]) - double(up[grid.ix[c]]);
  }
  const std::vector<double> Ba = spmv(B, a.data());
  double E = 0;
  for (std::size_t c = 0; c < NI; c++) E += 0.5 * v[c] * v[c] + 0.5 * k * a[c] * Ba[c];
  return E;
}

}  // namespace resonant
