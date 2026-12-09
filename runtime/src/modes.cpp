// A port of src/modal/eigh.js and src/modal/modes.js: see resonant/modes.hpp.
#include "resonant/modes.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

#include "resonant/core.hpp"

namespace resonant {

namespace {

constexpr int STENCIL_RADIUS = 2;                      // src/lang/lang.js
constexpr int SPACING = 2 * STENCIL_RADIUS + 1;        // impulses this far apart never see each other's responses

/** Entries in the order they were first set, as a JavaScript Map keeps them (sums run in that order). */
struct OrderedRow {
  std::vector<std::pair<std::int32_t, double>> e;
  double *find(std::int32_t j) {
    for (auto &p : e)
      if (p.first == j) return &p.second;
    return nullptr;
  }
  void set(std::int32_t j, double v) {
    if (double *w = find(j)) *w = v;
    else e.emplace_back(j, v);
  }
  void add(std::int32_t j, double v) {
    if (double *w = find(j)) *w += v;
    else e.emplace_back(j, 0 + v);
  }
};

/** Offset in [-R, R] from coordinate i to the nearest coordinate congruent to a (mod SPACING). */
int nearestOffset(int i, int a) {
  int d = (((a - i) % SPACING) + SPACING) % SPACING;
  if (d > STENCIL_RADIUS) d -= SPACING;
  return d;
}

/** Columns (row, value pairs) -> CSR of the symmetrised matrix. */
Csr toCSR(const std::vector<std::vector<std::pair<std::int32_t, double>>> &cols, unsigned n) {
  std::vector<OrderedRow> rows(n);
  for (std::size_t j = 0; j < cols.size(); j++)
    for (const auto &[r, v] : cols[j]) rows[std::size_t(r)].set(std::int32_t(j), v);
  std::vector<std::int32_t> ptr(n + 1, 0), col;
  std::vector<double> val;
  for (unsigned i = 0; i < n; i++) {
    for (const auto &[j, v] : rows[i].e) {
      const double *mirror = rows[std::size_t(j)].find(std::int32_t(i));
      if (j < std::int32_t(i) && mirror) continue;   // handled with the mirror entry
      col.push_back(j);
      val.push_back(mirror ? 0.5 * (v + *mirror) : v);
    }
    ptr[i + 1] = std::int32_t(col.size());
  }
  // expand the upper triangle into a full symmetric CSR
  std::vector<std::vector<std::pair<std::int32_t, double>>> full(n);
  for (unsigned i = 0; i < n; i++)
    for (std::int32_t t = ptr[i]; t < ptr[i + 1]; t++) {
      const std::int32_t j = col[std::size_t(t)];
      const double v = val[std::size_t(t)];
      full[i].emplace_back(j, v);
      if (j != std::int32_t(i)) full[std::size_t(j)].emplace_back(std::int32_t(i), v);
    }
  Csr M;
  M.n = n;
  M.ptr.assign(n + 1, 0);
  for (unsigned i = 0; i < n; i++) {
    for (const auto &[j, v] : full[i]) {
      M.col.push_back(j);
      M.val.push_back(v);
    }
    M.ptr[i + 1] = std::int32_t(M.col.size());
  }
  return M;
}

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

/* ---------------------------- symmetry ---------------------------- */

/** A basis vector over inside cells, sparse. */
struct Vec {
  std::vector<std::int32_t> idx;
  std::vector<double> w;
};
struct Block {
  std::vector<Vec> basis;
  const std::vector<std::int32_t> *partner = nullptr;   // maps eigenvectors onto a second block's (same values)
};
/** The mirrors x, y, t (transpose) as cell permutations, those that map inside to inside and commute with B. */
struct Symmetries {
  bool has[3] = {false, false, false};
  std::vector<std::int32_t> perm[3];
};

bool commutes(const Csr &B, const std::vector<std::int32_t> &perm) {
  double scale = 0;
  for (double v : B.val) scale = std::max(scale, std::fabs(v));
  for (unsigned i = 0; i < B.n; i++) {
    const std::int32_t pi = perm[i];
    for (std::int32_t t = B.ptr[i]; t < B.ptr[i + 1]; t++) {
      const std::int32_t want = perm[std::size_t(B.col[std::size_t(t)])];
      double w = 0;
      for (std::int32_t s = B.ptr[std::size_t(pi)]; s < B.ptr[std::size_t(pi) + 1]; s++)
        if (B.col[std::size_t(s)] == want) w = B.val[std::size_t(s)];   // the last, as a Map keeps it
      if (std::fabs(w - B.val[std::size_t(t)]) > 1e-6 * scale) return false;
    }
  }
  return true;
}

Symmetries symmetries(const Grid &grid, const Csr &B) {
  const unsigned G = grid.G;
  const std::size_t NI = grid.ix.size();
  std::vector<std::int32_t> at(grid.NN, -1);
  for (std::size_t n = 0; n < NI; n++) at[grid.ix[n]] = std::int32_t(n);
  Symmetries found;
  for (int f = 0; f < 3; f++) {
    std::vector<std::int32_t> perm(NI);
    bool ok = true;
    for (std::size_t n = 0; n < NI && ok; n++) {
      const unsigned k = grid.ix[n], i0 = k % G, j0 = k / G;
      const unsigned i = f == 0 ? G - 1 - i0 : f == 1 ? i0 : j0, j = f == 0 ? j0 : f == 1 ? G - 1 - j0 : i0;
      const std::int32_t m = at[std::size_t(j) * G + i];
      if (m < 0) ok = false;
      else perm[n] = m;
    }
    if (ok && commutes(B, perm)) {
      found.has[f] = true;
      found.perm[f] = std::move(perm);
    }
  }
  return found;
}

/** One normalised vector per orbit: sum over group elements of chi(g) e_{g(cell)} (zero vectors dropped). */
std::vector<Vec> orbitVectors(std::size_t NI, const std::vector<const std::vector<std::int32_t> *> &perms,
                              const std::vector<int> &chi) {
  std::vector<std::uint8_t> seen(NI, 0);
  std::vector<Vec> vecs;
  std::vector<double> ws;
  for (std::size_t n = 0; n < NI; n++) {
    if (seen[n]) continue;
    OrderedRow acc;
    for (unsigned g = 0; g < 1u << perms.size(); g++) {
      std::int32_t m = std::int32_t(n);
      int sgn = 1;
      for (std::size_t b = 0; b < perms.size(); b++)
        if ((g >> b) & 1) {
          m = (*perms[b])[std::size_t(m)];
          sgn *= chi[b];
        }
      seen[std::size_t(m)] = 1;
      acc.add(m, sgn);
    }
    Vec v;
    ws.clear();
    for (const auto &[m, w] : acc.e)
      if (w != 0) {
        v.idx.push_back(m);
        ws.push_back(w);
      }
    if (v.idx.empty()) continue;
    const double norm = jsHypot(ws.data(), ws.size());
    for (double w : ws) v.w.push_back(w / norm);
    vecs.push_back(std::move(v));
  }
  return vecs;
}

/** Split a sector's basis (closed under the permutation, up to sign) into +1 and -1 parity blocks. */
std::vector<Block> splitByParity(const std::vector<Vec> &vecs, const std::vector<std::int32_t> &perm) {
  std::vector<std::int32_t> owner(perm.size(), -1);
  for (std::size_t a = 0; a < vecs.size(); a++)
    for (std::int32_t m : vecs[a].idx) owner[std::size_t(m)] = std::int32_t(a);
  std::vector<double> img(perm.size(), 0);
  // perm(v) is +/- another basis vector: its index and the sign
  auto image = [&](const Vec &v) {
    for (std::size_t t = 0; t < v.idx.size(); t++) img[std::size_t(perm[std::size_t(v.idx[t])])] = v.w[t];
    const std::int32_t b = owner[std::size_t(perm[std::size_t(v.idx[0])])];
    const Vec &u = vecs[std::size_t(b)];
    double dot = 0;
    for (std::size_t t = 0; t < u.idx.size(); t++) dot += img[std::size_t(u.idx[t])] * u.w[t];
    for (std::size_t t = 0; t < v.idx.size(); t++) img[std::size_t(perm[std::size_t(v.idx[t])])] = 0;
    if (std::fabs(std::fabs(dot) - 1) > 1e-9) throw std::runtime_error("symmetry split failed");
    return std::pair<std::int32_t, double>(b, dot > 0 ? 1.0 : -1.0);
  };
  Block plus, minus;
  std::vector<std::uint8_t> done(vecs.size(), 0);
  for (std::size_t a = 0; a < vecs.size(); a++) {
    if (done[a]) continue;
    const Vec &v = vecs[a];
    const auto [b, s] = image(v);
    done[a] = done[std::size_t(b)] = 1;
    if (std::size_t(b) == a) {
      (s > 0 ? plus : minus).basis.push_back(v);
      continue;
    }
    const Vec &u = vecs[std::size_t(b)];
    auto mix = [&](double sg) {
      OrderedRow m;
      for (std::size_t t = 0; t < v.idx.size(); t++) m.add(v.idx[t], v.w[t] / std::numbers::sqrt2);
      for (std::size_t t = 0; t < u.idx.size(); t++) m.add(u.idx[t], (sg * s * u.w[t]) / std::numbers::sqrt2);
      Vec out;
      for (const auto &[k, w] : m.e)
        if (std::fabs(w) > 1e-12) {
          out.idx.push_back(k);
          out.w.push_back(w);
        }
      return out;
    };
    plus.basis.push_back(mix(1));
    minus.basis.push_back(mix(-1));
  }
  std::vector<Block> out;
  for (Block *blk : {&plus, &minus})
    if (!blk->basis.empty()) out.push_back(std::move(*blk));
  return out;
}

/** Symmetry-adapted blocks (src/modal/modes.js blocks). */
std::vector<Block> blocks(std::size_t NI, const Symmetries &sym) {
  // the group generated by the x and y mirrors (whichever exist), with 1-D characters
  std::vector<const std::vector<std::int32_t> *> gens;
  for (int g = 0; g < 2; g++)
    if (sym.has[g]) gens.push_back(&sym.perm[g]);
  std::vector<std::pair<std::vector<int>, std::vector<Vec>>> sectors;
  for (unsigned c = 0; c < 1u << gens.size(); c++) {
    std::vector<int> chi;
    for (std::size_t b = 0; b < gens.size(); b++) chi.push_back((c >> b) & 1 ? -1 : 1);
    std::vector<Vec> vecs = orbitVectors(NI, gens, chi);
    sectors.emplace_back(std::move(chi), std::move(vecs));
  }
  std::vector<Block> out;
  if (!(sym.has[2] && gens.size() == 2)) {
    for (auto &s : sectors) out.push_back({std::move(s.second), nullptr});
    return out;
  }
  // the transpose swaps the x and y mirrors: it splits the (+,+) and (-,-) sectors by its own parity, and maps
  // (+,-) onto (-,+)
  for (auto &[chi, vecs] : sectors) {
    if (chi[0] == chi[1])
      for (Block &b : splitByParity(vecs, sym.perm[2])) out.push_back(std::move(b));
    else if (chi[0] == 1)
      out.push_back({std::move(vecs), &sym.perm[2]});
  }
  return out;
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

void spmv(const Csr &M, const double *x, double *y) {
  for (unsigned i = 0; i < M.n; i++) {
    double s = 0;
    for (std::int32_t t = M.ptr[i]; t < M.ptr[i + 1]; t++) s += M.val[std::size_t(t)] * x[M.col[std::size_t(t)]];
    y[i] = s;
  }
}
std::vector<double> spmv(const Csr &M, const double *x) {
  std::vector<double> y(M.n);
  spmv(M, x, y.data());
  return y;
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

Operators probeOperators(Core &core, const Grid &grid) {
  const Spec &spec = core.spec();
  const unsigned G = grid.G;
  const std::size_t NI = grid.ix.size();
  std::vector<std::int32_t> at(grid.NN, -1);
  for (std::size_t n = 0; n < NI; n++) at[grid.ix[n]] = std::int32_t(n);
  core.setup(grid);
  Operators out;
  // one explicit step from (u = probe, u_prev = 0) gives u_next = 2 probe + sign * Op probe: each probe pattern
  // reveals one column of Op per impulse
  for (const Probe &op : spec.modal.operators) {
    std::vector<double> P(spec.params.size(), 0);
    for (const auto &[i, v] : op.params) P[std::size_t(i)] = v;
    std::vector<std::vector<std::pair<std::int32_t, double>>> cols(NI);
    for (int a = 0; a < SPACING; a++)
      for (int b = 0; b < SPACING; b++) {
        core.reset();
        std::span<float> u = core.cur();
        bool any = false;
        for (unsigned k : grid.ix)
          if (int(k % G) % SPACING == a && int(k / G) % SPACING == b) {
            u[k] = 1;
            any = true;
          }
        if (!any) continue;
        Excitation ex;
        core.run(1, P.data(), ex, 1, 48000);
        std::span<const float> r = core.cur();
        for (unsigned k : grid.ix) {
          const int i = int(k % G), j = int(k / G), si = i + nearestOffset(i, a), sj = j + nearestOffset(j, b);
          if (si < 0 || sj < 0 || si >= int(G) || sj >= int(G)) continue;
          const unsigned src = unsigned(sj) * G + unsigned(si);
          if (at[src] < 0) continue;
          const double v = op.sign * (double(r[k]) - (k == src ? 2 : 0));
          if (v != 0) cols[std::size_t(at[src])].emplace_back(at[k], v);
        }
      }
    out[op.name] = toCSR(cols, unsigned(NI));
  }
  core.reset();
  return out;
}

Modes solveModes(const Csr &B, const Csr &L, const Grid &grid, double lambdaMax) {
  const std::size_t NI = B.n;
  const Symmetries sym = symmetries(grid, B);
  struct Mode {
    double lambda;
    std::vector<double> phi;
  };
  std::vector<Mode> modes;
  std::vector<std::int32_t> owner(NI);
  std::vector<double> coef(NI);
  for (const Block &blk : blocks(NI, sym)) {
    const std::vector<Vec> &V = blk.basis;
    const unsigned n = unsigned(V.size());
    std::fill(owner.begin(), owner.end(), -1);
    std::fill(coef.begin(), coef.end(), 0);
    for (unsigned a = 0; a < n; a++)
      for (std::size_t t = 0; t < V[a].idx.size(); t++) {
        owner[std::size_t(V[a].idx[t])] = std::int32_t(a);
        coef[std::size_t(V[a].idx[t])] = V[a].w[t];
      }
    std::vector<double> H(std::size_t(n) * n, 0);
    for (unsigned a = 0; a < n; a++) {   // column a of V' B V
      const Vec &v = V[a];
      for (std::size_t t = 0; t < v.idx.size(); t++) {
        const std::int32_t j = v.idx[t];
        const double w = v.w[t];
        // row j of B, scattered into the block basis (B is symmetric, so column j == row j)
        for (std::int32_t s = B.ptr[std::size_t(j)]; s < B.ptr[std::size_t(j) + 1]; s++) {
          const std::int32_t i = B.col[std::size_t(s)], b = owner[std::size_t(i)];
          if (b >= 0) H[std::size_t(b) * n + a] += coef[std::size_t(i)] * B.val[std::size_t(s)] * w;
        }
      }
    }
    const Eigen eg = eigh(H.data(), n);
    for (unsigned r = 0; r < n; r++) {
      if (eg.values[r] > lambdaMax) break;
      std::vector<double> phi(NI, 0);
      for (unsigned a = 0; a < n; a++) {
        const double z = eg.vectors[std::size_t(r) * n + a];
        if (z == 0) continue;
        const Vec &v = V[a];
        for (std::size_t t = 0; t < v.idx.size(); t++) phi[std::size_t(v.idx[t])] += z * v.w[t];
      }
      if (blk.partner) {
        std::vector<double> q(NI);
        for (std::size_t i = 0; i < NI; i++) q[std::size_t((*blk.partner)[i])] = phi[i];
        modes.push_back({eg.values[r], std::move(phi)});
        modes.push_back({eg.values[r], std::move(q)});
      } else {
        modes.push_back({eg.values[r], std::move(phi)});
      }
    }
  }
  std::stable_sort(modes.begin(), modes.end(), [](const Mode &a, const Mode &b) { return a.lambda < b.lambda; });
  Modes out;
  out.count = unsigned(modes.size());
  out.NI = unsigned(NI);
  out.lambda.resize(out.count);
  out.ell.resize(out.count);
  out.phi.resize(std::size_t(out.count) * NI);
  std::vector<double> tmp(NI);
  for (unsigned r = 0; r < out.count; r++) {
    const std::vector<double> &phi = modes[r].phi;
    out.lambda[r] = modes[r].lambda;
    for (std::size_t i = 0; i < NI; i++) out.phi[std::size_t(r) * NI + i] = float(phi[i]);
    spmv(L, phi.data(), tmp.data());
    double s = 0;
    for (std::size_t i = 0; i < NI; i++) s += phi[i] * tmp[i];
    out.ell[r] = -s;
  }
  const char *names = "xyt";
  for (int f = 0; f < 3; f++)
    if (sym.has[f]) out.symmetry += names[f];
  if (out.symmetry.empty()) out.symmetry = "none";
  return out;
}

}  // namespace resonant
