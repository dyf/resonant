// A port of src/modal/bank.js, policy.js and engine.js: see resonant/modal.hpp.
#include "resonant/modal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "kit.h"
#include "resonant/pmath.hpp"
#include "resonant/coupling.hpp"

namespace resonant {

namespace {
/** JavaScript's Math.max(a, b): NaN if either is. */
double jsMax(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
  if (a == 0 && b == 0) return std::signbit(a) ? b : a;
  return a > b ? a : b;
}
using M2 = std::array<double, 4>;
M2 mul(const M2 &A, const M2 &B) {
  return {A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3], A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3]};
}
}  // namespace

ModalCoef modalCoef(const Spec &spec, const double *P) {
  const Modal &m = spec.modal;
  return {P[m.k], P[m.s0], P[m.s1], m.s2 >= 0 ? P[m.s2] : 0};
}
double modalNonlinear(const Spec &spec, const double *P) {
  return spec.modal.nonlinear >= 0 ? P[spec.modal.nonlinear] : 0;
}

Bank makeBank(const Modes &modes, const ModalCoef &coef, unsigned K, double fs) {
  const double k = coef.k, s0 = coef.s0, s1 = coef.s1, s2 = coef.s2;
  const double wMax = std::min(std::numbers::pi * 0.95, (2 * std::numbers::pi * AUDIBLE_HZ) / fs);
  std::vector<M2> stepMats;
  for (unsigned i = 0; i < modes.count; i++) {
    const double loss = s1 * modes.ell[i] + s2 * modes.lambda[i];
    const double a = (2 - k * modes.lambda[i] - loss) / (1 + s0), b = (1 - s0 - loss) / (1 + s0);
    if (a * a >= 4 * b) break;   // not oscillatory (beyond the scheme's limit)
    const double theta = std::acos(a / (2 * std::sqrt(b)));
    if (K * theta >= wMax) break;   // modes are sorted, so the rest are higher
    stepMats.push_back({a, -b, 1, 0});
  }
  Bank B;
  const unsigned M = unsigned(stepMats.size());
  B.M = M;
  B.K = K;
  B.fs = fs;
  B.C.assign(6 * M, 0);
  B.kin.assign(2 * K * M, 0);
  B.kout.assign(K * M, 0);
  B.cos.assign(M, 0);
  B.inv.assign(M, 0);
  std::vector<M2> pw(K + 1);
  for (unsigned i = 0; i < M; i++) {
    const M2 &S = stepMats[i];
    pw[0] = {1, 0, 0, 1};
    for (unsigned s = 1; s <= K; s++) pw[s] = mul(S, pw[s - 1]);
    const M2 &P = pw[K];
    B.C[i] = float(P[0]);
    B.C[M + i] = float(P[1]);
    B.C[2 * M + i] = float(P[2]);
    B.C[3 * M + i] = float(P[3]);
    double o0 = 0, o1 = 0;
    for (unsigned s = 0; s < K; s++) {
      o0 += pw[s][0];
      o1 += pw[s][1];
    }
    B.C[4 * M + i] = float(o0 / K);
    B.C[5 * M + i] = float(o1 / K);
    for (unsigned s = 0; s < K; s++) {
      const M2 &T = pw[K - 1 - s];   // a kick lands on the displacement after step s
      B.kin[2 * s * M + i] = float(T[0]);
      B.kin[(2 * s + 1) * M + i] = float(T[2]);
      double o = 0;
      for (unsigned r = s + 1; r < K; r++) o += pw[r - s - 1][0];
      B.kout[s * M + i] = float(o / K);
    }
    const double c = S[0] / (2 * std::sqrt(-S[1]));
    B.cos[i] = float(c);
    B.inv[i] = float(1 / (1 - c * c));
  }
  return B;
}

/* ------------------------------ policy ------------------------------ */

bool needsGrid(const Spec &spec, const double *P, const Excitation &ex, unsigned k) {
  if (fingerActive(ex)) return true;
  if (modalNonlinear(spec, P) > 0)
    for (const Hit &h : ex.hits)
      if (h.startS < ex.samp + k && h.startS + h.durS > ex.samp) return true;
  return false;
}

double crashLevel(const Spec &spec, const double *P, const Grid &grid, const float *u, const float *up,
                  const PolicyContext &ctx) {
  const double g = modalNonlinear(spec, P);
  if (!(g > 0) || !ctx.airy) return 0;
  const double E = linearEnergy(*ctx.B, modalCoef(spec, P).k, grid, u, up);
  return E > 0 ? couplingEnergy(ctx.airy, grid, u, g) / E : 0;
}

bool canUseModes(const Spec &spec, const double *P, const Grid &grid, const Excitation &ex, const float *u,
                 const float *up, double since, unsigned k, const PolicyContext &ctx) {
  return since >= MIN_GRID && !needsGrid(spec, P, ex, k) && crashLevel(spec, P, grid, u, up, ctx) < QUIET;
}

/* ------------------------------ engine ------------------------------ */

ModalEngine::ModalEngine(const Spec &spec) : spec_(spec) {}

void ModalEngine::setModes(std::shared_ptr<const Modes> modes, const Grid &grid, std::shared_ptr<const Operators> ops,
                           std::shared_ptr<const StressModes> airy) {
  modes_ = std::move(modes);
  ops_ = std::move(ops);
  airy_ = std::move(airy);
  grid_ = grid;
  ver_++;
  const unsigned count = modes_->count, NI = modes_->NI;
  at_.assign(grid.NN, -1);
  for (std::size_t n = 0; n < grid.ix.size(); n++) at_[grid.ix[n]] = std::int32_t(n);
  x_.assign(count, 0);
  y_.assign(count, 0);
  C_.assign(6 * count, 0);
  proj_.assign(HITS * count, 0);
  kin_.assign(2 * 8 * count, 0);
  kout_.assign(8 * count, 0);
  F_.assign(std::size_t(HITS) * MAX_BATCH * 8, 0);
  tape_.assign(MAX_BATCH, 0);
  u_.assign(NI, 0);
  w_.assign(std::max(NI, count), 0);
  e_.assign(NI, 0);
  cache_.clear();
  bank_ = Bank();
  mk_ = -1;
  reset();
}

void ModalEngine::setParams(const double *P, unsigned K, double fs) {
  P_.assign(P, P + spec_.params.size());
  if (!modes_) return;
  const unsigned old = bank_.K ? bank_.M : 0;
  bank_ = makeBank(*modes_, modalCoef(spec_, P), K, fs);
  if (bank_.K > 8) throw std::invalid_argument("modal engine supports at most 8 steps per sample");
  const unsigned M = bank_.M;
  if (M < old) {
    std::fill(x_.begin() + M, x_.end(), 0.0f);
    std::fill(y_.begin() + M, y_.end(), 0.0f);
  }
  weigh();
}

void ModalEngine::setMic(int mk) {
  mk_ = mk;
  weigh();
}

/** Mic weights per mode (the grid engines' 5-point mic, / 3), folded into the output tables. */
void ModalEngine::weigh() {
  if (!bank_.K || mk_ < 0) return;
  const unsigned NI = modes_->NI, M = bank_.M, K = bank_.K;
  const long G = long(grid_.G), NN = long(grid_.NN);
  const float *phi = modes_->phi.data();
  std::vector<std::pair<std::int32_t, double>> taps;
  const std::pair<long, double> at5[5] = {{mk_, 1}, {mk_ - 1, 0.5}, {mk_ + 1, 0.5}, {mk_ - G, 0.5}, {mk_ + G, 0.5}};
  for (const auto &[k, w] : at5)
    if (k >= 0 && k < NN && at_[std::size_t(k)] >= 0) taps.emplace_back(at_[std::size_t(k)], w / 3);
  std::vector<float> m(M);
  for (unsigned i = 0; i < M; i++) {
    double s = 0;
    for (const auto &[n, w] : taps) s += w * double(phi[std::size_t(i) * NI + std::size_t(n)]);
    m[i] = float(s);
  }
  std::copy_n(bank_.C.begin(), 4 * M, C_.begin());
  for (unsigned i = 0; i < M; i++) {
    C_[4 * M + i] = float(double(bank_.C[4 * M + i]) * m[i]);
    C_[5 * M + i] = float(double(bank_.C[5 * M + i]) * m[i]);
  }
  for (unsigned s = 0; s < K; s++)
    for (unsigned i = 0; i < M; i++) kout_[s * M + i] = float(double(bank_.kout[s * M + i]) * m[i]);
  std::copy(bank_.kin.begin(), bank_.kin.end(), kin_.begin());
}

void ModalEngine::reset() {
  if (!modes_) return;
  std::fill(x_.begin(), x_.end(), 0.0f);
  std::fill(y_.begin(), y_.end(), 0.0f);
  std::fill(e_.begin(), e_.end(), 0.0f);
}

/** Spatial weights of a hit on every mode. Kicks push the plate down, like the grid's hits. */
const std::vector<float> &ModalEngine::hitWeights(const Hit &h) {
  for (const Cached &c : cache_)
    if (c.ver == ver_ && c.h.x == h.x && c.h.y == h.y && c.h.w == h.w && c.h.amp == h.amp && c.h.durS == h.durS &&
        c.h.startS == h.startS)
      return c.p;
  const unsigned NI = modes_->NI, count = modes_->count;
  const int G = int(grid_.G);
  const float *phi = modes_->phi.data();
  const double w = jsMax(0.7, h.w), r = std::ceil(4 * w);
  std::vector<std::pair<std::int32_t, double>> cells;
  for (double j = std::floor(h.y - r); j <= h.y + r; j++)
    for (double i = std::floor(h.x - r); i <= h.x + r; i++) {
      if (i < 0 || j < 0 || i >= G || j >= G) continue;
      const std::int32_t n = at_[std::size_t(j) * std::size_t(G) + std::size_t(i)];
      if (n < 0) continue;
      const double dx = i + 0.5 - h.x, dy = j + 0.5 - h.y;
      cells.emplace_back(n, -pm::exp(-(dx * dx + dy * dy) / (2 * w * w)));
    }
  std::vector<float> p(count);
  for (unsigned i = 0; i < count; i++) {
    double s = 0;
    for (const auto &[n, g] : cells) s += g * double(phi[std::size_t(i) * NI + std::size_t(n)]);
    p[i] = float(s);
  }
  if (cache_.size() >= 16) cache_.erase(cache_.begin());
  cache_.push_back({h, ver_, std::move(p)});
  return cache_.back().p;
}

std::span<const float> ModalEngine::run(unsigned n, const Excitation &ex) {
  const unsigned M = bank_.M, K = bank_.K, count = modes_->count;
  out_.resize(n);
  for (unsigned t0 = 0; t0 < n; t0 += MAX_BATCH) {
    const unsigned m = std::min(MAX_BATCH, n - t0);
    const double samp = ex.samp + t0;
    std::vector<const Hit *> hits;
    for (const Hit &h : ex.hits)
      if (h.startS < samp + m && h.startS + h.durS > samp) hits.push_back(&h);
    if (hits.size() > HITS) hits.erase(hits.begin(), hits.end() - HITS);
    if (!hits.empty()) {
      std::fill_n(F_.begin(), hits.size() * m * K, 0.0f);
      for (std::size_t hi = 0; hi < hits.size(); hi++) {
        const Hit &h = *hits[hi];
        const double steps = h.durS * K, start = (h.startS - samp) * K,
                     peak = ((h.amp / stepScale(K, bank_.fs)) * 2) / steps;
        for (double g = std::max(0.0, std::ceil(start)); g < double(m) * K; g++) {
          const double ph = (g - start) / std::max(steps, 1.0);
          if (ph >= 1) break;
          if (ph >= 0) {
            const double q = pm::sin(std::numbers::pi * ph);
            F_[hi * m * K + std::size_t(g)] = float(peak * q * q);
          }
        }
        const std::vector<float> &p = hitWeights(h);
        std::copy_n(p.begin(), M, proj_.begin() + std::ptrdiff_t(hi * count));
      }
      // proj rows are 'count' apart but md_run expects M: pack them
      if (count != M)
        for (std::size_t hi = 1; hi < hits.size(); hi++)
          std::memmove(&proj_[hi * M], &proj_[hi * count], M * sizeof(float));
    }
    md_run(m, M, K, x_.data(), y_.data(), C_.data(), unsigned(hits.size()), proj_.data(), F_.data(), kin_.data(),
           kout_.data(), tape_.data());
    std::copy_n(tape_.begin(), m, out_.begin() + t0);
  }
  return out_;
}

void ModalEngine::fromGrid(const float *cur, const float *prev) {
  const unsigned NI = modes_->NI, M = bank_.M;
  for (auto [src, dst] : {std::pair<const float *, float *>{cur, x_.data()}, {prev, y_.data()}}) {
    for (unsigned n = 0; n < NI; n++) u_[n] = src[grid_.ix[n]];
    md_project(M, NI, modes_->phi.data(), u_.data(), dst);
    std::fill(dst + M, dst + modes_->count, 0.0f);
  }
}

GridState ModalEngine::toGrid() {
  const unsigned NI = modes_->NI, M = bank_.M;
  const std::size_t NN = grid_.NN;
  auto grid = [&](float *src) {
    md_expand(M, NI, modes_->phi.data(), src, u_.data(), 0);
    std::vector<float> g(NN, 0);
    for (unsigned n = 0; n < NI; n++) g[grid_.ix[n]] = u_[n];
    return g;
  };
  GridState out;
  out.cur = grid(x_.data());
  out.prev = grid(y_.data());
  std::vector<double> v(NI);
  for (const ModalCarry &c : spec_.modal.carries) {
    const std::vector<float> &src = c.ofPrev ? out.prev : out.cur;
    for (unsigned n = 0; n < NI; n++) v[n] = src[grid_.ix[n]];
    const std::vector<double> r = spmv(ops_->at(c.op), v.data());
    std::vector<float> g(NN, 0);
    for (unsigned n = 0; n < NI; n++) g[grid_.ix[n]] = float(r[n]);
    out.carries[c.name] = std::move(g);
  }
  const auto e = field().second;
  out.e.assign(e.begin(), e.end());
  const double gamma = P_.empty() ? 0 : modalNonlinear(spec_, P_.data());
  out.r = std::sqrt(2 * (couplingEnergy(airy_.get(), grid_, out.cur.data(), gamma) + VK_EPS));
  return out;
}

std::pair<std::span<const float>, std::span<const float>> ModalEngine::field(double decay) {
  const unsigned NI = modes_->NI, M = bank_.M;
  const std::size_t NN = grid_.NN;
  for (unsigned i = 0; i < M; i++) {
    const double a = x_[i], b = y_[i];
    w_[i] = float(jsMax(0, (a * a - 2 * a * b * double(bank_.cos[i]) + b * b) * double(bank_.inv[i])));
  }
  md_expand(M, NI, modes_->phi.data(), w_.data(), u_.data(), 1);
  for (unsigned n = 0; n < NI; n++) e_[n] = float(jsMax(std::sqrt(double(u_[n])), double(e_[n]) * decay));
  md_expand(M, NI, modes_->phi.data(), x_.data(), u_.data(), 0);
  fu_.assign(NN, 0);
  fe_.assign(NN, 0);
  for (unsigned n = 0; n < NI; n++) {
    fu_[grid_.ix[n]] = u_[n];
    fe_[grid_.ix[n]] = e_[n];
  }
  return {fu_, fe_};
}

void ModalEngine::retime(double ratio) {
  if (!modes_) return;
  for (unsigned i = 0; i < modes_->count; i++) y_[i] = float(double(x_[i]) - (double(x_[i]) - double(y_[i])) / ratio);
}

void ModalEngine::setGlow(const float *e) {
  for (std::size_t n = 0; n < grid_.ix.size(); n++) e_[n] = e[grid_.ix[n]];
}

PolicyContext ModalEngine::ctx() const {
  PolicyContext c;
  c.airy = airy_.get();
  if (ops_) {
    auto it = ops_->find("B");
    if (it != ops_->end()) c.B = &it->second;
  }
  return c;
}

}  // namespace resonant
