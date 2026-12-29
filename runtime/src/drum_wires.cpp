// The snare wires on a drum's bottom head (drum_parts.hpp).
#include "drum_parts.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <numeric>

namespace resonant::drumparts {

namespace {
/** The main axes of a symmetric n x n matrix (V's columns, the longest first) and their sizes, by Jacobi's rotations. */
struct Axes {
  std::vector<double> V, size;
};
Axes mainAxes(std::vector<double> C, unsigned n) {
  std::vector<double> V(n * n, 0);
  for (unsigned i = 0; i < n; i++) V[i * n + i] = 1;
  const auto turn = [](double &a, double &b, double c, double s) {
    const double x = a, y = b;
    a = c * x - s * y;
    b = s * x + c * y;
  };
  for (unsigned sweep = 0; sweep < 12; sweep++)
    for (unsigned p = 0; p < n; p++)
      for (unsigned q = p + 1; q < n; q++) {
        const double c0 = C[p * n + q];
        if (c0 == 0) continue;
        const double z = (C[q * n + q] - C[p * n + p]) / (2 * c0), t = (z < 0 ? -1 : 1) / (std::fabs(z) + std::sqrt(1 + z * z)),
                     c = 1 / std::sqrt(1 + t * t), s = t * c;
        for (unsigned i = 0; i < n; i++) turn(C[i * n + p], C[i * n + q], c, s);
        for (unsigned i = 0; i < n; i++) turn(C[p * n + i], C[q * n + i], c, s);
        for (unsigned i = 0; i < n; i++) turn(V[i * n + p], V[i * n + q], c, s);
      }
  std::vector<unsigned> by(n);
  std::iota(by.begin(), by.end(), 0u);
  std::stable_sort(by.begin(), by.end(), [&](unsigned x, unsigned y) { return C[x * n + x] > C[y * n + y]; });
  Axes out{std::vector<double>(n * n), {}};
  for (unsigned i = 0; i < n; i++)
    for (unsigned j = 0; j < n; j++) out.V[i * n + j] = V[i * n + by[j]];
  for (unsigned i : by) out.size.push_back(C[i * n + i]);
  return out;
}
}  // namespace

/**
 * The snare wires: WIRES strings of POINTS points each, side by side across the bottom head's middle, along x, each point
 * free to lift off the head and push back on it. The wires lie even about both axes, and so do the head's shapes (even or
 * odd), so four sums over a quarter of the points, one for each class of shape, serve all of them: a quarter of the work.
 * Across the wires the head is smooth, so a few combinations of each class's rows of points do for all ten (NV: 6 with
 * shapes to 17 kHz, 4 to 8 kHz: what is left out is under 1% of the largest, 40 dB down).
 *   WV    the combinations: how much of each a row is, class by class
 *   FQ    each class's shapes in them, at the points of the quarter x > 0, y > 0 (rows: points)
 *   GG    how far a push at one point moves the head at another within the step, in them, class by class
 *   GS    the most a point can move for a push of 1 everywhere: what the solver's passes step by
 * No two wires are alike: each has its own note and pull, always the same ones.
 */
WireModel wireModel(const DrumParams &P, const std::vector<HeadMode> &kept, const std::vector<float> &UDH, double h) {
  constexpr double WIRE_GAP = 0.0022;   // m, from one wire to the next
  const auto [mass, hz, pull, touch, touchLoss, loss, bendLoss, uneven, len] = P.wires;
  const BesselTable &T = table();
  std::size_t first = 0;
  while (first < kept.size() && kept[first].head != 1) first++;
  constexpr unsigned HW = WIRES / 2, HP = POINTS / 2, QP = HW * HP;
  constexpr unsigned ROW = 4 * ((HP + 3) / 4);   // (rows ROW apart, as the solver has them: whole vectors)
  const double a = P.a, dx = len / (POINTS + 1);
  std::size_t n[4] = {0, 0, 0, 0};
  for (std::size_t i = first; i < kept.size(); i++) n[wireClass(kept[i])]++;
  WireModel W;
  W.QP = QP;
  std::vector<double> sum(QP, 0);
  std::vector<float> shapes[4];
  Axes axes[4];
  unsigned NV = 0;
  std::size_t at = first;
  for (unsigned g = 0; g < 4; g++) {
    const std::size_t N = n[g], row = HP * N;
    std::vector<float> &A = shapes[g];
    A.assign(QP * N, 0);
    std::vector<double> C(HW * HW, 0);
    for (unsigned q = 0; q < QP; q++) {
      const double x = (HP + (q % HP) + 1) * dx - len / 2, y = (0.5 + q / HP) * WIRE_GAP, r = std::sqrt(x * x + y * y) / a, th = std::atan2(y, x);
      for (std::size_t i = 0; i < N; i++) {
        const HeadMode &md = kept[at + i];
        A[q * N + i] = float(md.norm * T.at(md.m, md.j * r) * turned(md.sg, md.m * th));
      }
    }
    for (unsigned l = 0; l < HW; l++)
      for (unsigned k = 0; k <= l; k++) {
        double z = 0;
        for (std::size_t i = 0; i < row; i++) z += double(A[l * row + i]) * double(A[k * row + i]);
        C[l * HW + k] = C[k * HW + l] = z;
      }
    axes[g] = mainAxes(std::move(C), HW);
    const std::vector<double> &size = axes[g].size;
    NV = std::max(NV, unsigned(std::count_if(size.begin(), size.end(), [&](double s) { return s > 1e-4 * size[0]; })));   // (sizes squared)
    at += N;
    W.ends[g] = unsigned(at);
  }
  const unsigned RP = NV * HP;
  W.NV = NV;
  W.FQ.assign(RP * (kept.size() - first), 0);
  W.GG.assign(std::size_t(4) * RP * RP + ROW - HP, 0);   // (its rows of HP are read ROW at a time: past the last one too)
  W.WV.assign(std::size_t(4) * HW * NV, 0);
  at = first;
  for (unsigned g = 0; g < 4; g++) {
    const std::size_t N = n[g], o = RP * (at - first), row = HP * N;
    const std::vector<float> &A = shapes[g];
    const std::vector<double> &V = axes[g].V;
    for (unsigned l = 0; l < HW; l++)
      for (unsigned v = 0; v < NV; v++) {
        const double c = V[l * HW + v];
        W.WV[(g * HW + l) * NV + v] = float(c);
        for (std::size_t i = 0; i < row; i++) W.FQ[o + v * row + i] = float(double(W.FQ[o + v * row + i]) + c * double(A[l * row + i]));
      }
    float *G = W.GG.data() + std::size_t(g) * RP * RP;
    for (unsigned q = 0; q < RP; q++)
      for (unsigned r = 0; r <= q; r++) {
        double z = 0;
        for (std::size_t i = 0; i < N; i++) z += double(W.FQ[o + q * N + i]) * double(UDH[at + i]) * double(W.FQ[o + r * N + i]);
        G[q * RP + r] = G[r * RP + q] = float(z);
      }
    for (unsigned q = 0; q < QP; q++)
      for (unsigned r = 0; r <= q; r++) {   // the same between the points themselves
        double z = 0;
        for (unsigned v = 0; v < NV; v++)
          for (unsigned u = 0; u < NV; u++) z += V[(q / HP) * HW + v] * V[(r / HP) * HW + u] * double(G[(v * HP + (q % HP)) * RP + u * HP + (r % HP)]);
        sum[q] += std::fabs(z);
        if (r != q) sum[r] += std::fabs(z);
      }
    at += N;
  }
  W.GS.assign(HW * ROW, 0);
  for (unsigned q = 0; q < QP; q++) W.GS[(q / HP) * ROW + (q % HP)] = float(sum[q]);
  std::uint32_t seed = 12345;
  const auto some = [&] {
    seed = seed * 1664525u + 1013904223u;
    return ((seed >> 8) / 16777216.0) * 2 - 1;
  };
  for (unsigned l = 0; l < WIRES; l++) {
    const double c = std::min(0.95, (2 * len * hz * (1 + uneven * some()) * h) / dx);
    W.wc.push_back(float(c * c));
    W.wp.push_back(float(pull * (1 + uneven * some())));
  }
  W.im = (h * h * WIRES * POINTS) / mass;
  W.kc = touch;
  W.dck = (touchLoss * touch) / h;
  W.wloss = loss * h;
  W.wbend = (bendLoss * h) / (dx * dx);
  return W;
}

}  // namespace resonant::drumparts
