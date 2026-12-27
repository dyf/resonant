// The two-head drums' model and engine: see resonant/kick.hpp.
#include "resonant/kick.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>

#include "resonant/eigh.hpp"
#include "resonant/params.hpp"
#include "resonant/pmath.hpp"

namespace resonant {

namespace {

constexpr double PI = std::numbers::pi;
constexpr unsigned MMAX = 40;
constexpr double XMAX = 520;
constexpr unsigned WIRED_MOST = 4096;   // the bottom head's shapes the wires' kernel has room for (src/parts/components.js eu)
constexpr unsigned CHUNK = 32;   // src/parts/components.js: air-coupling entries a GPU subgroup sums
/** The states that carry over when a drum is retuned (src/parts/drum2.js DRUM2_CARRY). */
const char *const DRUM2_CARRY[] = {"r_batter", "r_reso", "UMm", "UMf0", "UMf1", "Qf0", "Qf1", "zb",
                                   "vb", "hold", "push", "dprev", "UnPrev", "UfPrev", "wm1", "wm2", "xm1", "Fc", "mx", "my1", "my2", "round"};

/** JavaScript's Math.round: the nearest integer, halves up. */
double jsRound(double x) {
  const double r = std::floor(x);
  return x - r >= 0.5 ? r + 1 : r;
}
double hyp(double x, double y) { return jsHypot(x, y); }

/** J_m on a uniform grid for m = 0..M, with cubic (Catmull-Rom) interpolation. */
struct BesselTable {
  unsigned M, n;
  double dx;
  std::vector<double> T;
  BesselTable(unsigned M_, double xmax, double dx_ = 0.02) : M(M_), dx(dx_) {
    n = unsigned(std::ceil(xmax / dx)) + 3;
    T.resize(std::size_t(M + 1) * n);
    for (unsigned i = 0; i < n; i++) {
      const std::vector<double> J = besselJAll(i * dx, M);
      for (unsigned m = 0; m <= M; m++) T[std::size_t(m) * n + i] = J[m];
    }
  }
  double at(unsigned m, double x) const {
    const double t = x / dx;
    const double i = std::min(double(n - 3), std::max(1.0, std::floor(t))), f = t - i;
    const std::size_t o = std::size_t(m) * n + std::size_t(i);
    const double p0 = T[o - 1], p1 = T[o], p2 = T[o + 1], p3 = T[o + 2];
    return p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)));
  }
};
const BesselTable &table() {
  static const BesselTable T(MMAX + 1, XMAX);
  return T;
}

/** Zeros of J_m below xmax, cached per m. */
std::vector<double> jZeros(unsigned m, double xmax) {
  struct Z {
    std::vector<double> list;
    double max;
  };
  static std::mutex lock;
  static std::map<unsigned, Z> cache;
  std::lock_guard<std::mutex> g(lock);
  auto it = cache.find(m);
  if (it == cache.end() || it->second.max < xmax) {
    const BesselTable &T = table();
    std::vector<double> out;
    const double lim = std::min(XMAX - 1, std::max(xmax, it == cache.end() ? 0 : it->second.max) + 20);
    double a = m == 0 ? 0.5 : m * 0.9, fa = T.at(m, a);
    for (double b = a + 0.05; b < lim; b += 0.05) {
      const double fb = T.at(m, b);
      if (fa * fb < 0) {
        double lo = a, hi = b, flo = fa;
        for (int k = 0; k < 50; k++) {
          const double mid = 0.5 * (lo + hi), fm = besselJ(m, mid);
          if (flo * fm <= 0) hi = mid;
          else {
            lo = mid;
            flo = fm;
          }
        }
        out.push_back(0.5 * (lo + hi));
      }
      a = b;
      fa = fb;
    }
    it = cache.insert_or_assign(m, Z{std::move(out), lim - 1}).first;
  }
  std::vector<double> r;
  for (double x : it->second.list)
    if (x <= xmax) r.push_back(x);
  return r;
}

/** Zeros of J_m' (small arguments only: air modes). */
std::vector<double> jpZeros(unsigned m, double xmax) {
  auto f = [m](double x) {
    const std::vector<double> v = besselJAll(x, m + 1);
    return m == 0 ? -v[1] : 0.5 * (v[m - 1] - v[m + 1]);
  };
  std::vector<double> out;
  double a = m == 0 ? 0.1 : std::max(1e-3, m * 0.8), fa = f(a);
  for (double b = a + 0.02; b <= xmax; b += 0.02) {
    const double fb = f(b);
    if (fa * fb < 0) {
      double lo = a, hi = b, flo = fa;
      for (int k = 0; k < 50; k++) {
        const double mid = 0.5 * (lo + hi), fm = f(mid);
        if (flo * fm <= 0) hi = mid;
        else {
          lo = mid;
          flo = fm;
        }
      }
      out.push_back(0.5 * (lo + hi));
    }
    a = b;
    fa = fb;
  }
  return out;
}

/** The beater's face: a disc of radius rad centred x0 from the axis, on the x axis. */
struct Disc {
  double x0, rad;
};
Disc beaterDisc(double x0, double rad) { return {x0, rad}; }
/**
 * A head mode's mean displacement over the beater's face: how hard a stroke there pushes it. A mode solves Helmholtz's
 * equation (k = j / a), and the mean of any solution over a disc is its value at the centre times 2 J1(k rad) / (k rad):
 * exact. (It was sampled at 12 x 32 points, ~2.5 mm apart: the modes whose ripple matched them, ~7 kHz on a 22" kick, came
 * out up to 33 dB too strong, and crowded the kept bank.)
 */
double discWeight(const BesselTable &T, unsigned m, double j, double a, double norm, const Disc &d) {
  const double kr = (j * d.rad) / a;
  return norm * T.at(m, (j * d.x0) / a) * (kr < 1e-9 ? 1 : (2 * T.at(1, kr)) / kr);
}

/**
 * A close mic over the batter, Rayleigh's integral without the travel time: the pressure is sum_i TOP_i a_i'' with
 * TOP_i = rho / (2 pi) * int phi_i(x') / |x - x'| dA' (the head in a baffle). For the mic at angle 0, the angular integral
 * of cos(m theta') / R is done once per order m and radius, then each mode needs one sum over r. Fills TOP0 (batter modes;
 * the resonant head is far from the mic).
 */
void closeMic(const std::vector<HeadMode> &kept, double a, double fm, double hm, std::vector<float> &TOP0) {
  constexpr unsigned NT = 96;
  const double rm = fm * a;
  const BesselTable &T = table();
  unsigned mmax = 0;
  double jmax = 0;
  for (const HeadMode &md : kept) {
    mmax = std::max(mmax, md.m);
    if (md.head == 0) jmax = std::max(jmax, md.j);
  }
  // rings across the radius: two per radian of the highest mode's ripple (a mode J_m(j r/a) turns j radians from the centre
  // to the rim). With a fixed 48, the modes whose ripple matched the rings' spacing (~7 kHz on a 22" kick) stopped
  // cancelling and came out 20-40 dB too loud: a whistle in the click
  const unsigned NR = std::max(48u, unsigned(std::ceil(2 * jmax)));
  std::vector<double> ang(std::size_t(mmax + 1) * NR, 0);
  for (unsigned ir = 0; ir < NR; ir++) {
    const double r = ((ir + 0.5) / NR) * a;
    for (unsigned it = 0; it < NT; it++) {
      const double t = ((it + 0.5) / NT) * 2 * PI, R = std::sqrt(r * r + rm * rm - 2 * r * rm * pm::cos(t) + hm * hm);
      for (unsigned m = 0; m <= mmax; m++) ang[m * NR + ir] += pm::cos(m * t) / R;
    }
  }
  const double dA = (a / NR) * ((2 * PI) / NT);
  for (std::size_t i = 0; i < kept.size(); i++) {
    const HeadMode &md = kept[i];
    if (md.head != 0) continue;
    double s = 0;
    for (unsigned ir = 0; ir < NR; ir++) {
      const double r = ((ir + 0.5) / NR) * a;
      s += r * T.at(md.m, (md.j * r) / a) * ang[md.m * NR + ir];
    }
    TOP0[i] = float((RHO / (2 * PI)) * md.norm * s * dA);
  }
}
/** An angular factor: cos(m t), or sin(m t) for the shape turned a quarter wave. */
double turned(int sg, double x) { return sg ? pm::sin(x) : pm::cos(x); }
/** An angle as 0..63 sixty-fourths of a turn. */
int turn64(double x) { return int(std::fmod(std::fmod(jsRound((x / (2 * PI)) * 64), 64) + 64, 64)); }

/** Weights given for the even head's low shapes (the first of w), as the uneven head's shapes see them. */
template <class T>
std::vector<T> mixed(const LugShapes *lugs, std::vector<T> w) {
  if (!lugs) return w;
  const std::size_t N = lugs->shapes.size();
  std::vector<T> out = w;
  for (std::size_t q = 0; q < N; q++) {
    double s = 0;
    for (std::size_t i = 0; i < N; i++) s += lugs->V[q * N + i] * double(w[i]);
    out[q] = T(s);
  }
  return out;
}

/** How much of a tone at w the inside mic hears straight from the head: none well below cut (Hz), all of it well above. */
double above(double w, double cut) {
  if (!(cut > 0)) return 1;
  const double x = (2 * PI * cut) / w, r = x * x, r3 = r * r * r;
  return 1 / (1 + r3 * r3);
}
// Built for AVX2 where the kernels are too (CMakeLists.txt KIT_ARCH): a drum's setup 5 to 15% shorter,
// and the same bits (no fused steps)
#if defined(__x86_64__) || defined(_M_X64)
#define RESONANT_WIDE __attribute__((target("avx2")))
#else
#define RESONANT_WIDE
#endif
/** One ring of the head as the mic hears it, by frequency (q) and shape (m): the turning c + i s summed over its angles. */
RESONANT_WIDE void ringSums(std::size_t NF, std::size_t nm, std::size_t NT, const double *__restrict ct, const double *__restrict dc,
                            const double *__restrict ds, double *__restrict c, double *__restrict s, double *__restrict u, double *__restrict v) {
  for (std::size_t q = 0; q < NF; q++, u += nm, v += nm)
    for (std::size_t t = 0; t < NT; t++) {
      const double x = c[t], y = s[t], *__restrict k = ct + t * nm;
      for (std::size_t m = 0; m < nm; m++) {
        u[m] += x * k[m];
        v[m] += y * k[m];
      }
      c[t] = x * dc[t] - y * ds[t];
      s[t] = y * dc[t] + x * ds[t];
    }
}
/**
 * The mic over the batter with the time sound takes to it from each point of the head: p(t) = rho / (2 pi) int
 * a''(t - R/c) / R. A mode rings at one frequency, so a delay turns it: the pressure is sum_i TOP_i a_i'' + TOS_i a_i' with
 * TOP the integral of cos(w R/c) / R and TOS w times that of sin(w R/c) / R (R from the head's nearest point: the delay all
 * share is left out). The mic inside the shell (cut: Hz) hears the head this way only above the coupled air's modes, which
 * bring what is below: each mode's share fades in round there; and the delay stays, to lie right with them. The integral
 * round the head is done at every 200 Hz and read between with a cubic; its phase is taken from the middle distance, so it
 * turns slowly from one frequency to the next. The bottom head (head 1), off the floor, the same way (share: of what comes
 * back).
 */
void travelMic(const std::vector<HeadMode> &kept, double a, double fm, double hm, std::vector<float> &TOP0, std::vector<float> &TOS0, double cut = 0, int head = 0,
               double share = 1) {
  double jm = 0, wm = 0;
  unsigned mm = 0;
  for (const HeadMode &md : kept)
    if (md.head == head) {
      jm = std::max(jm, md.j);
      wm = std::max(wm, md.w);
      mm = std::max(mm, md.m);
    }
  const BesselTable &T = table();
  const double dw = 2 * PI * 200, rm = fm * a;
  const std::size_t NR = std::size_t(std::max(48.0, std::ceil(1.5 * jm))), NT = 80, NF = std::size_t(std::floor(wm / dw)) + 4, nm = mm + 1;
  std::vector<double> R(NR * NT), ct(NT * nm);
  double near = 1e300, far = 0;
  for (std::size_t t = 0; t < NT; t++) {
    const double th = ((double(t) + 0.5) / double(NT)) * PI, c = pm::cos(th);
    for (std::size_t m = 0; m < nm; m++) ct[t * nm + m] = pm::cos(double(m) * th);
    for (std::size_t r = 0; r < NR; r++) {
      const double x = ((double(r) + 0.5) / double(NR)) * a, y = std::sqrt(x * x + rm * rm - 2 * x * rm * c + hm * hm);
      R[r * NT + t] = y;
      near = std::min(near, y);
      far = std::max(far, y);
    }
  }
  const double mid = 0.5 * (near + far);
  std::vector<double> A(NF * nm * NR), B(NF * nm * NR), u(NF * nm), v(NF * nm), c(NT), s(NT), dc(NT), ds(NT);
  for (std::size_t r = 0; r < NR; r++) {
    for (std::size_t t = 0; t < NT; t++) {
      const double y = R[r * NT + t], p = (dw * (y - mid)) / C_AIR;
      dc[t] = pm::cos(p);
      ds[t] = pm::sin(p);
      c[t] = dc[t] / y;
      s[t] = -ds[t] / y;
    }
    std::fill(u.begin(), u.end(), 0);
    std::fill(v.begin(), v.end(), 0);
    ringSums(NF, nm, NT, ct.data(), dc.data(), ds.data(), c.data(), s.data(), u.data(), v.data());
    for (std::size_t i = 0; i < NF * nm; i++) {
      A[i * NR + r] = u[i];
      B[i * NR + r] = v[i];
    }
  }
  const double dA = (a / double(NR)) * ((2 * PI) / double(NT));
  const std::size_t n = nm * NR;
  for (std::size_t i = 0; i < kept.size(); i++) {
    const HeadMode &md = kept[i];
    if (md.head != head) continue;
    const double z = md.w / dw, l = std::floor(z), e = z - l;
    const std::size_t o = (std::size_t(l) * nm + md.m) * NR;
    const double g0 = (-e * (e - 1) * (e - 2)) / 6, g1 = ((e + 1) * (e - 1) * (e - 2)) / 2, g2 = (-(e + 1) * e * (e - 2)) / 2,
                 g3 = ((e + 1) * e * (e - 1)) / 6;
    double x = 0, y = 0;
    for (std::size_t r = 0; r < NR; r++) {
      const double f = (double(r) + 0.5) / double(NR), k = f * a * T.at(md.m, md.j * f);
      const std::size_t p = o + r;
      x += k * (g0 * A[p] + g1 * A[p + n] + g2 * A[p + 2 * n] + g3 * A[p + 3 * n]);
      y += k * (g0 * B[p] + g1 * B[p + n] + g2 * B[p + 2 * n] + g3 * B[p + 3 * n]);
    }
    const double ph = (md.w * (cut > 0 ? mid : mid - near)) / C_AIR, co = pm::cos(ph), si = pm::sin(ph),
                 k = (RHO / (2 * PI)) * md.norm * dA * above(md.w, cut) * share;
    TOP0[i] = float(k * (x * co - y * si));
    TOS0[i] = float(k * (y * co + x * si) * md.w);
  }
}
/**
 * A set of weights without its dust: what is under 1e-9 of the largest (180 dB) is a mode the stroke or the mic misses, and
 * 0. Near a head's centre that is a third of them, some so small (subnormal) that many processors take 100 times longer
 * over each.
 */
std::vector<float> clean(std::vector<float> w) {
  double big = 0;
  for (const float x : w) big = std::max(big, double(std::fabs(x)));
  for (float &x : w)
    if (double(std::fabs(x)) < 1e-9 * big) x = 0;
  return w;
}
/**
 * The close mic's weights when it sits at angle psi from the stroke's direction: the modes are cos(m theta), turning with
 * the stroke; those the lugs make stay where they are, and the mic at its own angle to them. TOP then TOS.
 */
std::vector<float> micTurn(const KickModel &K, double psi) {
  const std::size_t low = K.lugs ? K.lugs->shapes.size() : 0;
  const double own = (K.P.topMic ? (*K.P.topMic)[2] : 0) + K.P.lugTurn;
  const auto one = [&](const std::vector<float> &T0) {
    std::vector<float> w(K.M, 0);
    for (std::size_t i = 0; i < K.kept.size(); i++) {
      const HeadMode &md = K.kept[i];
      w[i] = float(double(T0[i]) * (i < low || (md.head == 1 && K.P.floor[1] > 0) ? turned(md.sg, md.m * own) : pm::cos(md.m * psi)));
    }
    return clean(mixed(K.lugs.get(), std::move(w)));
  };
  std::vector<float> w = one(K.TOP0);
  if (K.P.whole != 0) {
    const std::vector<float> s = one(K.TOS0);
    w.insert(w.end(), s.begin(), s.end());
  } else {
    w.resize(2 * std::size_t(K.M), 0.0f);
  }
  return w;
}
/** The weights of a stroke x0 metres from the centre at angle phi. */
std::vector<float> landing(const KickModel &K, double x0, double phi) {
  const BesselTable &T = table();
  const auto disc = beaterDisc(x0, K.P.beatRad);
  const std::size_t low = K.lugs ? K.lugs->shapes.size() : 0;
  std::vector<float> w(K.M, 0);
  for (std::size_t i = 0; i < K.kept.size(); i++) {
    const HeadMode &md = K.kept[i];
    if (md.head == 0) w[i] = float(discWeight(T, md.m, md.j, K.P.a, md.norm, disc) * (i < low ? turned(md.sg, md.m * (phi + K.P.lugTurn)) : 1));
  }
  return clean(mixed(K.lugs.get(), std::move(w)));
}

/** One drum's six lugs: how far each is from the mean tension, in standard deviations. */
constexpr double LUGS[6] = {-0.609318, -0.145514, 1.641788, 0.665156, -1.571396, 0.019285};
constexpr double LOW = 20;   // shapes with j below this feel the lugs; the finer ones mix too little to hear (0.2-0.5 dB, no pitch)

/** Gauss-Legendre nodes and weights on 0..1. */
struct Gauss {
  std::vector<double> x, w;
  explicit Gauss(unsigned n) : x(n), w(n) {
    for (unsigned i = 0; i < n; i++) {
      double z = pm::cos((PI * (i + 0.75)) / (n + 0.5)), d = 1;
      for (int it = 0; it < 30; it++) {
        double p = 1, o = 0;
        for (unsigned l = 1; l <= n; l++) {
          const double y = ((2.0 * l - 1) * z * p - (l - 1.0) * o) / l;
          o = p;
          p = y;
        }
        d = (n * (z * p - o)) / (z * z - 1);
        z -= p / d;
      }
      x[i] = (z + 1) / 2;
      w[i] = 1 / ((1 - z * z) * d * d);
    }
  }
};

/**
 * The low shapes of a head whose lugs are not equally tight. The tension in the head's plane obeys Laplace's equation, so
 * the lugs' unevenness reaches inwards as (r/a)^q cos(q theta), q = 1, 2, 3 (six lugs show no more). In units of the mean
 * tension and the radius: the stiffness is j^2 on the diagonal plus spread K, K_ij = int f grad phi_i . grad phi_j over the
 * even head's shapes; its eigenvectors are the uneven head's shapes. The tuning does not enter: one for all. One for each
 * spread, kept.
 */
std::shared_ptr<const LugShapes> lugShapes(double spread) {
  static std::mutex lock;
  static std::map<double, std::shared_ptr<const LugShapes>> cache;
  std::lock_guard<std::mutex> hold(lock);
  auto &have = cache[spread];
  if (have) return have;
  auto S = std::make_shared<LugShapes>();
  const BesselTable &T = table();
  for (int sg : {0, 1})
    for (unsigned m = unsigned(sg); m <= MMAX; m++)
      for (double j : jZeros(m, LOW)) S->shapes.push_back({m, j, sg});
  const std::size_t N = S->shapes.size();
  constexpr unsigned NT = 64, NR = 64;
  const Gauss g(NR);
  const double dt = (2 * PI) / NT;
  double f[3][NT];
  for (int q = 1; q <= 3; q++) {
    double a = 0, b = 0;
    for (int l = 0; l < 6; l++) {
      a += LUGS[l] * pm::cos((q * l * PI) / 3);
      b += LUGS[l] * pm::sin((q * l * PI) / 3);
    }
    const double k = (q < 3 ? 2 : 1) / 6.0;
    for (unsigned t = 0; t < NT; t++) f[q - 1][t] = k * (a * pm::cos(q * int(t) * dt) + b * pm::sin(q * int(t) * dt));
  }
  struct Rad {
    double dr[NR], dq[NR], c[NT], s[NT];
  };
  std::vector<Rad> rad(N);
  for (std::size_t n = 0; n < N; n++) {
    const auto &[m, j, sg] = S->shapes[n];
    const double Jm1 = besselJAll(j, m + 1)[m + 1], no = 1 / std::sqrt(((m == 0 ? 2 * PI : PI) / 2) * Jm1 * Jm1);
    for (unsigned i = 0; i < NR; i++) {
      const double x = j * g.x[i], v = T.at(m, x);
      rad[n].dr[i] = no * j * ((m / x) * v - T.at(m + 1, x));
      rad[n].dq[i] = no * (m / g.x[i]) * v;
    }
    for (unsigned t = 0; t < NT; t++) {
      rad[n].c[t] = turned(sg, double(m * t) * dt);
      rad[n].s[t] = sg ? pm::cos(double(m * t) * dt) : -pm::sin(double(m * t) * dt);
    }
  }
  std::vector<double> A(N * N);
  for (std::size_t i = 0; i < N; i++)
    for (std::size_t k = i; k < N; k++) {
      const Rad &x = rad[i], &y = rad[k];
      double sum = 0;
      for (int q = 1; q <= 3; q++) {
        const double *fq = f[q - 1];
        double ar = 0, aq = 0, br = 0, bq = 0;
        for (unsigned t = 0; t < NT; t++) {
          ar += x.c[t] * y.c[t] * fq[t];
          aq += x.s[t] * y.s[t] * fq[t];
        }
        for (unsigned r = 0; r < NR; r++) {
          double w = g.w[r] * g.x[r];
          for (int p = 0; p < q; p++) w *= g.x[r];
          br += w * x.dr[r] * y.dr[r];
          bq += w * x.dq[r] * y.dq[r];
        }
        sum += (ar * br + aq * bq) * dt;
      }
      A[i * N + k] = A[k * N + i] = spread * sum + (i == k ? S->shapes[i].j * S->shapes[i].j : 0);
    }
  Eigen e = eigh(A.data(), unsigned(N));
  S->lam.assign(e.values.begin(), e.values.end());
  S->V.assign(e.vectors.begin(), e.vectors.end());
  S->jj.assign(N, 0);
  for (auto &x : S->axi) x.assign(N, 0);
  for (std::size_t q = 0; q < N; q++)
    for (std::size_t i = 0; i < N; i++) {
      const auto &[m, j, sg] = S->shapes[i];
      const double v = S->V[q * N + i], v2 = v * v;
      S->jj[q] += v2 * j * j;
      if (m == 0) S->axi[0][q] += v2;
      else if (m == 1) S->axi[std::size_t(1 + sg)][q] += v2;
    }
  return have = S;
}

/**
 * How many times heavier the air makes a head's shape m, j (kg/m2 sig): a shape finer than the sound's wavelength holds the
 * air near it, rho / k on each side. Inside, the shell's end closes it off (coth) and the coupled air modes below fmaxCav
 * bring their part of it already; outside, the room's networks bring the fundamental's.
 */
double airMass(unsigned m, double j, double sig, const KickParams &P) {
  const double k = j / P.a, kL = k * P.L, top = (2 * PI * P.fmaxCav) / C_AIR, e = pm::exp(-2 * kL);
  double got = 0;
  for (int p = 0; p < 60; p++) {
    const double kz = (p * PI) / P.L;
    if (k * k + kz * kz < top * top) got += (p > 0 ? 2 : 1) / kL / (1 + (kz * kz) / (k * k));
  }
  return 1 + ((RHO / k) * ((m == 0 && j < 3 ? 0 : 1) + std::max(0.0, (1 + e) / (1 - e) - got))) / sig;
}

/** What a head's shape m, j, moving at w, loses to the air on its open side: Rayleigh's integral in the far field, 1/s. */
double radiates(unsigned m, double j, double w, double norm, double Jm1, double a) {
  const double k = w / C_AIR;
  if (k * a < 0.25 * m) return 0;
  static const Gauss sphere(32);
  const BesselTable &T = table();
  double s = 0;
  for (unsigned i = 0; i < 32; i++) {
    const double sn = pm::sin((sphere.x[i] * PI) / 2), x = k * a * sn;
    double dn = j * j - x * x;
    if (std::fabs(dn) < 1e-3) dn = 1e-3;
    const double I = (a * a * j * Jm1 * T.at(m, x)) / dn;
    s += I * I * sn * sphere.w[i];
  }
  return ((RHO * C_AIR * k * k) / (8 * PI * PI)) * norm * norm * 4 * PI * PI * (m == 0 ? 2 * PI : PI) * s * (PI / 2);
}

/**
 * Overlap of head mode (j, J_{m+1}(j)) with air mode radial profile J_m(s r/a), times the angular factor.
 * int_0^a r J_m(s r/a) J_m(j r/a) dr = a^2 j J_m(s) J_m'(j) / (s^2 - j^2) with J_m'(j) = -J_{m+1}(j).
 */
double overlap(const HeadMode &mode, const AirMode &cm, double a) {
  const double ang = mode.m == 0 ? 2 * PI : PI;
  const double r = (a * a * mode.j * cm.Js * -mode.Jm1) / (cm.s * cm.s - mode.j * mode.j);
  return ang * mode.norm * r;
}

struct System {
  std::vector<HeadMode> modes;
  std::vector<AirMode> cav;
  double kinMax = 0;
  std::shared_ptr<const LugShapes> lugs;
};
System kickSystem(const KickParams &P, double fs) {
  const double a = P.a, L = P.L;
  const BesselTable &T = table();
  const double cB = (2 * PI * a * P.fB) / 2.404825557695773, cR = (2 * PI * a * P.fR) / 2.404825557695773;
  const auto disc = beaterDisc(P.beatX, P.beatRad);
  std::vector<Disc> reachAt;
  for (double f : P.strikeAt) reachAt.push_back(beaterDisc(f * a, P.beatRad));
  System sys;
  struct H {
    int head;
    double c, fmax, sig;
    int sg;
    double jLo, jHi;
  };
  // with uneven lugs the batter's low shapes come first (both turns), then its finer ones (one), then the bottom head's (both)
  if (P.whole != 0) sys.lugs = lugShapes(P.lugSpread);
  const double topR = P.wires[0] > 0 ? std::min(P.fmaxR, 0.4 * fs) : P.fmaxR;   // (no shape the simulation's rate can't follow)
  const std::vector<H> lists =
      sys.lugs ? std::vector<H>{{0, cB, P.fmaxB, P.sigB, 0, 0, LOW}, {0, cB, P.fmaxB, P.sigB, 1, 0, LOW}, {0, cB, P.fmaxB, P.sigB, 0, LOW, XMAX},
                                {1, cR, topR, P.sigR, 0, 0, XMAX}, {1, cR, topR, P.sigR, 1, 0, XMAX}}
               : std::vector<H>{{0, cB, P.fmaxB, P.sigB, 0, 0, XMAX}, {1, cR, P.fmaxR, P.sigR, 0, 0, XMAX}};
  for (const H &hd : lists) {
    const double jmax = hd.jHi == LOW ? LOW : (2 * PI * hd.fmax * a) / hd.c;
    for (unsigned m = unsigned(hd.sg); m <= MMAX; m++)
      for (double j : jZeros(m, std::min(jmax, XMAX - 2))) {
        if (j <= hd.jLo) continue;
        const double Jm1 = besselJAll(j, m + 1)[m + 1];
        const double norm = 1 / std::sqrt(hd.sig * (m == 0 ? 2 * PI : PI) * (a * a / 2) * Jm1 * Jm1);
        double kin = 0, reach = 0;
        if (hd.head == 0) {
          kin = discWeight(T, m, j, a, norm, disc);
          reach = std::fabs(kin);
          for (const auto &d : reachAt) reach = std::max(reach, std::fabs(discWeight(T, m, j, a, norm, d)));
          sys.kinMax = std::max(sys.kinMax, reach);
        }
        const double ja = j / a;
        sys.modes.push_back({hd.head, m, j, (hd.c * j) / a, norm, Jm1, kin, reach, (ja * ja) / hd.sig,
                             m == 0 ? norm * 2 * PI * (a * a * Jm1) / j : 0, hd.sg});
      }
  }
  // air modes
  for (int sg = 0; sg <= (sys.lugs ? 1 : 0); sg++) for (unsigned m = unsigned(sg); m <= MMAX; m++) {
    const double kmax = (2 * PI * P.fmaxCav) / C_AIR;
    std::vector<double> ss;
    if (m == 0) ss.push_back(0);
    for (double s : jpZeros(m, kmax * a + 1)) ss.push_back(s);
    for (double s : ss)
      for (unsigned pp = 0;; pp++) {
        const double w = C_AIR * hyp(s / a, (pp * PI) / L);
        if (w > 2 * PI * P.fmaxCav) break;
        const double Js = besselJAll(s, m + 1)[m];
        const double radial = s == 0 ? (a * a) / 2 : ((a * a) / 2) * (1 - double(m * m) / (s * s)) * Js * Js;
        const double N = L * (pp == 0 ? 1 : 0.5) * (m == 0 ? 2 * PI : PI) * radial;
        sys.cav.push_back({m, s, pp, w, Js, (RHO * C_AIR * C_AIR) / N, sg});
      }
  }
  return sys;
}

/** The per-mode explicit scheme matched to the exact frequency and decay: (1 + s0) u' = (2 - Kt) u - (1 - s0) u_ + h^2 F. */
struct Coefs {
  double s0, Kt;
};
Coefs coefs(double w, double dec, double h) {
  const double R = pm::exp(-dec * h), wd = std::sqrt(std::max(w * w - dec * dec, 0.0));
  const double s0 = (1 - R * R) / (1 + R * R);
  return {s0, 2 - 2 * R * pm::cos(wd * h) * (1 + s0)};
}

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

/** Which class of shapes, by how they are even or odd about the wires' axes. */
unsigned wireClass(const HeadMode &md) { return 2 * unsigned(md.sg) + ((md.m + unsigned(md.sg)) & 1); }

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
WireModel wireModel(const KickParams &P, const std::vector<HeadMode> &kept, const std::vector<float> &UDH, double h) {
  constexpr double WIRE_GAP = 0.0022;   // m, from one wire to the next
  const auto [mass, hz, pull, touch, touchLoss, loss, bendLoss, uneven, len] = P.wires;
  const BesselTable &T = table();
  std::size_t first = 0;
  while (first < kept.size() && kept[first].head != 1) first++;
  constexpr unsigned HW = WIRES / 2, HP = POINTS / 2, QP = HW * HP;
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
  W.GG.assign(std::size_t(4) * RP * RP, 0);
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
  constexpr unsigned ROW = 4 * ((HP + 3) / 4);   // (rows ROW apart, as the solver has them: whole vectors)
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

}  // namespace

std::vector<double> besselJAll(double x, unsigned M) {
  std::vector<double> out(M + 1, 0);
  if (x == 0) {
    out[0] = 1;
    return out;
  }
  const double ax = std::fabs(x), big = std::max(double(M), ax);
  const long N = 2 * long(std::floor((big + 20 + std::sqrt(40 * big)) / 2));
  double jp1 = 0, j = 1e-300, norm = 0;
  for (long k = N; k > 0; k--) {
    const double jm1 = ((2.0 * double(k)) / ax) * j - jp1;
    jp1 = j;
    j = jm1;
    if (k - 1 <= long(M)) out[std::size_t(k - 1)] = j;
    if ((k - 1) % 2 == 0 && k - 1 > 0) norm += 2 * j;
    if (std::fabs(j) > 1e250) {   // rescale to avoid overflow
      j *= 1e-250;
      jp1 *= 1e-250;
      norm *= 1e-250;
      for (long i = k - 1; i <= long(M); i++) out[std::size_t(i)] *= 1e-250;
    }
  }
  norm += j;   // J_0
  for (unsigned i = 0; i <= M; i++) out[i] /= norm;
  if (x < 0)
    for (unsigned i = 1; i <= M; i += 2) out[i] = -out[i];
  return out;
}

std::shared_ptr<const KickModel> kickModel(const KickParams &P, double fs) {
  const System sys = kickSystem(P, fs);
  const double a = P.a, h = 1 / fs;
  auto out = std::make_shared<KickModel>();
  KickModel &K = *out;
  K.P = P;
  K.fs = fs;
  K.h = h;
  K.lugs = sys.lugs;
  const LugShapes *lugs = K.lugs.get();
  const std::size_t low = lugs ? lugs->shapes.size() : 0;
  // keep the head modes the air reaches, then batter modes by how strongly the beater drives them, up to maxModes;
  // those with few nodal diameters count eightfold: they push the most air at the mics
  auto rank = [](const HeadMode &md) { return md.reach * (md.m < 3 ? 8 : 1); };
  std::set<unsigned> airM;
  for (const AirMode &c : sys.cav) airM.insert(c.m);
  const bool wired = P.wires[0] > 0;   // (the wires rattle on the bottom head at every pitch: all of its shapes, class by class)
  auto reach = [&](const HeadMode &md) {
    if (wired && md.head == 1) return true;
    if (lugs && md.head == 0) return md.j <= LOW;   // (the air pushes the finer ones too little to hear)
    return airM.count(md.m) && md.w < 2 * PI * 2 * P.fmaxCav;
  };
  std::vector<HeadMode> byAir, rest;
  for (const HeadMode &md : sys.modes)
    if (reach(md)) byAir.push_back(md);
  for (const HeadMode &md : sys.modes)
    if (!reach(md) && md.head == 0 && rank(md) > P.keep * sys.kinMax) rest.push_back(md);
  std::stable_sort(rest.begin(), rest.end(), [&](const HeadMode &x, const HeadMode &y) { return rank(y) < rank(x); });
  std::vector<HeadMode> kept = byAir;
  const double room = std::max(0.0, P.maxModes - double(byAir.size()));
  for (std::size_t i = 0; i < rest.size() && double(i) < room; i++) kept.push_back(rest[i]);
  std::stable_sort(kept.begin(), kept.end(), [&](const HeadMode &x, const HeadMode &y) {
    return x.head != y.head ? x.head < y.head : wired && x.head && wireClass(x) < wireClass(y);
  });
  unsigned Mb = 0;
  for (const HeadMode &md : kept) Mb += md.head == 0;
  const bool port = P.portR > 0;
  const unsigned M = unsigned(kept.size()) + (port ? 1 : 0), NC = unsigned(sys.cav.size());
  std::vector<double> heavy(kept.size(), 1);   // each shape's mass with its air, over its own
  if (P.airMass != 0)
    for (std::size_t i = 0; i < kept.size(); i++) {
      heavy[i] = airMass(kept[i].m, kept[i].j, kept[i].head ? P.sigR : P.sigB, P);
      kept[i].w /= std::sqrt(heavy[i]);
    }
  K.M = M;
  K.Mb = Mb;
  K.Mr = unsigned(kept.size()) - Mb;
  if (wired && K.Mr > WIRED_MOST)
    throw std::invalid_argument("the bottom head is too slack: " + std::to_string(K.Mr) + " of its shapes sound below " + std::to_string(int(P.fmaxR)) +
                                " Hz, and there is room for " + std::to_string(WIRED_MOST) + " (tune it higher: physics fR)");
  K.port = port;
  K.NC = NC;

  // the air coupling c_k (sparse rows); the port column
  std::vector<std::vector<std::pair<std::int32_t, double>>> rows(NC);
  for (unsigned k = 0; k < NC; k++) {
    const AirMode &cm = sys.cav[k];
    const double sq = std::sqrt(cm.sk);
    if (lugs) {   // the low shapes through the lugs' mixing (what is under 1/300 of the row's largest, or 1/100 in the kick, is left out), then the bottom head
      std::vector<double> c(low, 0);
      for (std::size_t i = 0; i < low; i++)
        if (kept[i].m == cm.m && kept[i].sg == cm.sg) c[i] = sq * overlap(kept[i], cm, a);
      c = mixed(lugs, std::move(c));
      std::vector<std::pair<std::int32_t, double>> row;
      for (std::size_t i = 0; i < low; i++) row.emplace_back(std::int32_t(i), c[i]);
      for (std::size_t i = 0; i < kept.size(); i++)
        if (kept[i].head == 1 && kept[i].m == cm.m && kept[i].sg == cm.sg)
          row.emplace_back(std::int32_t(i), sq * (cm.p % 2 ? -1 : 1) * overlap(kept[i], cm, a));
      if (P.direct != 0)   // the mic inside hears the click through the air: the batter's finer shapes push it too
        for (std::size_t i = low; i < kept.size(); i++)
          if (kept[i].head == 0 && kept[i].m == cm.m && kept[i].w < 2 * PI * 2 * P.fmaxCav)
            row.emplace_back(std::int32_t(i), sq * turned(cm.sg, cm.m * P.lugTurn) * overlap(kept[i], cm, a));
      double big = 0;
      for (const auto &e : row) big = std::max(big, std::fabs(e.second));
      for (const auto &e : row)
        if (std::fabs(e.second) > big / (P.direct != 0 ? 100 : 300)) rows[k].push_back(e);
      continue;
    }
    for (std::size_t i = 0; i < kept.size(); i++) {
      const HeadMode &md = kept[i];
      if (md.m != cm.m) continue;
      const double face = md.head == 0 ? 1 : (cm.p % 2 ? -1 : 1);
      rows[k].emplace_back(std::int32_t(i), sq * face * overlap(md, cm, a));
    }
  }
  double portMass = 0, portA = 0;
  if (port) {
    portA = PI * (P.portR * P.portR);
    portMass = RHO * portA * 1.5 * P.portR;
    for (unsigned k = 0; k < NC; k++) {
      const AirMode &cm = sys.cav[k];
      const double Jx = cm.s == 0 ? 1 : besselJAll((cm.s * P.portX) / a, cm.m + 1)[cm.m];
      rows[k].emplace_back(std::int32_t(M - 1),
                           ((std::sqrt(cm.sk) * portA * (cm.p % 2 ? -1.0 : 1.0) * Jx) / std::sqrt(portMass)) * turned(cm.sg, cm.m * P.lugTurn));
    }
  }
  K.rowPtr.assign(NC + 1, 0);
  for (unsigned k = 0; k < NC; k++) {
    K.rowPtr[k] = std::int32_t(K.col.size());
    for (const auto &[i, v] : rows[k]) {
      K.col.push_back(i);
      K.val.push_back(float(v));
    }
  }
  K.rowPtr[NC] = std::int32_t(K.col.size());

  // a mode's own loss; those off the axis (m > 0: no net volume, so the room's networks miss them) radiate too, once the head
  // is no longer small beside the wavelength: ~(ka)^4, then level
  auto decay = [&](double w, unsigned m) {
    const double f = w / (2 * PI), x = f / 1000, ka = (w * a) / C_AIR, r = (ka * ka) * (ka * ka);
    return 6.9 / P.t60 + ((P.hfDb / 8.686) * (x * x)) / (1 + f / 500) + (m > 0 ? (P.radOff * r) / (1 + r) : 0);
  };
  // the whole of it, for mode i: the plastic's own loss, what it radiates, and what the shell takes on its mount
  std::vector<double> even;
  if (lugs)
    for (std::size_t i = 0; i < kept.size(); i++) {
      const HeadMode &md = kept[i];
      even.push_back(md.m > 0 ? radiates(md.m, md.j, md.w, md.norm, md.Jm1, a) / heavy[i] : 0);
    }
  auto decays = [&](double w, std::size_t i) {
    const double f = w / (2 * PI), f2 = f * f;
    const HeadMode &md = kept[i];
    const auto [R0, R1, R2] = P.mount;
    double rad = even[i], shell = md.m == 0 ? R0 : md.m == 1 ? (md.head == 0 ? 0.5 * (R1 + R2) : md.sg ? R2 : R1) : 0;
    if (i < low) {
      rad = 0;
      for (std::size_t k = 0; k < low; k++) {
        const double v = lugs->V[i * low + k];
        rad += v * v * even[k];
      }
      shell = R0 * lugs->axi[0][i] + R1 * lugs->axi[1][i] + R2 * lugs->axi[2][i];
    }
    return 6.9 / (md.head == 1 && P.t60R > 0 ? P.t60R : P.t60) + ((P.hfDb / 8.686) * f2) / (f2 + P.hfLevel * P.hfLevel) + P.pillow[std::size_t(md.head)] / (1 + f2 / (P.pillow[2] * P.pillow[2])) + rad + shell;
  };
  const double cBatter = (2 * PI * a * P.fB) / 2.404825557695773;
  for (auto *v : {&K.A1, &K.A2, &K.UD, &K.UDH, &K.K1, &K.K2, &K.LAM, &K.KIN, &K.VOL, &K.W, &K.TOP0, &K.TOS0}) v->assign(M, 0);
  for (std::size_t i = 0; i < kept.size(); i++) {
    const HeadMode &md = kept[i];
    double hv = heavy[i];
    if (i < low && P.airMass != 0) {
      hv = 0;
      for (std::size_t k = 0; k < low; k++) {
        const double v = lugs->V[i * low + k];
        hv += v * v * heavy[k];
      }
    }
    const double w = i < low ? (cBatter / a) * std::sqrt(lugs->lam[i] / hv) : md.w;
    const auto [s0, Kt] = coefs(w, lugs ? decays(w, i) : decay(w, md.m), h);
    K.A1[i] = float((2 - Kt) / (1 + s0));
    K.A2[i] = float((1 - s0) / (1 + s0));
    K.K1[i] = float((2 * s0 + Kt) / (1 + s0));
    K.K2[i] = float((2 * s0) / (1 + s0));
    K.UD[i] = float(1 / (1 + s0) / hv);
    K.UDH[i] = float((h * h) / (1 + s0) / hv);
    // the head's stretch raises the modes' pitch (LAM), but not those above fs/12 (4 kHz): nobody hears them glide, and a
    // hard stroke on a slack head would raise them past what the step can follow (they rang at half the rate)
    K.LAM[i] = w < (2 * PI * fs) / 12 ? float(i < low ? lugs->jj[i] / (a * a) / P.sigB : md.lam) : 0.0f;
    K.KIN[i] = float(md.head == 0 ? md.kin : 0);
    K.VOL[i] = float(md.vol);
    K.W[i] = float(w);
  }
  K.kept = kept;
  if (lugs) {
    K.KIN = landing(K, P.beatX, 0);
    K.VOL = mixed(lugs, std::move(K.VOL));
  }
  if (P.topMic) {
    if (lugs) travelMic(kept, a, (*P.topMic)[0], (*P.topMic)[1], K.TOP0, K.TOS0, P.direct != 0 ? P.fmaxCav : 0);
    else closeMic(kept, a, (*P.topMic)[0], (*P.topMic)[1], K.TOP0);
  }
  const double under = P.L + 2 * P.floor[0];   // m: how much further the bottom head's sound goes to the mic, by the floor
  if (P.floor[1] > 0) {
    travelMic(kept, a, (*P.topMic)[0], (*P.topMic)[1] + under, K.TOP0, K.TOS0, 0, 1, P.floor[1]);
    K.floorDelay = jsRound((under / C_AIR) * fs);
  }
  if (wired) K.wires = wireModel(P, kept, K.UDH, h);
  if (port) {
    const unsigned i = M - 1;
    const double wP = 2 * PI * 60, dec = P.portLoss > 0 ? P.portLoss : wP / (2 * P.portQ), s0 = coefs(0, dec, h).s0;
    K.A1[i] = float(2 / (1 + s0));
    K.A2[i] = float((1 - s0) / (1 + s0));
    K.K1[i] = float((2 * s0) / (1 + s0));
    K.K2[i] = float((2 * s0) / (1 + s0));
    K.UD[i] = float(1 / (1 + s0));
    K.UDH[i] = float((h * h) / (1 + s0));
    K.VOL[i] = float(portA / std::sqrt(portMass));
  }
  for (auto *v : {&K.CW, &K.B1, &K.B2, &K.CUDH, &K.OUT}) v->assign(NC, 0);
  const double mx = P.mic[0], my = P.mic[1], mz = P.mic[2], mr = hyp(mx, my), mth = std::atan2(my, mx);
  const double kHz = 2 * PI * 1000;
  for (unsigned k = 0; k < NC; k++) {
    const AirMode &cm = sys.cav[k];
    // the air modes take the plain central-difference stiffness h^2 w^2 (not the exact-frequency one): with it the coupled
    // quadratic form is h^2 |w q + C a|^2 + sum Kt a^2, never negative, so the explicit coupling is stable (exact-frequency
    // air modes made a zero-stiffness port or a slack head grow); the frequency error is < 0.2%
    const double s0 = coefs(cm.w, P.airLoss[0] > 0 ? P.airLoss[0] + P.airLoss[1] * ((cm.w / kHz) * (cm.w / kHz))
                                                 : cm.w / (2 * P.cavQ) + 0.3, h).s0,
                 Kt = h * h * cm.w * cm.w;
    K.CW[k] = float(cm.w);
    K.B1[k] = float((2 - Kt) / (1 + s0));
    K.B2[k] = float((1 - s0) / (1 + s0));
    K.CUDH[k] = float((h * h) / (1 + s0));
    const double psi = (cm.s == 0 ? 1 : besselJAll((cm.s * mr) / a, cm.m + 1)[cm.m]) * turned(cm.sg, cm.m * (mth + P.lugTurn)) *
                       pm::cos((cm.p * PI * mz) / P.L);
    K.OUT[k] = float(psi * std::sqrt(cm.sk));
  }
  // tension modulation: V = beta G^2 per head, G = sum lam u^2, beta = E H / (8 (1 - nu) area)
  const double area = PI * a * a;
  K.betaB = (P.E * P.HB) / (8 * (1 - P.nu) * area);
  K.betaR = (P.E * P.HR) / (8 * (1 - P.nu) * area);
  K.stretch = 1 + (2 * P.friction) / h;
  // room: a monopole network on the total outward volume velocity, and one per face (see the kernel)
  const double Mm = (RHO * 0.6133) / (PI * a), Rm = (4 * PI * C_AIR * Mm * Mm) / RHO;
  const double Rf = (RHO * C_AIR) / area, Cf = a / C_AIR / Rf;
  K.room = {Mm, Rm, Mm, Rf, Cf};
  K.beaterMass = P.beaterMass;
  K.front = {jsRound((P.L / C_AIR) * fs), RHO / (4 * PI * P.frontDist)};
  const std::vector<float> mic = micTurn(K, P.topMic ? (*P.topMic)[2] : 0);
  K.TOP.assign(mic.begin(), mic.begin() + M);
  K.TOS.assign(mic.begin() + M, mic.end());
  for (std::size_t i = 0; i < kept.size(); i++) {
    const HeadMode &md = kept[i];
    char b[64];
    if (i < low) std::snprintf(b, sizeof b, "lug:%u", unsigned(i));
    else std::snprintf(b, sizeof b, "%d:%u:%.6f%s", md.head, md.m, md.j, md.sg ? ":s" : "");
    K.ids.push_back(b);
  }
  if (port) K.ids.push_back("port");
  K.cav = sys.cav;
  return out;
}

std::shared_ptr<const std::vector<float>> strikeWeights(const KickModel &model, double f, double phi) {
  const KickParams &P = model.P;
  const double a = P.a, lim = std::max(0.0, 0.95 - P.beatRad / a);
  const double fr = jsRound(std::min(lim, std::max(0.0, f)) * 40) / 40;
  std::lock_guard<std::mutex> g(model.cacheLock);
  const int q = model.lugs ? turn64(phi) : 0;
  auto &w = model.strikeCache[fr * 1000 + q / 100.0];
  if (!w) w = std::make_shared<std::vector<float>>(landing(model, fr * a, (q / 64.0) * 2 * PI));
  return w;
}

std::shared_ptr<const std::vector<float>> micWeights(const KickModel &model, double phi) {
  if (!model.P.topMic) return nullptr;
  const double t = jsRound((((*model.P.topMic)[2] - phi) / (2 * PI)) * 64);
  const int q = int(std::fmod(std::fmod(t, 64) + 64, 64));
  std::lock_guard<std::mutex> g(model.cacheLock);
  auto &w = model.micCache[q];
  if (!w) w = std::make_shared<std::vector<float>>(micTurn(model, (q / 64.0) * 2 * PI));
  return w;
}

KickDisplay kickDisplay(const KickModel &model, const Grid &grid, double fmax) {
  KickDisplay D;
  const BesselTable &T = table();
  const double G = grid.G, R = grid.R;
  const LugShapes *lugs = model.lugs.get();
  const std::size_t low = lugs ? lugs->shapes.size() : 0;
  for (std::size_t i = 0; i < model.kept.size(); i++)
    if (model.kept[i].head == 0 && double(model.W[i]) < 2 * PI * fmax && (!lugs || i < low)) D.idx.push_back(std::int32_t(i));
  const std::size_t NI = grid.ix.size();
  D.basis.assign(D.idx.size() * NI, 0);
  for (std::size_t n = 0; n < NI; n++) {
    const unsigned k = grid.ix[n];
    const double x = double(k % grid.G) + 0.5 - G / 2, y = std::floor(k / G) + 0.5 - G / 2;
    const double r = std::min(1.0, hyp(x, y) / R), th = std::atan2(y, x);
    if (lugs) {   // where they lie on the drum
      std::vector<double> f(low);
      for (std::size_t i = 0; i < low; i++) {
        const HeadMode &md = model.kept[i];
        f[i] = md.norm * T.at(md.m, md.j * r) * turned(md.sg, md.m * (th + model.P.lugTurn));
      }
      for (std::size_t q = 0; q < D.idx.size(); q++) {
        double s = 0;
        for (std::size_t e = 0; e < low; e++) s += lugs->V[std::size_t(D.idx[q]) * low + e] * f[e];
        D.basis[q * NI + n] = float(s);
      }
      continue;
    }
    for (std::size_t q = 0; q < D.idx.size(); q++) {
      const HeadMode &md = model.kept[std::size_t(D.idx[q])];
      D.basis[q * NI + n] = float(md.norm * T.at(md.m, md.j * r) * pm::cos(md.m * th));
    }
  }
  return D;
}

DrumMade drumMade(const KickParams &P, double fs, const Grid &grid, double fmax) {
  const auto make = [&] {
    DrumMade d{kickModel(P, fs), nullptr};
    d.display = std::make_shared<const KickDisplay>(kickDisplay(*d.model, grid, fmax));
    return d;
  };
#ifdef __EMSCRIPTEN__
  return make();   // (the page builds a drum once, and has less memory)
#else
  struct Kept {
    KickParams P;
    double fs, fmax, R;
    unsigned G;
    DrumMade made;
  };
  constexpr std::size_t MOST = 6;
  static std::mutex lock;
  static std::vector<Kept> kept;   // the last used last
  {
    std::lock_guard<std::mutex> g(lock);
    for (auto it = kept.begin(); it != kept.end(); ++it)
      if (it->fs == fs && it->fmax == fmax && it->R == grid.R && it->G == grid.G && it->P == P) {
        std::rotate(it, it + 1, kept.end());
        return kept.back().made;
      }
  }
  const DrumMade d = make();   // (not under the lock: other drums are made meanwhile)
  std::lock_guard<std::mutex> g(lock);
  if (kept.size() == MOST) kept.erase(kept.begin());
  kept.push_back({P, fs, fmax, grid.R, grid.G, d});
  return d;
#endif
}

/* ------------------------------ engine ------------------------------ */

AsmModel drum2Model(const KickModel &m) {
  const unsigned M = m.M, NC = m.NC, nnz = unsigned(m.val.size());
  // the coupling by columns (mode i: which air modes push it, and how much)
  std::vector<std::uint32_t> colPtr(M + 1, 0), rowT(nnz);
  std::vector<float> valT(nnz);
  for (unsigned o = 0; o < nnz; o++) colPtr[std::size_t(m.col[o]) + 1]++;
  for (unsigned i = 0; i < M; i++) colPtr[i + 1] += colPtr[i];
  std::vector<std::uint32_t> fill(colPtr.begin(), colPtr.begin() + M);
  for (unsigned k = 0; k < NC; k++)
    for (std::int32_t o = m.rowPtr[k]; o < m.rowPtr[k + 1]; o++) {
      const std::uint32_t j = fill[std::size_t(m.col[std::size_t(o)])]++;
      rowT[j] = k;
      valT[j] = m.val[std::size_t(o)];
    }
  // each row in chunks of CHUNK entries (a GPU subgroup sums one)
  std::vector<std::uint32_t> chStart, chLen, rowCh(NC + 1);
  for (unsigned k = 0; k < NC; k++) {
    rowCh[k] = std::uint32_t(chStart.size());
    for (std::int32_t o = m.rowPtr[k]; o < m.rowPtr[k + 1]; o += CHUNK) {
      chStart.push_back(std::uint32_t(o));
      chLen.push_back(std::uint32_t(std::min<std::int32_t>(CHUNK, m.rowPtr[k + 1] - o)));
    }
  }
  rowCh[NC] = std::uint32_t(chStart.size());
  const unsigned DLEN = unsigned(std::max(1.0, m.front.delay));
  const double h = m.h;
  AsmModel A;
  A.counts = {{"M", M}, {"e0", m.Mb}, {"e1", M}, {"NC", NC}, {"NCH", unsigned(chStart.size())}, {"nnz", nnz}, {"DLEN", DLEN}};
  A.arrays = {{"K1", m.K1}, {"K2", m.K2}, {"UD", m.UD}, {"UDH", m.UDH}, {"LAM", m.LAM}, {"VOL", m.VOL}, {"KIN", m.KIN},
              {"TOP", m.TOP}, {"TOS", m.TOS}, {"KINn", m.KIN}, {"TOPn", m.TOP}, {"TOSn", m.TOS}, {"CW", m.CW}, {"B1", m.B1}, {"B2", m.B2},
              {"CUDH", m.CUDH}, {"OUT", m.OUT}, {"val", m.val}, {"valT", valT}};
  A.indices = {{"rowPtr", std::vector<std::uint32_t>(m.rowPtr.begin(), m.rowPtr.end())},
               {"col", std::vector<std::uint32_t>(m.col.begin(), m.col.end())},
               {"colPtr", colPtr}, {"rowT", rowT}, {"chStart", chStart}, {"chLen", chLen}, {"rowCh", rowCh}};
  A.params = {{"h", h}, {"betaB", m.betaB * h * h}, {"betaR", m.betaR * h * h}, {"eps", 1e-12}, {"stretch", m.stretch},
              {"Mm", m.room.Mm}, {"Rm", m.room.Rm}, {"Mf", m.room.Mf}, {"Rf", m.room.Rf}, {"Cf", m.room.Cf},
              {"mb", m.beaterMass}, {"foot", m.P.foot}, {"leg", m.P.leg}, {"back", m.P.back}, {"micKeep", 1 / (1 + 2 * PI * m.P.micCut * h)}, {"gFront", m.front.gain}, {"shade", 1 / (1 + m.P.a / C_AIR / h)}, {"gTop", 0}};
  A.init = {{"r_batter", std::sqrt(2e-12)}, {"r_reso", std::sqrt(2e-12)}, {"zb", -0.02}};
  if (m.floorDelay > 0) A.counts["FDL"] = unsigned(m.floorDelay);
  if (m.wires) {
    const WireModel &W = *m.wires;
    A.counts.insert({{"QP", W.QP}, {"NV", W.NV}, {"ce0", W.ends[0]}, {"ce1", W.ends[1]}, {"ce2", W.ends[2]}, {"nFQ", unsigned(W.FQ.size())}, {"nGG", unsigned(W.GG.size())},
                     {"nWR", WIRES}, {"nWV", unsigned(W.WV.size())}, {"nWS", WIRES * (POINTS + 2)}, {"nWP", WIRES * POINTS}});
    A.arrays.insert({{"WV", W.WV}, {"FQ", W.FQ}, {"GG", W.GG}, {"GS", W.GS}, {"WC", W.wc}, {"WP", W.wp}});
    std::vector<float> w(std::size_t(WIRES) * (POINTS + 2), 0);   // flat across the head, but for their ends
    for (unsigned l = 0; l < WIRES; l++) w[l * (POINTS + 2)] = w[l * (POINTS + 2) + POINTS + 1] = W.wp[l];
    A.arrays["w0"] = A.arrays["w1"] = w;
    for (const auto &p : {std::pair{"wim", W.im}, {"wkc", W.kc}, {"wdck", W.dck}, {"wloss", W.wloss}, {"wbend", W.wbend}, {"wset", 0.0}}) A.params.push_back(p);
  }
  return A;
}

KickEngine::KickEngine(const KickEngine &o)
    : model_(o.model_),
      c_(o.c_ ? std::make_unique<Assembly>(*o.c_) : nullptr),
      events_(o.events_),
      outside_(o.outside_),
      beater_(o.beater_),
      inside_(o.inside_),
      front_(o.front_) {}

void KickEngine::setModel(std::shared_ptr<const KickModel> m) {
  struct Old {
    std::vector<std::string> ids;
    unsigned NC;
    std::vector<float> u, up, q, qp;
    std::vector<std::pair<const char *, double>> s;
  };
  std::optional<Old> old;
  if (model_) {
    Old o{model_->ids, model_->NC, {}, {}, {}, {}, {}};
    for (auto [name, v] : {std::pair{"u", &o.u}, {"up", &o.up}, {"q", &o.q}, {"qp", &o.qp}}) {
      auto a = c_->array(name);
      v->assign(a.begin(), a.end());
    }
    for (const char *k : DRUM2_CARRY) o.s.emplace_back(k, c_->get(k));
    old = std::move(o);
  }
  static const AssemblyDef &DRUM2 = *resonant::assembly("drum2"), &SNARE2 = *resonant::assembly("snare2");
  const bool wired = old && model_->wires && m->wires;
  std::vector<float> w0, w1, wd, fbuf;   // the wires go on as they lie, and what is on its way off the floor
  const double fpos = old && snare() && model_->floorDelay == m->floorDelay ? c_->get("fpos") : -1;
  if (fpos >= 0) {
    const auto a = c_->array("fbuf");
    fbuf.assign(a.begin(), a.end());
  }
  if (wired)
    for (auto [name, v] : {std::pair{"w0", &w0}, {"w1", &w1}, {"wd", &wd}}) {
      const auto a = c_->array(name);
      v->assign(a.begin(), a.end());
    }
  c_ = std::make_unique<Assembly>(m->wires || m->floorDelay > 0 ? SNARE2 : DRUM2, drum2Model(*m));
  still_.clear();
  model_ = std::move(m);
  setBeater(beater_ ? *beater_ : Beater{3e8, 2.3, 0.3});
  if (old) {   // keep the motion: the same modes by identity, the air, the beater, the room and r
    std::map<std::string, std::size_t> at;
    for (std::size_t i = 0; i < old->ids.size(); i++) at[old->ids[i]] = i;
    auto u = c_->array("u"), up = c_->array("up");
    for (std::size_t i = 0; i < model_->ids.size(); i++) {
      auto it = at.find(model_->ids[i]);
      if (it == at.end()) continue;
      u[i] = old->u[it->second];
      up[i] = old->up[it->second];
    }
    if (old->NC == model_->NC) {
      std::copy(old->q.begin(), old->q.end(), c_->array("q").begin());
      std::copy(old->qp.begin(), old->qp.end(), c_->array("qp").begin());
    }
    for (const auto &[k, v] : old->s) c_->set(k, v);
    if (wired)
      for (auto [name, v] : {std::pair{"w0", &w0}, {"w1", &w1}, {"wd", &wd}}) std::copy(v->begin(), v->end(), c_->array(name).begin());
    if (fpos >= 0) {
      std::copy(fbuf.begin(), fbuf.end(), c_->array("fbuf").begin());
      c_->set("fpos", fpos);
    }
    setTop(mic());   // the close mic's history through the new weights
  } else if (model_->wires) {
    settle();
  }
}

void KickEngine::settle() {
  // laid flat across the head they pull it up and rattle on it for a moment: that moment, played ahead of time with a loss that stills them
  // (once for a model: the next engine to play it starts from there)
  const std::array<double, 5> with{beater_->K, beater_->p, beater_->lam, outside_.front, outside_.top};
  {
    std::lock_guard<std::mutex> g(model_->cacheLock);
    if (const auto &s = model_->settled; s && s->with == with) {
      still_ = s->block;
      c_->restore(still_);
      return;
    }
  }
  c_->set("wset", 300 * model_->h);
  for (unsigned left = unsigned(jsRound(0.075 * model_->fs)); left;) {
    const unsigned n = std::min(OUT_MAX, left);
    c_->run(n);
    left -= n;
  }
  c_->set("wset", 0);
  auto buf = c_->array("fbuf"), line = c_->array("dbuf");
  std::fill(buf.begin(), buf.end(), 0.0f);
  std::fill(line.begin(), line.end(), 0.0f);
  setTop(mic());
  still_.assign(c_->block().begin(), c_->block().end());
  std::lock_guard<std::mutex> g(model_->cacheLock);
  model_->settled = std::make_shared<const KickModel::Settled>(KickModel::Settled{with, still_});
}

void KickEngine::rebuild(std::shared_ptr<const KickModel> m) {
  if (!model_) return setModel(std::move(m));
  const std::shared_ptr<const KickModel> was = model_;
  const auto take = [&](const char *n) {
    const auto a = c_->array(n);
    return std::vector<float>(a.begin(), a.end());
  };
  const std::vector<float> kin = take("KIN"), top = mic(), line = take("dbuf"), under = snare() ? take("fbuf") : std::vector<float>{};
  const std::size_t pos = std::size_t(c_->get("dpos")), upos = snare() ? std::size_t(c_->get("fpos")) : 0;
  const bool wired = was->wires && m->wires;
  setModel(std::move(m));
  // one step back is as far back as the new step is long
  const double ratio = was->fs / model_->fs;   // the new step over the old
  const auto back = [&](const char *now, const char *prev) {
    const auto u = c_->array(now), up = c_->array(prev);
    retime(u.data(), up.data(), up.data(), u.size(), 1 / ratio);
  };
  if (ratio != 1) {
    back("u", "up");
    back("q", "qp");
    if (wired) back("w0", "w1");
    for (const char *r : {"r_batter", "r_reso"}) c_->set(r, c_->get(r) * ratio);   // ~ G sqrt(2 beta), beta scaled by h^2
  }
  // what is on its way to the front mic, and off the floor: at the new spacing (oldest first)
  const auto onWay = [&](const char *buf, const char *at, const std::vector<float> &line, std::size_t pos) {
    const auto to = c_->array(buf);
    const std::size_t D = line.size(), N = to.size();
    for (std::size_t j = 0; j < N; j++) {
      const double x = std::clamp((double(j) + 0.5) * double(D) / double(N) - 0.5, 0.0, double(D - 1)), f = x - std::floor(x);
      const std::size_t i = std::size_t(x);
      to[j] = float((1 - f) * line[(pos + i) % D] + f * line[(pos + std::min(i + 1, D - 1)) % D]);
    }
    c_->set(at, 0);
  };
  onWay("dbuf", "dpos", line, pos);
  if (!under.empty() && snare()) onWay("fbuf", "fpos", under, upos);
  // where the last stroke landed, and the close mic as it stands to it
  setKin(was->KIN == model_->KIN ? kin : model_->KIN);
  setTop(was->TOP0 == model_->TOP0 && was->TOS0 == model_->TOS0 ? top : mic());
}

std::vector<float> KickEngine::mic() const {
  std::vector<float> w;
  for (const char *n : {"TOP", "TOS"}) {
    const auto a = c_->array(n);
    w.insert(w.end(), a.begin(), a.end());
  }
  return w;
}

void KickEngine::setBeater(const Beater &b) {
  beater_ = b;
  if (!model_) return;
  c_->set("Kb", b.K);
  c_->set("pb", b.p);
  c_->set("lb", b.lam);
  c_->set("gFront", model_->front.gain * outside_.front);
  c_->set("gTop", outside_.top);
}

void KickEngine::setKin(std::span<const float> w) {
  if (model_ && w.size() == model_->M) std::copy(w.begin(), w.end(), c_->array("KIN").begin());
}

void KickEngine::setTop(std::span<const float> w) {
  if (!model_ || w.size() != 2 * std::size_t(model_->M)) return;
  const std::size_t M = model_->M;
  auto u = c_->array("u"), up = c_->array("up");
  std::copy(w.begin(), w.begin() + std::ptrdiff_t(M), c_->array("TOP").begin());
  std::copy(w.begin() + std::ptrdiff_t(M), w.end(), c_->array("TOS").begin());
  // the mic's last two readings, as the new weights read the head: else its acceleration jumps
  double a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
  const std::size_t top = snare() ? model_->Mb : M;
  for (std::size_t i = top; i < M; i++) {
    d += double(w[i]) * double(u[i]);
    e += double(w[i]) * double(up[i]);
    f += double(w[M + i]) * double(u[i]);
  }
  for (std::size_t i = 0; i < top; i++) {
    a += double(w[i]) * double(u[i]);
    b += double(w[i]) * double(up[i]);
    c += double(w[M + i]) * double(u[i]);
  }
  c_->set("wm1", a);
  c_->set("wm2", b);
  c_->set("xm1", c);
  if (snare()) {   // the bottom head's, off the floor
    c_->set("fm1", d);
    c_->set("fm2", e);
    c_->set("fx1", f);
  }
}

void KickEngine::setOutside(const Outside &o) {
  outside_ = o;
  if (model_) setBeater(*beater_);
}

void KickEngine::stroke(double v, double hold) {
  events_ = {AsmEventAt{"stroke", 0, {{"sV", v}, {"sHold", hold}, {"land", 0}}}};
}
void KickEngine::release() { events_.push_back(AsmEventAt{"release", 0, {}}); }
bool KickEngine::holding() const {
  if (!model_) return false;
  if (!events_.empty()) {
    const AsmEventAt &last = events_.back();
    auto it = last.args.find("sHold");
    return last.name == "stroke" && it != last.args.end() && it->second > 0;
  }
  return c_->get("hold") > 0;
}

void KickEngine::reset() {
  if (!model_) return;
  if (!still_.empty()) {   // the snare's wires as they first lay
    c_->restore(still_);
    setBeater(*beater_);
    events_.clear();
    return;
  }
  if (snare()) {   // retuned since: its wires laid on it afresh
    const auto m = std::move(model_);
    model_.reset();
    events_.clear();
    return setModel(m);
  }
  for (const char *k : {"u", "up", "F_", "q", "qp", "z", "dbuf"}) {
    auto a = c_->array(k);
    std::fill(a.begin(), a.end(), 0.0f);
  }
  for (const char *k : DRUM2_CARRY) c_->set(k, 0);
  c_->set("zb", -0.02);
  c_->set("r_batter", std::sqrt(2e-12));
  c_->set("r_reso", std::sqrt(2e-12));
  events_.clear();
}

std::pair<std::span<const float>, std::span<const float>> KickEngine::run(unsigned n) {
  inside_.resize(n);
  front_.resize(n);
  for (unsigned t0 = 0; t0 < n; t0 += OUT_MAX) {
    const unsigned m = std::min(OUT_MAX, n - t0);
    const auto o = c_->run(m, events_);
    events_.clear();
    std::copy(o[0].begin(), o[0].end(), inside_.begin() + t0);
    std::copy(o[1].begin(), o[1].end(), front_.begin() + t0);
  }
  return {inside_, front_};
}

void KickEngine::field(const KickDisplay &display, std::span<float> out) const {
  const auto u = c_->array("u");
  const std::size_t NI = out.size();
  std::fill(out.begin(), out.end(), 0.0f);
  for (std::size_t q = 0; q < display.idx.size(); q++) {
    const double a = u[std::size_t(display.idx[q])];
    if (a == 0) continue;
    for (std::size_t n = 0; n < NI; n++) out[n] = float(double(out[n]) + a * double(display.basis[q * NI + n]));
  }
}

std::pair<double, double> KickEngine::beaterState() const { return {c_->get("Fc"), c_->get("zb")}; }

}  // namespace resonant
