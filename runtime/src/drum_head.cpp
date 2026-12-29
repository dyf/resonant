// A drum head's shapes: how a stroke pushes them, how the lugs and the air change them, and how a mic hears them
// (drum_parts.hpp).
#include "drum_parts.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <numeric>

#include "resonant/eigh.hpp"

namespace resonant {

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

namespace drumparts {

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

namespace {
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
}  // namespace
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
void travelMic(const std::vector<HeadMode> &kept, double a, double fm, double hm, std::vector<float> &TOP0, std::vector<float> &TOS0, double cut, int head,
               double share) {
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
namespace {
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
}  // namespace
/**
 * The close mic's weights when it sits at angle psi from the stroke's direction: the modes are cos(m theta), turning with
 * the stroke; those the lugs make stay where they are, and the mic at its own angle to them. TOP then TOS.
 */
std::vector<float> micTurn(const DrumModel &K, double psi) {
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
std::vector<float> landing(const DrumModel &K, double x0, double phi) {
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

namespace {
/** One drum's six lugs: how far each is from the mean tension, in standard deviations. */
constexpr double LUGS[6] = {-0.609318, -0.145514, 1.641788, 0.665156, -1.571396, 0.019285};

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
}  // namespace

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
double airMass(unsigned m, double j, double sig, const DrumParams &P) {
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

}  // namespace drumparts
}  // namespace resonant
