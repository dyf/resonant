#include "resonant/ears.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

#include "resonant/pmath.hpp"

namespace resonant {

/*
 * The exact sound of a bare disc. The air pushes on the disc's two faces by different amounts; that difference, a
 * function on the disc that falls to 0 at its rim as sqrt(1 - r^2), is what the microphone hears. Written as a sum of
 *   f_nm(r) cos n(angle),  f_nm = sqrt(1 - r^2) r^n P_m^(n, 1/2)(1 - 2 r^2),
 * whose plane-wave parts are spherical Bessel functions,
 *   integral of f_nm J_n(q r) r dr = D_nm j_(n+2m+1)(q) / q,
 * the wave equation outside the disc ("the air moves as the disc does") becomes one small matrix for each n:
 *   A_ab = pi/2 e_n D_a D_b integral of sqrt(q^2 - k^2) j_a j_b / q dq   (e_0 = 2, else 1).
 * With sqrt(q^2 - k^2) = q + the rest, the first part is known (pi / (2 (2 v + 1)) for a = b, else 0) and the rest dies
 * out fast. Checked against the closed form for slow motion (Sommerfeld): 97 dB below it.
 */
namespace {
using Cx = std::complex<double>;
constexpr double PI = 3.141592653589793;
struct Shape { int n, m; };
constexpr auto SHAPES = [] {
  std::array<Shape, EAR_SHAPES> s{};
  unsigned i = 0;
  for (int n = 0; n <= EAR_TOP; n++) for (int m = 0; m <= (EAR_TOP - n) / 2; m++) s[i++] = {n, m};
  return s;
}();
/** Jacobi's P_m^(n, 1/2). */
double jacobi(int m, double a, double x) {
  const double b = 0.5;
  double p0 = 1, p1 = (a + 1) + (a + b + 2) * (x - 1) / 2;
  if (m == 0) return p0;
  for (int i = 2; i <= m; i++) {
    const double c = 2 * i + a + b, p = ((c - 1) * (c * (c - 2) * x + a * a - b * b) * p1 - 2 * (i + a - 1) * (i + b - 1) * c * p0) / (2 * i * (i + a + b) * (c - 2));
    p0 = p1; p1 = p;
  }
  return p1;
}
/** Gauss-Legendre points and weights on [-1, 1]. */
template <int N>
std::array<std::array<double, N>, 2> gauss() {
  std::array<std::array<double, N>, 2> o{};
  for (int i = 0; i < N; i++) {
    double x = pm::cos(PI * (i + 0.75) / (N + 0.5)), d = 1;
    for (int it = 0; it < 100; it++) {
      double a = 1, b = x;
      for (int j = 2; j <= N; j++) { const double c = ((2 * j - 1) * x * b - (j - 1) * a) / j; a = b; b = c; }
      d = N * (x * b - a) / (x * x - 1);
      const double s = b / d;
      x -= s;
      if (std::fabs(s) < 1e-15) break;
    }
    o[0][i] = x; o[1][i] = 2 / ((1 - x * x) * d * d);
  }
  return o;
}
/** D_nm: sqrt(2) gamma(m + 3/2) / m! sqrt(2 / pi), which is a product of ratios. */
double sizeOf(int m) { double d = 1; for (int i = 1; i <= m; i++) d *= (i + 0.5) / i; return d; }
/** Spherical Bessel functions j_0 ... j_(EAR_TOP+1) at x > 0, by downward recurrence. */
std::array<double, EAR_TOP + 2> spherical(double x) {
  constexpr int TOP = EAR_TOP + 1;
  std::array<double, TOP + 1> o{};
  double a = 0, b = 1e-30;
  for (int v = int(std::max(double(TOP), x)) + 30; v > 0; v--) {
    const double c = (2 * v + 1) / x * b - a;
    a = b; b = c;
    if (v - 1 <= TOP) o[v - 1] = b;
    if (std::fabs(b) > 1e100) { a *= 1e-100; b *= 1e-100; for (double &q : o) q *= 1e-100; }
  }
  const double s = pm::sin(x) / x, c = s / x - pm::cos(x) / x, by = std::fabs(s) > std::fabs(c) ? s / o[0] : c / o[1];
  for (double &q : o) q *= by;
  return o;
}
}  // namespace

double discShape(unsigned i, double x, double y) {
  const double r2 = std::min(x * x + y * y, 1.0);
  double c = 1, s = 0;   // (x + i y)^n
  for (int j = 0; j < SHAPES[i].n; j++) { const double t = c * x - s * y; s = c * y + s * x; c = t; }
  return std::sqrt(1 - r2) * jacobi(SHAPES[i].m, SHAPES[i].n, 1 - 2 * r2) * c;
}

std::vector<double> discGains(double k, double out, double height) {
  static const auto G16 = gauss<16>();
  static const auto G40 = gauss<40>();
  constexpr int ROUND = 48, BANDS = 12;
  std::array<Cx, EAR_SHAPES> sound{};   // what each shape of the pressure difference sends to the microphone
  for (int i = 0; i < 16; i++) {
    const double a = (G16[0][i] + 1) * PI / 4, r = pm::sin(a), w = G16[1][i] * PI / 4 * pm::cos(a) * r * 2 * PI / ROUND;
    for (int j = 0; j < ROUND; j++) {
      const double t = (j + 0.5) * 2 * PI / ROUND, x = r * pm::cos(t), y = r * pm::sin(t);
      const double d = std::sqrt((x - out) * (x - out) + y * y + height * height);
      const Cx q = Cx(1, -k * d) * Cx(pm::cos(k * d), pm::sin(k * d)) * (w * height / (4 * PI * d * d * d));
      for (unsigned s = 0; s < EAR_SHAPES; s++) sound[s] += q * discShape(s, x, y);
    }
  }
  // the matrix's dying part: sqrt(q^2 - k^2) - q, below k and above it
  std::array<std::array<Cx, EAR_TOP + 2>, EAR_TOP + 2> rest{};
  const auto add = [&](double q, Cx f) {
    const auto j = spherical(q);
    for (int a = 1; a <= EAR_TOP + 1; a++) for (int b = a; b <= EAR_TOP + 1; b += 2) rest[a][b] += f * (j[a] * j[b] / q);
  };
  if (k > 0) {
    for (int i = 0; i < 40; i++) { const double a = (G40[0][i] + 1) * PI / 4, s = pm::sin(a), c = pm::cos(a); add(k * s, Cx(-k * s, -k * c) * (G40[1][i] * PI / 4 * k * c)); }
    const double z = std::max(60.0, 6 * k) / k, U = pm::log(z + std::sqrt(z * z - 1)), half = U / BANDS / 2;
    for (int b = 0; b < BANDS; b++) for (int i = 0; i < 40; i++) {
      const double e = pm::exp(half * (2 * b + 1 + G40[0][i])), ch = (e + 1 / e) / 2, sh = (e - 1 / e) / 2;
      add(k * ch, k * (sh - ch) * (G40[1][i] * half * k * sh));
    }
  }
  std::vector<double> gain(2 * EAR_SHAPES);
  for (unsigned s = 0; s < EAR_SHAPES;) {   // one n at a time: its shapes stand together
    const int n = SHAPES[s].n, M = (EAR_TOP - n) / 2 + 1;
    std::array<std::array<Cx, EAR_TOP / 2 + 2>, EAR_TOP / 2 + 1> A{};
    for (int a = 0; a < M; a++) {
      for (int b = 0; b < M; b++) {
        const int va = n + 2 * a + 1, vb = n + 2 * b + 1;
        A[a][b] = (rest[std::min(va, vb)][std::max(va, vb)] + (a == b ? PI / (2 * (2 * va + 1)) : 0)) * (sizeOf(a) * sizeOf(b) * PI / 2 * (n == 0 ? 2 : 1));
      }
      A[a][M] = sound[s + a];
    }
    for (int c = 0; c < M; c++) {   // (no pivoting: the diagonal leads)
      for (int a = c + 1; a < M; a++) { const Cx f = A[a][c] / A[c][c]; for (int b = c; b <= M; b++) A[a][b] -= f * A[c][b]; }
    }
    for (int c = M - 1; c >= 0; c--) {
      for (int b = c + 1; b < M; b++) A[c][M] -= A[c][b] * A[b][M];
      A[c][M] /= A[c][c];
      gain[2 * (s + c)] = 4 * PI * A[c][M].real(); gain[2 * (s + c) + 1] = 4 * PI * A[c][M].imag();
    }
    s += M;
  }
  return gain;
}

namespace {
/** The low half: each shape's share of the blocks' motion, and its sound over time, `first` radii after leaving. */
void lows(EarTable &t, const Grid &grid, double mx, double my, double height, double travel, double first) {
  const unsigned G = grid.G, half = G / EAR_BLOCK;
  const double n = double(grid.ix.size()), out = std::sqrt(mx * mx + my * my), c = out > 0 ? mx / out : 1, s = out > 0 ? my / out : 0;
  t.shape.assign(std::size_t(EAR_SHAPES) * half * half, 0);
  std::vector<double> sum(t.shape.size());
  std::vector<int> many(std::size_t(half) * half);
  for (std::uint32_t k : grid.ix) {
    const unsigned b = (k / G / EAR_BLOCK) * half + (k % G) / EAR_BLOCK;
    if (b >= many.size()) continue;
    const double x = (k % G + 0.5 - G / 2.0) / grid.R, y = (k / G + 0.5 - G / 2.0) / grid.R;
    many[b]++;
    for (unsigned i = 0; i < EAR_SHAPES; i++) sum[i * many.size() + b] += discShape(i, x * c + y * s, y * c - x * s);
  }
  for (unsigned i = 0; i < EAR_SHAPES; i++) for (std::size_t b = 0; b < many.size(); b++) if (many[b]) t.shape[i * many.size() + b] = float(sum[i * many.size() + b] / many[b] / n);
  // sampled in frequency (N bins round the circle), shared out by the kernels' own filter, and back to time
  constexpr unsigned N = 4 * EAR_LATE;
  t.taps = std::min(EAR_LATE, (unsigned(7 * travel) / 8 + 1) * 8);
  std::vector<double> h(std::size_t(t.taps) * EAR_SHAPES), h4(h.size());
  const double g = pm::sin(EAR_CROSS / travel / 2) / pm::cos(EAR_CROSS / travel / 2);
  for (unsigned j = 0; j < N / 2; j++) {
    const double w = 2 * PI * j / N, k = w * travel;
    if (k > 3 * EAR_CROSS) break;   // (16 shapes are too few there, and hardly any of it is theirs)
    const Cx z(0, pm::sin(w / 2) / pm::cos(w / 2) / g);   // the filter's s
    const Cx half = 1.0 / (z * z + EAR_Q * z + 1.0), low = half * half;
    const double fade = std::clamp((3 * EAR_CROSS - k) / EAR_CROSS, 0.0, 1.0);
    const std::vector<double> gain = discGains(k, out, height);
    for (unsigned i = 0; i < EAR_SHAPES; i++) {
      // conjugate: the gains count time as exp(-i w t)
      const Cx q = std::conj(Cx(gain[2 * i], gain[2 * i + 1])) * Cx(pm::cos(k * first), pm::sin(k * first)) * low * (fade * (j ? 2.0 : 1.0) / N);
      // four samples' sum: as if all came at their middle, 1.5 samples before the last, and a little less of the highs;
      // and twice more the same, made up here for the smoothing below
      const double less = j ? 4 * pm::sin(w / 2) / pm::sin(2 * w) : 1.0;
      const Cx q4 = q * Cx(pm::cos(4.5 * w), pm::sin(4.5 * w)) * (less * less * less);
      Cx turn(1, 0);
      const Cx step(pm::cos(w), pm::sin(w));
      for (unsigned a = 0; a < t.taps; a++) { h[a * EAR_SHAPES + i] += (q * turn).real(); h4[a * EAR_SHAPES + i] += (q4 * turn).real(); turn *= step; }
    }
  }
  t.late.resize(h.size());
  t.late4.resize(h.size());
  for (std::size_t a = 0; a < h.size(); a++) {   // (the last eighth faded out: some 50 dB down by then)
    const double left = double(t.taps - a / EAR_SHAPES) / (t.taps / 8.0);
    t.late[a] = float(h[a] * std::min(1.0, left));
    h4[a] *= std::clamp(left - 6 / (t.taps / 8.0), 0.0, 1.0);
  }
  // Sums of four samples hold a low tone's mirror images round fs / 4 and fs / 2, and the step a shape's sound starts with
  // let them through: a steady 12 kHz whine from tones that hardly sound themselves. The mean of four taps is 0 there.
  for (int twice = 0; twice < 2; twice++)
    for (std::size_t a = h4.size(); a-- > 0;) {
      double sum = 0;
      for (std::size_t b = 0; b < 4 && b * EAR_SHAPES <= a; b++) sum += h4[a - b * EAR_SHAPES];
      h4[a] = sum / 4;
    }
  std::copy(h4.begin(), h4.end(), t.late4.begin());
}
}  // namespace

EarTable earTable(const Grid &grid, std::uint32_t mk, double height, double travel) {
  const unsigned G = grid.G, half = G / EAR_BLOCK;
  const double n = double(grid.ix.size()), h2 = height * height;
  const auto at = [&](double i) { return (i + 0.5 - G / 2.0) / grid.R; };
  const double mx = EAR_REACH * at(mk % G), my = EAR_REACH * at(mk / G);
  const auto dist = [&](double x, double y) { return std::sqrt((x - mx) * (x - mx) + (y - my) * (y - my) + h2); };
  struct Sound { std::uint32_t source; double t, w; bool between; };
  std::vector<Sound> all;
  all.reserve(grid.ix.size() * 5);
  // straight from each cell
  for (std::uint32_t k : grid.ix) { const double d = dist(at(k % G), at(k / G)); all.push_back({k, d, 2 / d / n, true}); }
  // from its other face, upside down, round the rim: every way out to it, then on to the microphone
  struct Block { double x = 0, y = 0; int n = 0; };
  std::vector<Block> blocks(std::size_t(half) * half);
  for (std::uint32_t k : grid.ix) {
    const unsigned b = (k / G / EAR_BLOCK) * half + (k % G) / EAR_BLOCK;
    if (b < blocks.size()) { blocks[b].x += at(k % G); blocks[b].y += at(k / G); blocks[b].n++; }
  }
  for (int a = 0; a < EAR_DIRECTIONS; a++) {
    const double ph = (a + 0.5) * 6.283185307179586 / EAR_DIRECTIONS, c = pm::cos(ph), s = pm::sin(ph);
    for (std::size_t b = 0; b < blocks.size(); b++) {
      if (!blocks[b].n) continue;
      const double x = blocks[b].x / blocks[b].n, y = blocks[b].y / blocks[b].n, p = x * c + y * s;
      const double l = -p + std::sqrt(std::max(p * p + std::max(1 - x * x - y * y, 0.0), 0.0)), e = l + dist(x + l * c, y + l * s);
      all.push_back({std::uint32_t(grid.NN + b), e, -2 / e / EAR_DIRECTIONS / n, false});
    }
  }
  double first = all.front().t;
  for (const Sound &q : all) first = std::min(first, q.t);
  first -= EAR_WAIT / travel;
  std::vector<std::vector<std::pair<std::uint32_t, float>>> taps(EAR_RING);
  for (const Sound &q : all) {
    const double t = (q.t - first) * travel;
    if (q.between) {   // a cell's own sound falls between two samples
      const unsigned g = std::min(unsigned(t), EAR_RING - 2);
      const double f = std::min(t - g, 1.0);
      taps[g].push_back({q.source, float(q.w * (1 - f))});
      taps[g + 1].push_back({q.source, float(q.w * f)});
    } else taps[std::min(unsigned(std::floor(t + 0.5)), EAR_RING - 1)].push_back({q.source, float(q.w)});
  }
  EarTable out;
  out.start.push_back(0);
  for (auto &tap : taps) {   // by source, and a block that arrives twice at once only counted once
    std::stable_sort(tap.begin(), tap.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    for (const auto &[k, w] : tap) {
      if (out.source.size() > out.start.back() && out.source.back() == k) out.weight.back() += w;
      else { out.source.push_back(k); out.weight.push_back(w); }
    }
    out.start.push_back(std::uint32_t(out.source.size()));
  }
  lows(out, grid, mx, my, height, travel, first);
  out.first = first;
  return out;
}

PairTable pairTable(const Grid &grid, std::uint32_t mk, double height, double travel, double first) {
  const unsigned G = grid.G;
  const auto at = [&](double i) { return (i + 0.5 - G / 2.0) / grid.R; };
  const double n = double(grid.ix.size()), mx = EAR_REACH * at(mk % G), my = EAR_REACH * at(mk / G);
  // (a small plate reaches its grid's edge: there is no cell beyond it)
  const auto cell = [&](unsigned i, unsigned j) { return i < G && j < G && grid.inside[std::size_t(j) * G + i]; };
  std::vector<std::vector<std::pair<std::uint32_t, float>>> taps(EAR_RING);
  for (std::uint32_t k : grid.ix) {
    const unsigned i = k % G, j = k / G;
    const double x = at(k % G) - mx, y = at(k / G) - my, d = std::sqrt(x * x + y * y + height * height), t = std::max(0.0, (d - first) * travel);
    const unsigned g = std::min(unsigned(t), EAR_RING - 2);
    const double f = std::min(t - g, 1.0);
    const auto put = [&](std::size_t source, double w) {
      taps[g].push_back({std::uint32_t(source), float(w * (1 - f))});
      taps[g + 1].push_back({std::uint32_t(source), float(w * f)});
    };
    put(grid.NN * 5 / 4 + k, 2 / d / n);
    if (!cell(i - 1, j) || !cell(i + 1, j) || !cell(i, j - 1) || !cell(i, j + 1)) put(grid.NN * 9 / 4 + k, 1 / d);
  }
  PairTable out;
  out.start.push_back(0);
  for (auto &tap : taps) {
    std::stable_sort(tap.begin(), tap.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    for (const auto &[k, w] : tap) { out.source.push_back(k); out.weight.push_back(w); }
    out.start.push_back(std::uint32_t(out.source.size()));
  }
  return out;
}

/*
 * The stick's own sound. Each length of it moves the air as a small dipole (a rod of radius a: 2 a^2 a unit of speed, weaker
 * where the waves are shorter than it is thick), heard after its own travel time: taken all at once, its highs were 7 to
 * 20 dB too loud above 11 kHz. As the change from one sample to the next, so a steady speed makes no sound.
 * test/reference/stick.py has the same, and works out the shapes.
 */
StickSound stickSound(const Grid &grid, std::uint32_t mk, double height, double travel, double strike, double fs, double first) {
  constexpr unsigned PLACES = 49, N = 1024;
  static constexpr double ALONG[PLACES][STICK_SHAPES] = {
#include "stick_shapes.inc"
  };
  constexpr double LENGTH = 0.406, SOUND = 343;
  const auto thick = [](double x) { return x < 0.01 ? 0.0095 : std::min(0.0144, 0.0065 + (0.0144 - 0.0065) * (x - 0.01) / 0.075); };
  const auto at = [&](double i) { return (i + 0.5 - grid.G / 2.0) / grid.R; };
  const double mx = EAR_REACH * at(mk % grid.G), my = EAR_REACH * at(mk / grid.G), piece = LENGTH / (PLACES - 1), radius = travel * SOUND / fs;
  std::array<double, PLACES> a{}, d{}, size{};
  double far = 0;
  for (unsigned i = 0; i < PLACES; i++) {
    const double before = thick((std::max(i, 1u) - 0.5) * piece), after = thick((std::min(i, PLACES - 2) + 0.5) * piece), x = -(strike + i * piece / radius) - mx;
    a[i] = (before + after) / 4;
    d[i] = std::sqrt(x * x + my * my + height * height);
    size[i] = 2 * a[i] * a[i] * (i == 0 || i == PLACES - 1 ? 0.5 : 1) * piece * height / (d[i] * d[i]) / (radius * radius * SOUND);
    far = std::max(far, d[i]);
  }
  StickSound out;
  out.taps = std::min(STICK_TAPS, unsigned(int((far - first) * travel) + 24 + 7) / 8 * 8);
  out.sound.assign(std::size_t(STICK_TAPS) * STICK_SHAPES, 0);
  std::vector<double> h(std::size_t(out.taps) * STICK_SHAPES);
  for (unsigned j = 0; j < N / 2; j++) {   // (nothing is left at N / 2: faded out)
    const double w = 2 * PI * j / N, fade = std::min((PI - w) / (PI / 6), 1.0) * (j ? 2.0 : 1.0) / N;
    std::array<Cx, STICK_SHAPES> q{};
    for (unsigned i = 0; i < PLACES; i++) {
      const double ka = w * fs * a[i] / SOUND / 0.86, late = w * (d[i] - first) * travel;
      const Cx s = Cx(pm::cos(late), -pm::sin(late)) * (size[i] / std::sqrt(1 + ka * ka * ka) * fade);
      for (unsigned m = 0; m < STICK_SHAPES; m++) q[m] += s * ALONG[i][m];
    }
    Cx turn(1, 0);
    const Cx step(pm::cos(w), pm::sin(w));
    for (unsigned t = 0; t < out.taps; t++, turn *= step) for (unsigned m = 0; m < STICK_SHAPES; m++) h[t * STICK_SHAPES + m] += (q[m] * turn).real();
  }
  for (unsigned m = 0; m < STICK_SHAPES; m++) {
    double was = 0;
    for (unsigned t = 0; t < out.taps; t++) {   // (the last eight faded out)
      const double now = h[t * STICK_SHAPES + m] * std::min(1.0, (out.taps - t) / 8.0);
      out.sound[m * STICK_TAPS + t] = float(-fs * (now - was));
      was = now;
    }
  }
  return out;
}

}  // namespace resonant
