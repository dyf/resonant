// The grand piano: see resonant/piano.hpp. Its step is written in the language: src/piano/step.js.
#include "resonant/piano.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numbers>
#include <utility>

#include "kit_programs.h"
#include "piano_state.hpp"
#include "resonant/pmath.hpp"

namespace resonant {

namespace {
constexpr double PI = std::numbers::pi, STEEL = 7850, E = 2.02e11, AIR = 1.2;   // piano wire: kg/m3, Pa
constexpr unsigned WOUND = 26, DAMPED = 68;   // the last key with wound strings; with a damper
constexpr double APART = 15000, LUMPED = 9000, BOARD = 9000;   // Hz: how high a struck key's strings go, the others', the board
constexpr unsigned N = PIANO_NODES;
constexpr std::array<unsigned, N> NODES = {1, 13, 26, 27, 37, 48, 60, 73, 88};   // the keys whose strings cross at a node: three on the bass bridge

double between(double x, std::initializer_list<std::pair<double, double>> at) {
  auto a = at.begin();
  if (x <= a->first) return a->second;
  for (auto b = a + 1; b != at.end(); a = b++)
    if (x <= b->first) return a->second + (b->second - a->second) * (x - a->first) / (b->first - a->first);
  return a->second;
}
double sinc(double x) { return std::fabs(x) < 1e-9 ? 1 : pm::sin(x) / x; }
double sq(double x) { return x * x; }

/** Where a key's strings cross the board, as shares of it. */
std::array<double, 2> placeOf(const PianoParams &P, unsigned key) {
  std::array<double, 2> at{};
  for (unsigned i = 0; i < 2; i++)
    at[i] = key <= WOUND ? between(key, {{1, P.bass[i]}, {WOUND, P.bass[2 + i]}})
                         : between(key, {{WOUND + 1, P.tenor[i]}, {40, P.tenor[2 + i]}, {88, P.tenor[4 + i]}});
  return at;
}
/** A clamped edge's bending shape (a beam held flat at both ends), mean square 1; k = (m + 1/2) pi / L. */
double bent(double k, double L, double x) {
  const bool even = int(std::floor(k * L / PI)) % 2 == 0;
  return std::numbers::sqrt2 * pm::sin(k * x - PI / 4) + pm::exp(-k * x) - (even ? 1 : -1) * pm::exp(-k * (L - x));
}
/** What the air takes from a wire, 1/s (Stokes; Valette and Cuesta). */
double airTakes(double hz, double d, double mu) {
  return (2 * PI * 1.8e-5 + 2 * PI * d * std::sqrt(PI * 1.8e-5 * AIR * hz)) / (2 * mu);
}

/** One line of a form: its modes as they are given. */
struct Line {
  std::vector<double> w, dec, felt, hit, c, k;
  void add(double w_, double dec_, double felt_, double hit_, double c_, double k_) {
    w.push_back(w_), dec.push_back(dec_), felt.push_back(felt_), hit.push_back(hit_), c.push_back(c_), k.push_back(k_);
  }
};
PianoForm put(PianoState &s, const std::vector<Line> &lines, double slack) {
  PianoTones &x = s.tones;
  PianoForm f;
  f.at = unsigned(x.u.size());
  f.lines = unsigned(lines.size());
  f.n = unsigned(lines[0].w.size());
  f.act = f.len = (f.n + 7) / 8 * 8;
  f.slack = slack;
  const std::size_t to = f.at + f.lines * f.len;
  for (auto *v : {&x.u, &x.v, &x.k1, &x.k2, &x.c, &x.hit, &x.sh, &x.kn, &x.w, &x.dec, &x.felt, &x.pull}) v->resize(to, 0);
  for (unsigned l = 0; l < f.lines; l++)
    for (unsigned m = 0; m < f.n; m++) {
      const Line &q = lines[l];
      const std::size_t i = f.at + l * f.len + m;
      x.c[i] = float(q.c[m]);
      x.hit[i] = float(q.hit[m]);
      x.sh[i] = float(s.h * s.h * pm::exp(-q.dec[m] * s.h) * q.hit[m]);
      x.kn[i] = float(q.k[m]);
      x.w[i] = float(q.w[m] * s.h);
      x.dec[i] = float(q.dec[m] * s.h);
      x.felt[i] = float(q.felt[m] * s.h);
      x.pull[i] = float(std::fabs(q.c[m]) * sq(q.w[m]));
    }
  return f;
}
}  // namespace

const std::array<PianoWire, PIANO_KEYS> &pianoWires() {
  static const std::array<PianoWire, PIANO_KEYS> W = {{
#include "piano_wires.inc"
  }};
  return W;
}

double alongKeys(const AlongKeys &v, double key) {
  const double a = pm::log(v[0]), b = pm::log(v[1]), c = pm::log(v[2]);
  return pm::exp(key > 40 ? b + (c - b) * (key - 40) / 48 : b + (b - a) * (key - 40) / 39);
}

/* ------------------------------ the board ------------------------------ */

namespace {
PianoBoard makeBoard(const PianoParams &P) {
  constexpr unsigned G = 40;   // points each way
  const auto [A, L] = P.board;
  const double t3 = P.thick * P.thick * P.thick / 12, Dx = P.stiff[0] * t3, Dy = P.stiff[1] * t3, sig = P.rho * P.thick;
  const double crown = std::sqrt(P.stiff[0] * P.stiff[1]) / P.rho / sq(P.crown);   // part of a sphere: its lowest modes must stretch it
  PianoBoard b;
  std::vector<float> sx, sy;
  for (unsigned m = 1; m < 90; m++)
    for (unsigned n = 1; n < 90; n++) {
      const double X = m + 0.5, Y = n + 0.5, kx = X * PI / A, ky = Y * PI / L;
      const double jx = kx * kx * (1 - 2 / (X * PI)), jy = ky * ky * (1 - 2 / (Y * PI));
      const double w = std::sqrt((Dx * sq(kx * kx) + std::sqrt(Dx * Dy) * jx * jy + Dy * sq(ky * ky)) / sig + crown);
      if (!(w < 2 * PI * BOARD)) continue;
      b.kx.push_back(float(kx));
      b.ky.push_back(float(ky));
      b.w.push_back(float(w));
      for (unsigned i = 0; i < G; i++) {
        sx.push_back(float(bent(kx, A, (i + 0.5) / G * A)));
        sy.push_back(float(bent(ky, L, (i + 0.5) / G * L)));
      }
    }
  const std::size_t M = b.w.size();
  const double scale = AIR / (2 * PI) / std::sqrt(sig * A * L) * A * L / (G * G);
  for (const bool right : {false, true}) {
    const double x0 = P.mic[0] + (right ? P.gap : 0), y0 = P.mic[1], z0 = P.mic[2];
    // from the underside the sound goes round the rim, the nearest way
    std::vector<std::array<double, 3>> edge;
    for (unsigned i = 0; i < 30; i++) {
      const double q = i / 29.0;
      for (const auto &[x, y] : {std::pair{q * A, 0.0}, {q * A, L}, {0.0, q * L}, {A, q * L}}) edge.push_back({x, y, std::sqrt(sq(x - x0) + sq(y - y0) + sq(z0))});
    }
    std::vector<float> dist(G * G), round(G * G), re(M), im(M);
    for (unsigned i = 0; i < G; i++)
      for (unsigned j = 0; j < G; j++) {
        const double x = (i + 0.5) / G * A, y = (j + 0.5) / G * L;
        double least = 1e9;
        for (const auto &e : edge) least = std::min(least, std::sqrt(sq(x - e[0]) + sq(y - e[1])) + e[2]);
        dist[i * G + j] = float(std::sqrt(sq(x - x0) + sq(y - y0) + sq(z0)));
        round[i * G + j] = float(least + P.rim);
      }
    pianoHeard(unsigned(M), b.w.data(), sx.data(), sy.data(), dist.data(), round.data(), re.data(), im.data());
    std::vector<float> &a = right ? b.Ra : b.La, &v = right ? b.Rb : b.Lb;
    for (std::size_t m = 0; m < M; m++) {
      a.push_back(float(scale * re[m]));
      v.push_back(float(-scale * im[m] * b.w[m]));
    }
  }
  return b;
}
}  // namespace

std::shared_ptr<const PianoBoard> pianoBoard(const PianoParams &P) {
  // what of the values the board is made of
  const std::array<double, 13> key = {P.board[0], P.board[1], P.thick, P.stiff[0], P.stiff[1], P.rho, P.crown, P.rim, P.mic[0], P.mic[1], P.mic[2], P.gap, 0};
  static std::mutex lock;
  static std::vector<std::pair<std::array<double, 13>, std::shared_ptr<const PianoBoard>>> made;
  {
    const std::lock_guard hold(lock);
    for (const auto &[k, b] : made)
      if (k == key) return b;
  }
  auto b = std::make_shared<const PianoBoard>(makeBoard(P));
  const std::lock_guard hold(lock);
  if (made.size() >= 4) made.erase(made.begin());
  made.emplace_back(key, b);
  return b;
}

/* ------------------------------ the engine ------------------------------ */

PianoEngine::PianoEngine() = default;
PianoEngine::~PianoEngine() = default;
PianoEngine::PianoEngine(PianoEngine &&) noexcept = default;
PianoEngine &PianoEngine::operator=(PianoEngine &&) noexcept = default;
PianoEngine::PianoEngine(const PianoEngine &o) : P_(o.P_), board_(o.board_), s_(o.s_ ? std::make_unique<PianoState>(*o.s_) : nullptr) {}

void PianoEngine::setModel(const PianoParams &P, std::shared_ptr<const PianoBoard> board, double fs) {
  auto made = std::make_unique<PianoState>();
  PianoState &s = *made;
  P_ = P;
  s.fs = fs;
  s.h = 1 / fs;
  s.feltLoss = P.feltLoss;
  s.lever = P.lever;
  s.land = std::max(P.land, 1e-3);
  const double h = s.h, top = 0.45 * fs;
  const auto joins = [](PianoKey &k, unsigned key) {
    const unsigned from = key <= WOUND ? 0 : 3, to = key <= WOUND ? 2 : N - 1;
    k.node = from;
    while (k.node + 1 < to && NODES[k.node + 1] <= key) k.node++;
    k.share = double(NODES[k.node + 1] - std::min(key, NODES[k.node + 1])) / (NODES[k.node + 1] - NODES[k.node]);
  };
  for (unsigned key = 1; key <= PIANO_KEYS; key++) {
    const PianoWire &W = pianoWires()[key - 1];
    const double L = W.L, mu = W.mu, EI = P.steel * E * PI / 64 * sq(W.core * W.core), norm = std::sqrt(2 / (mu * L)), T0 = mu * sq(2 * L * W.hz);
    const double at = alongKeys(P.at, key), width = P.width * between(key, {{1, 2.0}, {88, 0.7}});
    const double load = key <= DAMPED ? alongKeys(P.damper, key) / (mu * L) : 0, x = P.damperAt * L, half = std::min(P.damperLong, 0.5 * L) / 2;
    const auto count = [&](double most) {   // the modes under it (3 at least)
      unsigned n = 0;
      while (n < 399 && (n + 1) * W.hz * std::sqrt(1 + EI * sq(PI) / (T0 * L * L) * sq(n + 1)) < std::min(most, top)) n++;
      return n;
    };
    const std::array<double, 3> off = {0, W.off[0] * P.spread, W.off[1] * P.spread};
    // a line of n modes, off cents from the key's pitch, `wires` strings moving as one
    const auto line = [&](unsigned n, double cents, bool up, double wires, double &slack) {
      Line out;
      const double T = mu * sq(2 * L * W.hz * pm::pow(2, cents / 1200)), lean = (up ? 1 : P.lean) * std::sqrt(wires);
      slack += lean * lean * mu * L / 3;
      for (unsigned m = 1; m <= n; m++) {
        const double k = m * PI / L, w = k * std::sqrt((T + EI * k * k) / mu);
        const double dec = P.s0 + P.eta * w / 2 * EI * k * k / (T + EI * k * k) + w / (2 * P.Q) * (key <= WOUND ? P.copper : 1) + airTakes(w / 2 / PI, 2 * std::sqrt(mu / PI / STEEL), mu);
        const double share = mu * norm * L * (m % 2 ? 1 : -1) / (m * PI);
        slack -= sq(share * lean);
        out.add(up ? w : w * (1 + P.split), dec, load * (1 - pm::cos(2 * k * x) * sinc(2 * k * half)), norm * pm::sin(k * at * L) * sinc(k * width / 2) * (up ? 1 : P.tilt), share * lean, k);
      }
      return out;
    };
    PianoKey k;
    k.strings = k.struck = W.count;
    k.damped = key <= DAMPED;
    joins(k, key);
    double mean = 0, slack = 0;
    for (unsigned c = 0; c < W.count; c++) mean += off[c] / W.count;
    std::vector<Line> lines = {line(std::max(1u, count(LUMPED)), mean, true, W.count, slack)};
    k.form[0] = put(s, lines, slack);
    lines.clear();
    slack = 0;
    const unsigned n = std::max(3u, count(APART));
    for (unsigned c = 0; c < W.count; c++)
      for (const bool up : {true, false}) lines.push_back(line(n, off[c], up, 1, slack));
    k.form[1] = put(s, lines, slack);
    for (std::size_t l = 0; l < lines.size(); l++)
      for (unsigned m = 0; m < n; m++) {
        const double g = h * h * pm::exp(-lines[l].dec[m] * h) * lines[l].hit[m];
        k.cs[l] += lines[l].c[m] * g;
        if (l % 2 == 0) k.gs[l / 2] += lines[l].hit[m] * g;
      }
    k.kg = alongKeys(P.hammerKg, key);
    k.p = alongKeys(P.feltP, key);
    k.K = alongKeys(P.felt, key) / pm::pow(3e-4, k.p);
    k.EA = E * PI / 4 * sq(W.core);
    k.norm2 = 2 / (mu * L);
    k.k0 = PI / L;
    for (unsigned j = 0; j < PIANO_LONG; j++) {
      const double w1 = std::min(k.k0 * std::sqrt(k.EA / mu), 0.9 * PI * fs), w = std::min((j + 1) * k.k0 * std::sqrt(k.EA / mu), 0.9 * PI * fs);
      const double dec = 0.5 / P.longQ * w1 * (j + 1), R = pm::exp(-dec * h);
      k.along[j] = {1 + R * R - 2 * R * pm::cos(std::sqrt(std::max(0.0, w * w - dec * dec)) * h), 1 - R * R, h * h * R * k.EA / (2 * mu)};
    }
    s.keys.push_back(std::move(k));
  }
  for (unsigned key = 1; key <= PIANO_KEYS; key++) {   // behind the bridge: three lengths a key, tuned by nobody
    const PianoWire &W = pianoWires()[key - 1];
    if (W.back <= 0) continue;
    const double hz = 440 * pm::pow(2, (int(key) - 49) / 12.0), L = std::min(0.0515 * pm::pow(4186 / hz, 0.94), 1.6), b = W.back;
    const double d = (0.78 + 0.35 * (88 - int(key)) / 58) * 1e-3, mu = STEEL * PI / 4 * d * d, EI = E * PI / 64 * sq(d * d);
    PianoKey k;
    k.strings = 1;
    joins(k, key);
    Line out;
    double slack = 0;
    for (const double o : W.backOff) {
      const double f1 = L * hz / b * pm::pow(2, o / 1200), T = mu * sq(2 * b * f1);
      slack += sq(P.behind) * mu * b / 3;
      for (unsigned m = 1; m < 5; m++) {
        const double q = m * PI / b, f = m == 1 && f1 >= LUMPED ? f1 : q * std::sqrt((T + EI * q * q) / mu) / 2 / PI;
        if ((f >= LUMPED && m > 1) || f >= top) break;
        const double share = std::sqrt(2 * mu / b) * b * (m % 2 ? 1 : -1) / (m * PI) * P.behind;
        slack -= share * share;
        out.add(2 * PI * f, P.behindLoss * std::sqrt(f / 2000) + airTakes(f, d, mu), 0, 0, share, q);
        if (f >= LUMPED) break;
      }
    }
    if (out.w.empty()) continue;
    k.form[0] = put(s, {out}, slack);
    s.keys.push_back(std::move(k));
  }

  board_ = std::move(board);
  const PianoBoard &b = *board_;
  const std::size_t M = b.w.size(), Q = (M + 7) / 8 * 8;
  const auto [A, L] = P.board;
  const double nm = 1 / std::sqrt(P.rho * P.thick * A * L);
  PianoPlate &p = s.plate;
  for (auto *v : {&p.q, &p.r, &p.k1, &p.k2, &p.Ma, &p.Mb, &p.Sa, &p.Sb, &s.knockOn, &s.push}) v->assign(Q, 0);
  s.ph.assign(Q * N, 0);
  s.pg.assign(Q * N, 0);
  std::array<std::array<double, 2>, N> at;
  for (unsigned a = 0; a < N; a++) at[a] = placeOf(P, NODES[a]);
  for (std::size_t i = 0; i < M; i++) {
    const double w = b.w[i], dec = w * (P.boardLoss + P.boardLossHz * w / 2 / PI / 1000) / 2, R = pm::exp(-dec * h), g = h * h * R;
    p.k1[i] = float(1 + R * R - 2 * R * pm::cos(std::sqrt(std::max(0.0, w * w - dec * dec)) * h));
    p.k2[i] = float(1 - R * R);
    p.Ma[i] = 0.5f * (b.La[i] + b.Ra[i]);
    p.Sa[i] = 0.5f * (b.La[i] - b.Ra[i]);
    p.Mb[i] = float(0.5 * h * (b.Lb[i] + b.Rb[i]));
    p.Sb[i] = float(0.5 * h * (b.Lb[i] - b.Rb[i]));
    std::array<double, N> x;
    for (unsigned a = 0; a < N; a++) {
      x[a] = nm * bent(b.kx[i], A, at[a][0] * A) * bent(b.ky[i], L, at[a][1] * L);
      s.ph[a * Q + i] = float(x[a]);
      s.pg[a * Q + i] = float(g * x[a]);
    }
    s.knockOn[i] = float(g * nm * bent(b.kx[i], A, 0.15) * bent(b.ky[i], L, 0.12));
    for (unsigned a = 0; a < N; a++)
      for (unsigned c = 0; c < N; c++) s.Phi[a * N + c] += g * x[a] * x[c];
  }
  const unsigned wait = unsigned(P.knockAt * fs), beat = std::max(1u, unsigned(P.knockTime * fs));
  std::vector<double> knock(wait + beat, 0);
  double all = 0;
  for (unsigned i = 0; i < beat; i++) all += knock[wait + i] = sq(pm::sin(PI * (i + 0.5) / beat));
  for (const double x : knock) s.knock.push_back(float(x * P.knock / 5 / (all * h)));

  if (s_) {   // the same piano otherwise: what rings goes on
    const PianoState &o = *s_;
    const float rate = float(o.fs / fs);
    s.up = o.up;
    s.sostenuto = o.sostenuto;
    s.soft = o.soft;
    const auto when = [&](std::int64_t t) { return std::int64_t(std::floor(double(t - o.t) * fs / o.fs)); };
    s.last = when(o.last);
    for (std::size_t a = 0; a < std::min(s.keys.size(), o.keys.size()); a++) {
      PianoKey &k = s.keys[a];
      const PianoKey &was = o.keys[a];
      k.now = was.now;
      k.level = was.level;
      k.held = was.held;
      k.kept = was.kept;
      k.loud = was.loud;
      k.struck = was.struck;
      k.hit = when(was.hit);
      k.gl = was.gl;
      k.vl = was.vl;
      for (auto &v : k.vl) for (double &x : v) x *= rate;
      PianoForm &f = k.f();
      const PianoForm &g = was.f();
      f.act = std::min(f.len, g.act);
      for (unsigned l = 0; l < f.lines; l++)
        for (unsigned i = 0; i < std::min(f.act, f.n); i++) {   // (the places past its tones stay empty)
          s.tones.u[f.at + l * f.len + i] = o.tones.u[g.at + l * g.len + i];
          s.tones.v[f.at + l * f.len + i] = o.tones.v[g.at + l * g.len + i] * rate;
        }
    }
    if (o.plate.q.size() == Q)
      for (std::size_t i = 0; i < Q; i++) {
        p.q[i] = o.plate.q[i];
        p.r[i] = o.plate.r[i] * rate;
        s.wasM += double(p.Ma[i]) * p.r[i];   // where the mics' sums stand, so that the change makes no click
        s.wasS += double(p.Sa[i]) * p.r[i];
      }
    for (PianoHammer m : o.hammers) {
      m.t0 = when(m.t0);
      m.vh *= rate;
      s.hammers.push_back(m);
    }
  }
  s_ = std::move(made);
  for (PianoKey &k : s_->keys)
    for (const PianoForm &f : k.form)
      if (f.lines) pianoDamp(*s_, k, f);
  for (const PianoHammer &m : s_->hammers) take(int(m.key), true);
  join();
}

/** The bridges and all that hangs on them, solved at once: Y2 = Y - Phi (pull + S Y2) / h^2. */
void PianoEngine::join() {
  PianoState &s = *s_;
  const double h2 = s.h * s.h;
  s.S.fill(0);
  for (const PianoKey &k : s.keys) {
    const unsigned a = k.node, b = a + 1;
    const double x = k.share, z = 1 - x, m = k.f().slack;
    s.S[a * N + a] += m * x * x;
    s.S[a * N + b] += m * x * z;
    s.S[b * N + a] += m * x * z;
    s.S[b * N + b] += m * z * z;
  }
  for (unsigned a = 0; a < N; a++) s.S[a * N + a] += P_.bridgeKg;
  double A[N][2 * N];
  for (unsigned a = 0; a < N; a++)
    for (unsigned b = 0; b < N; b++) {
      A[a][b] = A[a][N + b] = a == b;
      for (unsigned j = 0; j < N; j++) A[a][b] += s.Phi[a * N + j] * s.S[j * N + b] / h2;
    }
  for (unsigned i = 0; i < N; i++) {
    unsigned o = i;
    for (unsigned j = i; j < N; j++)
      if (std::fabs(A[j][i]) > std::fabs(A[o][i])) o = j;
    if (o != i) std::swap(A[i], A[o]);
    const double d = 1 / A[i][i];
    for (double &x : A[i]) x *= d;
    for (unsigned j = 0; j < N; j++)
      if (j != i) {
        const double f = A[j][i];
        for (unsigned l = 0; l < 2 * N; l++) A[j][l] -= f * A[i][l];
      }
  }
  for (unsigned a = 0; a < N; a++)
    for (unsigned b = 0; b < N; b++) s.inv[a * N + b] = A[a][N + b];
}

/** A key's strings each by itself for a stroke, going on as the lump moved; its share of the frame. */
void PianoEngine::take(int key, bool apart) {
  PianoState &s = *s_;
  PianoKey &k = s.keys[std::size_t(key)];
  if (apart && !k.frame) {
    const PianoBoard &b = *board_;
    const auto [A, L] = P_.board;
    const double nm = 1 / std::sqrt(P_.rho * P_.thick * A * L), x = placeOf(P_, unsigned(key) + 1)[0] * A, far = 1 - alongKeys(P_.at, key + 1);
    k.frame = unsigned(s.frames.size()) + 1;
    s.frames.resize(s.frames.size() + s.plate.q.size(), 0);
    for (std::size_t i = 0; i < b.w.size(); i++) {
      const double w = b.w[i], dec = w * (P_.boardLoss + P_.boardLossHz * w / 2 / PI / 1000) / 2;
      s.frames[k.frame - 1 + i] = float(s.h * s.h * pm::exp(-dec * s.h) * P_.frame * far * nm * bent(b.kx[i], A, x) * bent(b.ky[i], L, 0.1));
    }
  }
  if (k.now == unsigned(apart)) return;
  const PianoForm &was = k.f();
  k.now = apart;
  PianoForm &f = k.f();
  f.act = f.len;
  PianoTones &x = s.tones;
  std::fill_n(x.u.begin() + f.at, f.lines * f.len, 0.f);
  std::fill_n(x.v.begin() + f.at, f.lines * f.len, 0.f);
  const float each = float(1 / std::sqrt(double(k.strings)));
  for (unsigned c = 0; c < k.strings; c++)
    for (unsigned i = 0; i < std::min(f.len, was.act); i++) {
      x.u[f.at + 2 * c * f.len + i] = x.u[was.at + i] * each;
      x.v[f.at + 2 * c * f.len + i] = x.v[was.at + i] * each;
    }
  k.gl = {};
  k.vl = {};
  pianoDamp(s, k, f);
}

void PianoEngine::strike(int pitch, double speed) {
  if (!s_ || pitch < int(PIANO_LOW) || pitch >= int(PIANO_LOW + PIANO_KEYS) || !(speed > 0)) return;
  PianoState &s = *s_;
  const unsigned key = unsigned(pitch) - PIANO_LOW;
  PianoKey &k = s.keys[key];
  take(int(key), true);
  k.struck = s.soft && k.strings == 3 ? 2 : k.strings;
  k.held = true;
  k.loud = true;
  k.hit = s.last = s.t;
  if (k.damped && k.level != 0) {   // the key lifts its damper before its hammer lands
    k.level = 0;
    pianoDamp(s, k, k.f());
  }
  for (PianoKey &o : s.keys) o.f().act = o.now ? std::max(o.f().act, std::min(o.f().len, o.form[0].len)) : o.f().len;   // they may all ring along
  k.f().act = k.f().len;
  PianoHammer m{key, true, s.t, 0, speed * s.h, speed, {}};
  const PianoForm &f = k.f();
  for (unsigned c = 0; c < k.struck; c++) {   // it comes from under the lowest of its strings
    double x = 0;
    for (unsigned i = f.at + 2 * c * f.len; i < f.at + (2 * c + 1) * f.len; i++) x += double(s.tones.hit[i]) * s.tones.u[i];
    m.head = std::min(m.head, x);
  }
  std::erase_if(s.hammers, [&](const PianoHammer &x) { return x.key == key; });   // the same key again: its hammer comes back
  s.hammers.push_back(m);
  join();
}

void PianoEngine::release(int pitch) {
  if (!s_ || pitch < int(PIANO_LOW) || pitch >= int(PIANO_LOW + PIANO_KEYS)) return;
  s_->keys[std::size_t(pitch) - PIANO_LOW].held = false;
}
void PianoEngine::sustain(double up) {
  if (s_) s_->up = std::clamp(up, 0.0, 1.0);
}
void PianoEngine::sostenuto(bool on) {
  if (!s_ || s_->sostenuto == on) return;
  s_->sostenuto = on;
  for (PianoKey &k : s_->keys) k.kept = on && k.damped && (k.held || k.level == 0);
}
void PianoEngine::soft(bool on) {
  if (s_) s_->soft = on;
}

void PianoEngine::Tables::clear() {
  for (auto *v : {&at, &len, &lines, &act, &node, &hAt, &hLen, &hStr, &hNode, &hAge, &hFrame, &lAt, &lM, &lNode}) v->clear();
  for (auto *v : {&share, &hShare, &hKg, &hK, &hP, &gs, &cs, &head, &hv, &force, &lShare, &lEA, &lNorm, &lK0, &along, &gl, &gv}) v->clear();
  for (auto *v : {&hSpeed, &on, &slope}) v->clear();
}

/** n samples, nothing played within them: what the step (src/piano/step.js) goes by, laid out for it, and what it changed taken back. */
void PianoEngine::steps(unsigned n, float *mid, float *side) {
  PianoState &s = *s_;
  static constexpr std::array<double, PIANO_LONG> SIGN = {-1, 1, -1, 1, -1, 1, -1, 1};
  Tables &T = tables_;
  T.clear();
  for (const PianoKey &k : s.keys) {
    const PianoForm &f = k.f();
    T.at.push_back(f.at), T.len.push_back(f.len), T.lines.push_back(f.act ? f.lines : 0), T.act.push_back(f.act), T.node.push_back(k.node), T.share.push_back(k.share);
  }
  for (const PianoHammer &m : s.hammers) {
    const PianoKey &k = s.keys[m.key];
    const PianoForm &f = k.form[1];
    T.hAt.push_back(f.at), T.hLen.push_back(f.len), T.hStr.push_back(k.struck), T.hNode.push_back(k.node), T.hShare.push_back(k.share);
    T.hAge.push_back(unsigned(s.t - m.t0)), T.hSpeed.push_back(float(m.speed)), T.hFrame.push_back(k.frame - 1);
    T.hKg.push_back(k.kg), T.hK.push_back(k.K), T.hP.push_back(k.p), T.on.push_back(m.on), T.head.push_back(m.head), T.hv.push_back(m.vh);
    T.gs.insert(T.gs.end(), k.gs.begin(), k.gs.end());
    T.cs.insert(T.cs.end(), k.cs.begin(), k.cs.end());
    T.force.insert(T.force.end(), m.f.begin(), m.f.end());
  }
  const auto stretched = [&](const auto &each) {
    if (s.lever != 0)
      for (PianoKey &k : s.keys)
        if (k.now && k.loud)
          for (unsigned c = 0; c < k.strings; c++) each(k, c);
  };
  stretched([&](const PianoKey &k, unsigned c) {
    const PianoForm &f = k.f();
    T.lAt.push_back(f.at + 2 * c * f.len), T.lM.push_back(std::min(f.act, PIANO_STRETCH)), T.lNode.push_back(k.node), T.lShare.push_back(k.share);
    T.lEA.push_back(k.EA), T.lNorm.push_back(k.norm2), T.lK0.push_back(k.k0);
    for (const auto &o : k.along) T.along.insert(T.along.end(), o.begin(), o.end());
    T.gl.insert(T.gl.end(), k.gl[c].begin(), k.gl[c].end());
    T.gv.insert(T.gv.end(), k.vl[c].begin(), k.vl[c].end());
  });
  T.slope.assign(T.lAt.size() * (PIANO_STRETCH + PIANO_LONG), 0);
  PianoTones &x = s.tones;
  PianoPlate &p = s.plate;
  piano_block D{
      .K = unsigned(s.keys.size()), .Q = unsigned(p.q.size()), .H = unsigned(s.hammers.size()), .KN = unsigned(s.knock.size()), .S = unsigned(T.lAt.size()),
      .h = s.h, .h2 = s.h * s.h, .loss = s.feltLoss, .lever = s.lever, .wasM = s.wasM, .wasS = s.wasS,
      .AT = T.at.data(), .LEN = T.len.data(), .LINES = T.lines.data(), .ACT = T.act.data(), .NODE = T.node.data(), .SHARE = T.share.data(),
      .U = x.u.data(), .V = x.v.data(), .K1 = x.k1.data(), .K2 = x.k2.data(), .C = x.c.data(), .HIT = x.hit.data(), .SH = x.sh.data(), .KN_ = x.kn.data(),
      .HAT = T.hAt.data(), .HLEN = T.hLen.data(), .HSTR = T.hStr.data(), .HNODE = T.hNode.data(), .HSHARE = T.hShare.data(), .HAGE = T.hAge.data(),
      .HSPEED = T.hSpeed.data(), .HFR = T.hFrame.data(), .HKG = T.hKg.data(), .HK = T.hK.data(), .HP = T.hP.data(), .HGS = T.gs.data(), .HCS = T.cs.data(),
      .HON = T.on.data(), .HEAD = T.head.data(), .HV = T.hv.data(), .HF = T.force.data(),
      .LAT = T.lAt.data(), .LM = T.lM.data(), .LNODE = T.lNode.data(), .LSHARE = T.lShare.data(), .LEA = T.lEA.data(), .LN2 = T.lNorm.data(), .LK0 = T.lK0.data(),
      .LMODE = T.along.data(), .LSIGN = SIGN.data(), .SLOPE = T.slope.data(), .GL = T.gl.data(), .GV = T.gv.data(),
      .BQ = p.q.data(), .BR = p.r.data(), .BK1 = p.k1.data(), .BK2 = p.k2.data(), .PH = s.ph.data(), .PG = s.pg.data(), .KON = s.knockOn.data(),
      .FRAME = s.frames.data(), .PUSH = s.push.data(), .KNOCK = s.knock.data(), .MA = p.Ma.data(), .MB = p.Mb.data(), .SA = p.Sa.data(), .SB = p.Sb.data(),
      .PHI = s.Phi.data(), .WEIGHT = s.S.data(), .INV = s.inv.data(), .out_mid = mid, .out_side = side};
  piano_run(&D, n);
  s.t += n;
  s.wasM = D.wasM;
  s.wasS = D.wasS;
  for (std::size_t m = 0; m < s.hammers.size(); m++) {
    PianoHammer &o = s.hammers[m];
    o.on = T.on[m] > 0.5f;
    o.head = T.head[m];
    o.vh = T.hv[m];
    std::copy_n(&T.force[3 * m], 3, o.f.begin());
  }
  std::size_t e = 0;
  stretched([&](PianoKey &k, unsigned c) {
    std::copy_n(&T.gl[e], PIANO_LONG, k.gl[c].begin());
    std::copy_n(&T.gv[e], PIANO_LONG, k.vl[c].begin());
    e += PIANO_LONG;
  });
}

std::pair<std::span<const float>, std::span<const float>> PianoEngine::run(unsigned n) {
  mid_.assign(n, 0);
  side_.assign(n, 0);
  if (s_)
    for (unsigned a = 0; a < n;) {
      PianoState &s = *s_;
      if (s.t % PIANO_EVERY == 0) {
        if (pianoLook(s)) join();
        if (std::erase_if(s.hammers, [&](const PianoHammer &m) { return !m.on && s.t - m.t0 >= std::int64_t(s.knock.size()); }) && s.hammers.empty())
          std::fill(s.push.begin(), s.push.end(), 0.f);
      }
      const unsigned m = std::min(n - a, unsigned(PIANO_EVERY - s.t % PIANO_EVERY));
      steps(m, &mid_[a], &side_[a]);
      a += m;
    }
  return {mid_, side_};
}

bool PianoEngine::pushing() const { return s_ && !s_->hammers.empty(); }

void PianoEngine::reset() {
  if (!s_) return;
  const double fs = s_->fs;
  s_.reset();
  setModel(P_, board_, fs);
}

unsigned PianoEngine::modes() const {
  if (!s_) return 0;
  unsigned n = unsigned(board_->w.size());
  for (const PianoKey &k : s_->keys) n += k.f().lines * std::min(k.f().n, k.f().act);
  return n;
}

void PianoEngine::keys(std::span<float> pull, std::span<float> down) const {
  for (std::size_t a = 0; a < PIANO_KEYS; a++) {
    const PianoKey &k = s_->keys[a];
    const PianoForm &f = k.f();
    double e = 0;
    for (unsigned l = 0; l < f.lines; l++)
      for (unsigned i = f.at + l * f.len; i < f.at + l * f.len + f.act; i++) e += sq(double(s_->tones.pull[i]) * s_->tones.u[i]);
    if (a < pull.size()) pull[a] = float(std::sqrt(e));
    if (a < down.size()) down[a] = k.held ? 1 : 0;
  }
}

}  // namespace resonant
