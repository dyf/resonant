// The grand piano: see resonant/piano.hpp. The steps themselves are in piano_step.cpp.
#include "resonant/piano.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numbers>
#include <utility>

#include "piano_step.hpp"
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
  PianoForm f;
  f.at = unsigned(s.tones.size());
  f.lines = unsigned(lines.size());
  f.n = unsigned(lines[0].w.size());
  f.act = f.blocks = (f.n + 7) / 8;
  f.slack = slack;
  for (const Line &l : lines)
    for (unsigned i = 0; i < f.n; i += 8) {
      Tone x{};
      Blow b{};
      for (unsigned j = 0; j < 8 && i + j < f.n; j++) {
        const unsigned m = i + j;
        x.c[j] = float(l.c[m]);
        b.hit[j] = float(l.hit[m]);
        b.sh[j] = float(s.h * s.h * pm::exp(-l.dec[m] * s.h) * l.hit[m]);
        b.kn[j] = float(l.k[m]);
        b.w[j] = float(l.w[m] * s.h);
        b.dec[j] = float(l.dec[m] * s.h);
        b.felt[j] = float(l.felt[m] * s.h);
        b.pull[j] = float(std::fabs(l.c[m]) * sq(l.w[m]));
      }
      s.tones.push_back(x);
      s.blows.push_back(b);
    }
  return f;
}
}  // namespace

double pianoPow(double x, double p) { return pm::pow(x, p); }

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
  const std::size_t M = b.w.size(), blocks = (M + 7) / 8;
  const auto [A, L] = P.board;
  const double nm = 1 / std::sqrt(P.rho * P.thick * A * L);
  s.plate.assign(blocks, Plate{});
  s.ph.assign(blocks * N, all(0));
  s.pg.assign(blocks * N, all(0));
  s.knockOn.assign(blocks, all(0));
  s.push.assign(blocks, all(0));
  std::array<std::array<double, 2>, N> at;
  for (unsigned a = 0; a < N; a++) at[a] = placeOf(P, NODES[a]);
  for (std::size_t i = 0; i < M; i++) {
    const std::size_t z = i / 8, j = i % 8;
    const double w = b.w[i], dec = w * (P.boardLoss + P.boardLossHz * w / 2 / PI / 1000) / 2, R = pm::exp(-dec * h), g = h * h * R;
    Plate &p = s.plate[z];
    p.k1[j] = float(1 + R * R - 2 * R * pm::cos(std::sqrt(std::max(0.0, w * w - dec * dec)) * h));
    p.k2[j] = float(1 - R * R);
    p.Ma[j] = 0.5f * (b.La[i] + b.Ra[i]);
    p.Sa[j] = 0.5f * (b.La[i] - b.Ra[i]);
    p.Mb[j] = float(0.5 * h * (b.Lb[i] + b.Rb[i]));
    p.Sb[j] = float(0.5 * h * (b.Lb[i] - b.Rb[i]));
    std::array<double, N> x;
    for (unsigned a = 0; a < N; a++) {
      x[a] = nm * bent(b.kx[i], A, at[a][0] * A) * bent(b.ky[i], L, at[a][1] * L);
      s.ph[z * N + a][j] = float(x[a]);
      s.pg[z * N + a][j] = float(g * x[a]);
    }
    s.knockOn[z][j] = float(g * nm * bent(b.kx[i], A, 0.15) * bent(b.ky[i], L, 0.12));
    for (unsigned a = 0; a < N; a++)
      for (unsigned c = 0; c < N; c++) s.Phi[a * N + c] += g * x[a] * x[c];
  }
  const unsigned wait = unsigned(P.knockAt * fs), beat = std::max(1u, unsigned(P.knockTime * fs));
  double all_ = 0;
  s.knock.assign(wait + beat, 0);
  for (unsigned i = 0; i < beat; i++) all_ += s.knock[wait + i] = sq(pm::sin(PI * (i + 0.5) / beat));
  for (double &x : s.knock) x *= P.knock / 5 / (all_ * h);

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
      f.act = std::min(f.blocks, g.act);
      for (unsigned l = 0; l < f.lines; l++)
        for (unsigned i = 0; i < f.act; i++) {
          s.tones[f.at + l * f.blocks + i].u = o.tones[g.at + l * g.blocks + i].u;
          s.tones[f.at + l * f.blocks + i].v = o.tones[g.at + l * g.blocks + i].v * rate;
        }
      if (f.act == f.blocks)   // the last block's empty places stay so
        for (unsigned l = 0; l < f.lines; l++)
          for (unsigned j = f.n % 8; j && j < 8; j++) s.tones[f.at + (l + 1) * f.blocks - 1].u[j] = s.tones[f.at + (l + 1) * f.blocks - 1].v[j] = 0;
    }
    if (o.plate.size() == s.plate.size())
      for (std::size_t i = 0; i < s.plate.size(); i++) {
        s.plate[i].q = o.plate[i].q;
        s.plate[i].r = o.plate[i].r * rate;
        for (unsigned j = 0; j < 8; j++) {   // where the mics' sums stand, so that the change makes no click
          s.wasM += double(s.plate[i].Ma[j]) * s.plate[i].r[j];
          s.wasS += double(s.plate[i].Sa[j]) * s.plate[i].r[j];
        }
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
  if (apart && k.frame.empty()) {
    const PianoBoard &b = *board_;
    const auto [A, L] = P_.board;
    const double nm = 1 / std::sqrt(P_.rho * P_.thick * A * L), x = placeOf(P_, unsigned(key) + 1)[0] * A, far = 1 - alongKeys(P_.at, key + 1);
    k.frame.assign(s.plate.size(), all(0));
    for (std::size_t i = 0; i < b.w.size(); i++) {
      const double w = b.w[i], dec = w * (P_.boardLoss + P_.boardLossHz * w / 2 / PI / 1000) / 2;
      k.frame[i / 8][i % 8] = float(s.h * s.h * pm::exp(-dec * s.h) * P_.frame * far * nm * bent(b.kx[i], A, x) * bent(b.ky[i], L, 0.1));
    }
  }
  if (k.now == unsigned(apart)) return;
  const PianoForm &was = k.f();
  k.now = apart;
  PianoForm &f = k.f();
  f.act = f.blocks;
  for (unsigned i = f.at; i < f.at + f.lines * f.blocks; i++) s.tones[i].u = s.tones[i].v = all(0);
  const float each = float(1 / std::sqrt(double(k.strings)));
  for (unsigned c = 0; c < k.strings; c++)
    for (unsigned i = 0; i < std::min(f.blocks, was.act); i++) {
      s.tones[f.at + 2 * c * f.blocks + i].u = s.tones[was.at + i].u * each;
      s.tones[f.at + 2 * c * f.blocks + i].v = s.tones[was.at + i].v * each;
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
  for (PianoKey &o : s.keys) o.f().act = o.now ? std::max(o.f().act, std::min(o.f().blocks, o.form[0].blocks)) : o.f().blocks;   // they may all ring along
  k.f().act = k.f().blocks;
  PianoHammer m{key, true, s.t, 0, speed * s.h, speed, {}};
  const PianoForm &f = k.f();
  for (unsigned c = 0; c < k.struck; c++) {   // it comes from under the lowest of its strings
    double x = 0;
    for (unsigned i = f.at + 2 * c * f.blocks; i < f.at + (2 * c + 1) * f.blocks; i++)
      for (unsigned j = 0; j < 8; j++) x += double(s.blows[i].hit[j]) * s.tones[i].u[j];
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

std::pair<std::span<const float>, std::span<const float>> PianoEngine::run(unsigned n) {
  mid_.assign(n, 0);
  side_.assign(n, 0);
  if (s_)
    for (unsigned a = 0; a < n;) {
      PianoState &s = *s_;
      if (s.t % PIANO_EVERY == 0) {
        if (pianoLook(s)) join();
        std::erase_if(s.hammers, [&](const PianoHammer &m) { return !m.on && s.t - m.t0 >= std::int64_t(s.knock.size()); });
      }
      const unsigned m = std::min(n - a, unsigned(PIANO_EVERY - s.t % PIANO_EVERY));
      pianoSteps(s, m, &mid_[a], &side_[a]);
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
  for (const PianoKey &k : s_->keys) n += k.f().lines * std::min(k.f().n, 8 * k.f().act);
  return n;
}

void PianoEngine::keys(std::span<float> pull, std::span<float> down) const {
  for (std::size_t a = 0; a < PIANO_KEYS; a++) {
    const PianoKey &k = s_->keys[a];
    const PianoForm &f = k.f();
    double e = 0;
    for (unsigned l = 0; l < f.lines; l++)
      for (unsigned i = f.at + l * f.blocks; i < f.at + l * f.blocks + f.act; i++)
        for (unsigned j = 0; j < 8; j++) e += sq(double(s_->blows[i].pull[j]) * s_->tones[i].u[j]);
    if (a < pull.size()) pull[a] = float(std::sqrt(e));
    if (a < down.size()) down[a] = k.held ? 1 : 0;
  }
}

}  // namespace resonant
