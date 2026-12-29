// The strings: see resonant/strings.hpp. Arithmetic is in double and in this order, so a model comes out the same to the bit
// wherever the engine is built (test/runtime/strings.test.js).
#include "resonant/strings.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "resonant/params.hpp"
#include "resonant/pmath.hpp"
#include "string_state.hpp"

namespace resonant {

namespace {
constexpr double PI = std::numbers::pi;
constexpr double VIBRATO_HZ = 5.5, BEND_MS = 40, FRET_K = 3e6, BRIDGE_HZ = 1500;
constexpr double POLE_RADIUS = 3e-3;   // a pole piece's reach: how far off its field has spread (m)

double jsRound(double x) { return std::floor(x + 0.5); }
double sinc(double x) { return std::fabs(x) < 1e-8 ? 1 : pm::sin(x) / x; }

/** The string's constants from its open tuning. */
struct Consts {
  double mu, EI, EA, c;
};
Consts stringConsts(const StringSpec &s, double scale, double E = 2e11) {
  const double d = 2 * scale * s.f, r = s.core / 2;
  const double mu = s.T / (d * d);
  return {mu, (s.B * s.T * scale * scale) / (PI * PI), E * PI * (r * r), std::sqrt(s.T / mu)};
}

}  // namespace

StringParams bassDefaults() {
  StringParams P;
  P.name = "bass";
  P.scale = 0.864;   // 34"
  P.frets = 20;
  P.muRef = 0.02;
  P.strings = {{"E", 41.203, 111, 0.000122, 0.578e-3, 3.07e-3},
               {"A", 55.000, 209, 0.000213, 0.657e-3, 1.82e-3},
               {"D", 73.416, 260, 0.000189, 0.544e-3, 2.61e-3},
               {"G", 97.999, 180, 8.04e-05, 0.486e-3, 3.76e-3}};
  P.s0 = 0.248;
  P.s1 = 0.000106;
  P.sn = 0.096;
  P.s2 = 2.13e-06;
  P.vertical = 1.04;
  P.necks = {{148, 32.6, 23.1}, {71.8, 23.5, 17.6}};
  P.split = 0.00095;
  P.fmax = 9000;
  P.reach = 20;
  P.relief = 0.000363;
  P.touch = 43.2;
  P.pickups = {0.192, 0.036, 0.00683, 0.005};
  return P;
}

StringParams guitarDefaults() {
  StringParams P;
  P.name = "guitar";
  P.scale = 0.648;   // 25.5"
  P.frets = 22;
  P.muRef = 0.002;
  // E A D G B E: three wound strings, three plain
  P.strings = {{"E", 82.407, 110, 0.000138, 0.409e-3, 1.5e-3},   {"A", 110.00, 118, 7.95e-05, 0.406e-3, 1.97e-3},
               {"D", 146.83, 125, 7.25e-05, 0.612e-3, 1.72e-3},   {"G", 196.00, 49, 0.000122, 0.274e-3, 1.53e-3},
               {"B", 246.94, 78.1, 4.17e-05, 0.198e-3, 2.73e-3}, {"e", 329.63, 112, 2.18e-05, 0.432e-3, 1.56e-3}};
  // a note fades fast, then slowly: the up-and-down swing, which the pickups hear best, loses energy fastest, and the swing
  // along the body, which they hear a little, lingers
  P.s0 = 0.168;
  P.s1 = 9.64e-05;
  P.sn = 0.159;
  P.s2 = 2.34e-09;
  P.vertical = 2.75;
  P.necks = {{334, 16.5, 0.75}, {46.1, 36.7, 43.7}};
  P.give = 1e-6;   // the bridge moves 1 um a newton: the strings ring each other, 30 to 45 dB down (judged, not measured)
  P.split = 5e-05;
  P.fmax = 12000;
  P.reach = 6;
  P.relief = 0.000151;
  P.touch = 27.1;
  P.pickups = {0.165, 0.034, 0.013, 0.000183};
  return P;
}

double fretLength(double fret, double scale) { return scale * pm::pow2(-fret / 12); }

std::vector<unsigned> modeCounts(const StringParams &P) {
  std::vector<unsigned> out;
  for (const StringSpec &s : P.strings) {
    const Consts k = stringConsts(s, P.scale);
    unsigned n = 0;
    while (true) {
      const double kn = ((n + 1) * PI) / P.scale, w = k.c * kn * std::sqrt(1 + (k.EI / s.T) * kn * kn);
      if (w / (2 * PI) > P.fmax) break;
      n++;
    }
    out.push_back(n);
  }
  return out;
}

FretTables fretTables(const StringParams &P, unsigned row) {
  const unsigned F = unsigned(P.frets), J = unsigned(P.reach);
  FretTables t;
  t.SZ.assign(std::size_t(J) * row, 0.0f);
  t.FH.assign(F, 0.0f);
  t.QF.assign(F, 0.0f);
  t.FR.assign(F + 1, 0.0f);
  t.BF.assign(F + 1, 0.0f);
  t.NW.assign(F + 1, 0.0f);
  for (unsigned j = 0; j < F; j++) {
    const double at = pm::pow2(-(double(j) + 1) / 12);
    t.FH[j] = float(2 * (1 - at));
    if (j >= J) continue;
    double q = 0;
    for (unsigned n = 1; n <= row; n++) {
      const double s = pm::sin(n * PI * at);
      t.SZ[std::size_t(j) * row + n - 1] = float(s);
      q += (s * s) / (double(n) * n);
    }
    t.QF[j] = float(q);
  }
  for (unsigned f = 0; f <= F; f++) {
    const double at = pm::pow2(-double(f) / 12);
    t.FR[f] = float(pm::sin(PI * at));
    t.BF[f] = float((2 * P.scale * at) / (PI * PI));
    t.NW[f] = float(pm::pow2(double(f) / 24));
  }
  return t;
}

double neckMobility(const StringParams &P, double w) {
  double y = 0;
  for (const NeckMode &r : P.necks) {
    const double w0 = 2 * PI * r.f, a = w0 * w0 - w * w, b = (w * w0) / r.Q;
    y += (w * b) / (r.kg * (a * a + b * b));
  }
  return y;
}

double pickupGain(const StringParams &P, unsigned si) {
  const Consts s = stringConsts(P.strings[si], P.scale);
  const double d = 3e-3, r2 = d * d + POLE_RADIUS * POLE_RADIUS;
  return (std::sqrt(s.mu / P.muRef) * r2 * r2 * std::sqrt(r2)) / d;
}

double stringTables(const StringParams &P, unsigned si, unsigned N, int fret, double fs, StringTables &out, std::size_t o,
                    const TableOpts &opts) {
  const double L = fretLength(fret, P.scale), h = 1 / fs;
  const Consts s = stringConsts(P.strings[si], P.scale, P.E_steel);
  const double T = P.strings[si].T, norm = std::sqrt(2 / (s.mu * L));
  const double neck = P.pickups.neck, bridge = P.pickups.bridge, aperture = P.pickups.aperture;
  auto &[K1, K2, UD, UDH, LAM, PA, PB, BR] = out;
  for (int pol = 0; pol < 2; pol++) {
    for (unsigned n = 1; n <= N; n++) {
      const std::size_t i = o + std::size_t(pol) * N + n - 1;
      const double k = (n * PI) / L;
      double w = s.c * k * std::sqrt(1 + (s.EI / T) * k * k);
      if (pol == 1) w *= 1 + P.split;
      const double f = w / (2 * PI);
      // modes above a quarter of the rate are inert: there the explicit bend term (a rise in w^2) could tip the step past its
      // limit; below it, bends to 6 semitones stay stable
      if (f > 0.25 * fs || f > 2 * P.fmax) {
        K1[i] = 2;
        K2[i] = 1;
        UD[i] = 0;
        UDH[i] = 0;
        LAM[i] = 0;
        PA[i] = 0;
        PB[i] = 0;
        BR[i] = 0;
        continue;
      }
      // how hard the mode pulls on the bridge (N a unit), up to where the body no longer follows (~BRIDGE_HZ); up and down only
      const double q = f / BRIDGE_HZ;
      BR[i] = float(pol == 0 && P.give != 0 ? (norm * k * T) / (1 + q * q) : 0);
      const double dec = (P.s0 + opts.age * (P.s1 * f + P.sn * (f / P.strings[si].f) + P.s2 * f * f)) * (pol == 0 ? P.vertical : 1) +
                         (pol == 0 ? (T / L) * neckMobility(P, w) : 0);
      // the exact frequency and decay (as the drum's modes), K1 = 2 - A1 and K2 = 1 - A2 from the doubles
      const double R = pm::exp(-dec * h), wd = std::sqrt(std::max(w * w - dec * dec, 0.0));
      const double s0 = (1 - R * R) / (1 + R * R), Kt = 2 - 2 * R * pm::cos(wd * h) * (1 + s0);
      K1[i] = float((2 * s0 + Kt) / (1 + s0));
      K2[i] = float((2 * s0) / (1 + s0));
      UD[i] = float(1 / (1 + s0));
      UDH[i] = float((h * h) / (1 + s0));
      LAM[i] = float((k * k) / s.mu);
      const double win = sinc((k * aperture) / 2);
      auto at = [&](double x) { return x < L ? pm::sin(k * x) : 0.0; };
      PA[i] = float(norm * win * at(neck));
      PB[i] = float(norm * win * at(bridge));
    }
  }
  return (s.EA / (8 * L)) * h * h;
}

void pluckWeights(const StringParams &P, unsigned si, unsigned N, double L, double x, double width, double angle,
                  std::span<float> out) {
  const Consts s = stringConsts(P.strings[si], P.scale);
  const double norm = std::sqrt(2 / (s.mu * L)), xx = std::min(x, 0.9 * L);
  for (int pol = 0; pol < 2; pol++) {
    const double g = pol == 0 ? pm::cos(angle) : pm::sin(angle);
    for (unsigned n = 1; n <= N; n++) {
      const double k = (n * PI) / L;
      out[std::size_t(pol) * N + n - 1] = float(g * norm * pm::sin(k * xx) * sinc((k * width) / 2));
    }
  }
}

double pointStiffness(const StringParams &P, unsigned si, double L, double x) {
  const double xx = std::min(x, 0.9 * L);
  return (P.strings[si].T * L) / (xx * (L - xx));
}

StringModel stringModel(const StringParams &P, double fs, std::vector<int> frets, const TableOpts &opts) {
  StringModel m;
  m.P = P;
  m.fs = fs;
  m.h = 1 / fs;
  m.Ns = modeCounts(P);
  for (unsigned N : m.Ns) m.M += 2 * N;
  if (frets.empty()) frets.assign(P.strings.size(), 0);
  for (auto &t : m.t) t.assign(m.M, 0.0f);
  unsigned o = 0;
  for (unsigned si = 0; si < m.Ns.size(); si++) {
    m.starts.push_back(o);
    m.betas.push_back(stringTables(P, si, m.Ns[si], frets[si], fs, m.t, o, opts));
    o += 2 * m.Ns[si];
  }
  m.frets = std::move(frets);
  m.opts = opts;
  return m;
}

namespace {
/** String k stopped at a fret with its tables in: what it takes to know when it could meet the frets past it. */
void stopAt(StringState &S, const StringParams &P, unsigned k, int fret, double action, double blend, double beta) {
  OneString &s = S.strings[k];
  s.beta = float(beta);
  s.fret = unsigned(fret);
  s.action = float(action);
  s.blend = float(blend);
  s.norm = float(std::sqrt(2 / (stringConsts(P.strings[k], P.scale).mu * P.scale))) * S.fret.NW[s.fret];
  s.lim = 1e30f;
  for (unsigned a = 0; a < S.reach && s.fret + a < S.frets; a++) {
    const float gap = s.action * S.fret.FH[a] + S.relief * S.fret.FR[s.fret + a + 1];
    s.lim = std::min(s.lim, gap * gap / (S.fret.BF[s.fret] * S.fret.QF[a]));
  }
}

StringState stringState(const StringModel &m) {
  StringState S;
  const double bend = -1000 / (BEND_MS * m.fs), vib = (2 * PI * VIBRATO_HZ) / m.fs;
  S.h = float(m.h);
  S.touch = float(m.P.touch);
  S.bendA = float(1 - pm::exp(bend));
  S.vibC = float(pm::cos(vib));
  S.vibS = float(pm::sin(vib));
  S.give = float(m.P.give);
  S.Kf = float(FRET_K);
  S.relief = float(m.P.relief);
  S.off = float(m.P.pickups.offCentre);
  S.pole2 = float(POLE_RADIUS * POLE_RADIUS);
  S.row = *std::max_element(m.Ns.begin(), m.Ns.end());
  S.frets = unsigned(m.P.frets);
  S.reach = unsigned(m.P.reach);
  S.fret = fretTables(m.P, S.row);
  for (std::size_t k = 0; k < tableCount(m.P); k++) S.t[k] = m.t[k];
  for (auto *v : {&S.u, &S.up, &S.pluck, &S.next}) v->assign(m.M, 0.0f);
  for (unsigned k = 0; k < m.Ns.size(); k++) {
    OneString &s = S.strings.emplace_back();
    s.from = m.starts[k];
    s.along = s.from + m.Ns[k];   // its up-and-down modes come first
    s.to = s.along + m.Ns[k];
    s.dist = float(m.P.strings[k].pole);
    s.mg = float(pickupGain(m.P, k) * m.fs);
    s.now.r = float(std::sqrt(2e-12));
    stopAt(S, m.P, k, m.frets[k], m.opts.action, m.opts.pickup, m.betas[k]);
  }
  return S;
}
}  // namespace

double bendTension(const StringModel &m, unsigned s, double semis) {
  return m.P.strings[s].T * (pm::pow2(semis / 6) - 1);
}

std::vector<SlideStep> slideSteps(int from, int to, double dur) {
  const int n = std::abs(to - from), dir = (to > from) - (to < from);
  std::vector<SlideStep> out;
  for (int k = 0; k < n; k++) out.push_back({from + dir * (k + 1), (dur * (k + 1)) / (n + 1)});
  return out;
}

void stringShape(const StringModel &m, unsigned s, std::span<const float> a, unsigned N, double L, std::span<float> out) {
  const StringSpec &st = m.P.strings[s];
  const double d = 2 * m.P.scale * st.f, mu = st.T / (d * d), norm = std::sqrt(2 / (mu * L));
  const std::size_t points = out.size();
  for (std::size_t p = 0; p < points; p++) {
    const double x = (L * (double(p) + 0.5)) / double(points);
    double y = 0;
    for (unsigned n = 1; n <= N; n++) y += a[n - 1] * pm::sin((n * PI * x) / L);
    out[p] = float(norm * y);
  }
}

// --- the engine ---

StringEngine::StringEngine() = default;
StringEngine::~StringEngine() = default;
StringEngine::StringEngine(const StringEngine &o)
    : m_(o.m_), s_(o.s_ ? std::make_unique<StringState>(*o.s_) : nullptr), changes_(o.changes_), tape_(o.tape_) {}

void StringEngine::setModel(StringModel m) {
  if (m.P.strings.size() > 6) throw std::invalid_argument("a string instrument has at most six strings");
  m_ = std::move(m);
  s_ = std::make_unique<StringState>(stringState(m_));
  changes_.clear();
}

void StringEngine::rebuild(double fs, const TableOpts &opts, const StringParams &P) {
  const double ratio = m_.fs / fs;   // the new step over the old
  const std::unique_ptr<StringState> was = std::move(s_);
  const std::vector<unsigned> Ns = m_.Ns;
  setModel(stringModel(P, fs, m_.frets, opts));
  // mode by mode: a string of another make can have more or fewer of them
  const auto over = [&](const Floats &from, Floats &to) {
    for (std::size_t s = 0; s < Ns.size(); s++)
      for (unsigned pol = 0; pol < 2; pol++)
        std::copy_n(from.begin() + was->strings[s].from + pol * Ns[s], std::min(Ns[s], m_.Ns[s]), to.begin() + m_.starts[s] + pol * m_.Ns[s]);
  };
  Floats before(was->u.size());
  retime(was->u.data(), was->up.data(), before.data(), before.size(), 1 / ratio);
  over(was->u, s_->u);
  over(before, s_->up);
  over(was->pluck, s_->pluck);
  // the hands' and the bends' states are in seconds and newtons, where the strings were over the pickups in metres: as
  // they are. The stretch's r is ~ G sqrt(2 beta), and beta has the step squared in it
  for (std::size_t s = 0; s < Ns.size(); s++) {
    s_->strings[s].now = was->strings[s].now;
    s_->strings[s].now.r *= float(ratio);
  }
  s_->vc = was->vc;
  s_->vs = was->vs;
}

/** Its tables for the fret, worked out now; from sample `at` it goes on with them (a hammer-on, a slide's step, a new note on a
 *  ringing string). */
void StringEngine::fret(unsigned s, int fret, int at) {
  const unsigned N = m_.Ns[s];
  StringTables t;
  for (auto &x : t) x.assign(2 * N, 0.0f);
  const double beta = m_.betas[s] = stringTables(m_.P, s, N, fret, m_.fs, t, 0, m_.opts);
  m_.frets[s] = fret;
  changes_.push_back({at, [P = m_.P, s, fret, beta, t = std::move(t), opts = m_.opts](StringState &S) {
    OneString &o = S.strings[s];
    for (std::size_t k = 0; k < t.size(); k++)
      if (!S.t[k].empty()) std::copy(t[k].begin(), t[k].end(), S.t[k].begin() + o.from);
    stopAt(S, P, s, fret, opts.action, opts.pickup, beta);
    stringOver(S, o);
  }});
}

void StringEngine::pluck(unsigned s, const Pluck &how, int at) {
  std::vector<float> w(2 * m_.Ns[s]);
  pluckWeights(m_.P, s, m_.Ns[s], fretLength(m_.frets[s], m_.P.scale), how.x, how.width, how.angle, w);
  changes_.push_back({at, [s, how, w = std::move(w)](StringState &S) {
    OneString &o = S.strings[s];
    std::copy(w.begin(), w.end(), S.pluck.begin() + o.from);
    o.now.tp = 0;
    o.now.fp = float(how.force);
    o.now.tr = float(how.time);
    o.now.ts = float(how.slip);
  }});
}

void StringEngine::damp(unsigned s, double rate, int at) {
  changes_.push_back({at, [s, rate](StringState &S) { S.strings[s].now.dm = float(rate); }});
}

void StringEngine::bend(unsigned s, double semis, double vib, int at) {
  const double b = std::max(-MAX_BEND, std::min(MAX_BEND, semis)), v = std::min(1.0, std::max(0.0, vib));
  changes_.push_back({at, [s, to = float(bendTension(m_, s, b)), deep = float(bendTension(m_, s, v))](StringState &S) {
    S.strings[s].now.bT = to;
    S.strings[s].now.vdT = deep;
  }});
}

void StringEngine::slide(unsigned s, int to, double dur, int at) {
  for (const SlideStep &st : slideSteps(m_.frets[s], to, dur)) fret(s, st.fret, at + int(jsRound(st.t * m_.fs)));
}

std::span<const float> StringEngine::run(unsigned n) {
  if (tape_.size() < n) tape_.assign(std::max(n, 1024u), 0.0f);
  std::stable_sort(changes_.begin(), changes_.end(), [](const Change &x, const Change &y) { return x.at < y.at; });
  unsigned t = 0;
  const auto until = [&](unsigned to) {
    if (to > t) stringSteps(*s_, to - t, tape_.data() + t), t = to;
  };
  auto c = changes_.begin();
  for (; c != changes_.end() && c->at < int(n); ++c) {
    until(unsigned(std::max(c->at, 0)));
    c->make(*s_);
  }
  until(n);
  changes_.erase(changes_.begin(), c);
  for (Change &x : changes_) x.at -= int(n);   // a later run's
  return {tape_.data(), n};
}

void StringEngine::shape(unsigned s, std::span<float> out) {
  const unsigned N = m_.Ns[s];
  stringShape(m_, s, std::span<const float>(s_->u).subspan(m_.starts[s], 2 * N), N, fretLength(m_.frets[s], m_.P.scale), out);
}

void StringEngine::show(std::map<std::string, std::vector<float>> &arrays, std::map<std::string, double> &values) const {
  const StringState &S = *s_;
  for (const auto &[name, v] : {std::pair{"u", &S.u}, {"up", &S.up}, {"PLK", &S.pluck}}) arrays[name].assign(v->begin(), v->end());
  for (std::size_t k = 0; k < tableCount(m_.P); k++) arrays[STRING_TABLES[k]] = S.t[k];
  values["vc"] = S.vc;
  values["vs"] = S.vs;
  for (std::size_t k = 0; k < S.strings.size(); k++) {
    const OneString &s = S.strings[k];
    const OneString::Moving &o = s.now;
    for (const auto &[name, v] : std::initializer_list<std::pair<const char *, double>>{
             {"tp", o.tp}, {"fp", o.fp}, {"tr", o.tr}, {"ts", o.ts}, {"dm", o.dm}, {"bt", o.bt}, {"bT", o.bT}, {"vd", o.vd}, {"vdT", o.vdT},
             {"fr", s.fret}, {"act", s.action}, {"mx", s.blend}, {"lim", s.lim}, {"nz", s.norm}, {"r", o.r},
             {"yao", o.ya}, {"zao", o.za}, {"ybo", o.yb}, {"zbo", o.zb}})
      values[std::string(name) + "_" + m_.P.strings[k].name] = v;
  }
}

}  // namespace resonant
