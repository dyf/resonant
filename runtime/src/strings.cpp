// The strings: see resonant/strings.hpp. Arithmetic is in double and in this order, so a model comes out the same to the bit
// wherever the engine is built (test/runtime/strings.test.js).
#include "resonant/strings.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "resonant/params.hpp"
#include "resonant/pmath.hpp"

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

const AssemblyDef &assemblyFor(const StringModel &m) {
  const AssemblyDef *a = assembly(m.P.name);
  if (!a) throw std::runtime_error("no assembly for " + m.P.name);
  return *a;
}

AsmModel stringAsm(const StringModel &m) {
  const AssemblyDef &a = assemblyFor(m);
  AsmModel x;
  for (const char *n : {"u", "up", "PLK", "PLKn"}) x.arrays[n].assign(m.M, 0.0f);
  for (std::size_t k = 0; k < tableCount(m.P); k++) {
    x.arrays[STRING_TABLES[k]] = m.t[k];
    x.arrays[std::string(STRING_TABLES[k]) + "n"] = m.t[k];
  }
  const unsigned row = *std::max_element(m.Ns.begin(), m.Ns.end());
  FretTables ft = fretTables(m.P, row);
  x.counts["M"] = m.M;
  x.counts["NZ"] = row;
  x.counts["ZS"] = unsigned(ft.SZ.size());
  x.counts["NF"] = unsigned(m.P.frets);
  for (std::size_t i = 0; i < m.Ns.size(); i++) {
    x.counts["v" + std::to_string(i)] = m.starts[i] + m.Ns[i];   // its up-and-down modes come first
    x.counts["e" + std::to_string(i)] = m.starts[i] + 2 * m.Ns[i];
  }
  const double bend = -1000 / (BEND_MS * m.fs), vib = (2 * PI * VIBRATO_HZ) / m.fs;
  x.params = {{"h", m.h},
              {"eps", 1e-12},
              {"touch", m.P.touch},
              {"relief", m.P.relief},
              {"off", m.P.pickups.offCentre},
              {"pole2", POLE_RADIUS * POLE_RADIUS},
              {"bendA", 1 - pm::exp(bend)},
              {"vibC", pm::cos(vib)},
              {"vibS", pm::sin(vib)},
              {"Kf", FRET_K}};
  if (m.P.give > 0) x.params.emplace_back("give", m.P.give);
  x.init = {{"vc", 1}};
  for (std::size_t i = 0; i < a.parts.size(); i++) {
    const std::string &p = a.parts[i];
    x.init.emplace_back("r_" + p, std::sqrt(2e-12));
    x.params.emplace_back("beta_" + p, m.betas[i]);
    const double nzo = std::sqrt(2 / (stringConsts(m.P.strings[i], m.P.scale).mu * m.P.scale));
    x.params.insert(x.params.end(), {{"nzo_" + p, nzo}, {"dist_" + p, m.P.strings[i].pole}, {"mg_" + p, pickupGain(m.P, unsigned(i)) * m.fs}});
    // as the tune event sets them (src/parts/strings.js frets)
    const std::size_t fr = std::size_t(m.frets[i]);
    double lim = 1e30;
    for (std::size_t a = 0; a < std::size_t(m.P.reach) && fr + a < std::size_t(m.P.frets); a++) {
      const double g = m.opts.action * ft.FH[a] + m.P.relief * ft.FR[fr + a + 1];
      lim = std::min(lim, (g * g) / (double(ft.BF[fr]) * ft.QF[a]));
    }
    x.init.insert(x.init.end(), {{"fr_" + p, double(fr)}, {"act_" + p, m.opts.action}, {"mx_" + p, m.opts.pickup}, {"lim_" + p, lim}, {"nz_" + p, nzo * ft.NW[fr]}});
  }
  x.arrays["SZ"] = std::move(ft.SZ);
  x.arrays["FH"] = std::move(ft.FH);
  x.arrays["QF"] = std::move(ft.QF);
  x.arrays["FR"] = std::move(ft.FR);
  x.arrays["BF"] = std::move(ft.BF);
  x.arrays["NW"] = std::move(ft.NW);
  return x;
}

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

void StringEngine::setModel(StringModel m) {
  m_ = std::move(m);
  a_ = &assemblyFor(m_);
  c_ = std::make_unique<Assembly>(*a_, stringAsm(m_));
  changes_.clear();
}

void StringEngine::rebuild(double fs, const TableOpts &opts, const StringParams &P) {
  const double ratio = m_.fs / fs;   // the new step over the old
  const std::unique_ptr<Assembly> was = std::move(c_);
  const std::vector<unsigned> Ns = m_.Ns, starts = m_.starts;
  setModel(stringModel(P, fs, m_.frets, opts));
  // mode by mode: a string of another make can have more or fewer of them
  const auto over = [&](std::span<const float> from, std::span<float> to) {
    for (std::size_t s = 0; s < Ns.size(); s++)
      for (unsigned pol = 0; pol < 2; pol++)
        std::copy_n(from.begin() + starts[s] + pol * Ns[s], std::min(Ns[s], m_.Ns[s]), to.begin() + m_.starts[s] + pol * m_.Ns[s]);
  };
  const auto u = was->array("u"), up = was->array("up");
  std::vector<float> before(u.size());
  retime(u.data(), up.data(), before.data(), u.size(), 1 / ratio);
  over(u, c_->array("u"));
  over(before, c_->array("up"));
  for (const char *n : {"PLK", "PLKn"}) over(was->array(n), c_->array(n));
  // the hands' and the bends' states are in seconds and newtons, where the strings were over the pickups in metres: as
  // they are. The frets' (fr ... nz) come with the model; the tension's r is ~ G sqrt(2 beta), and beta has the step squared in it
  for (const std::string &n : a_->states) {
    const std::string kind = n.substr(0, n.find('_'));
    if (kind == "fr" || kind == "act" || kind == "mx" || kind == "lim" || kind == "nz") continue;
    c_->set(n, was->get(n) * (kind == "r" ? ratio : 1));
  }
}

StringChange stringFret(StringModel &m, unsigned s, int fret, int at) {
  const unsigned N = m.Ns[s], o = m.starts[s];
  StringTables t;
  for (auto &x : t) x.assign(2 * N, 0.0f);
  m.betas[s] = stringTables(m.P, s, N, fret, m.fs, t, 0, m.opts);
  m.frets[s] = fret;
  StringChange c{{}, AsmEventAt{"tune", double(at), {{"str", s}, {"fr", fret}, {"act", m.opts.action}, {"mx", m.opts.pickup}}}};
  for (std::size_t k = 0; k < tableCount(m.P); k++) c.writes.push_back({std::string(STRING_TABLES[k]) + "n", o, t[k]});
  return c;
}

StringChange stringPluck(const StringModel &m, unsigned s, const Pluck &how, int at) {
  const unsigned N = m.Ns[s];
  std::vector<float> w(2 * N);
  pluckWeights(m.P, s, N, fretLength(m.frets[s], m.P.scale), how.x, how.width, how.angle, w);
  return {{{"PLKn", m.starts[s], std::move(w)}}, AsmEventAt{"pluck", double(at), {{"str", s}, {"pF", how.force}, {"pT", how.time}, {"pS", how.slip}}}};
}

AsmEventAt stringDamp(unsigned s, double rate, int at) { return AsmEventAt{"damp", double(at), {{"str", s}, {"dv", rate}}}; }

AsmEventAt stringBend(const StringModel &m, unsigned s, double semis, double vib, int at) {
  const double b = std::max(-MAX_BEND, std::min(MAX_BEND, semis)), v = std::min(1.0, std::max(0.0, vib));
  return AsmEventAt{"bend", double(at), {{"str", s}, {"bT", bendTension(m, s, b)}, {"vT", bendTension(m, s, v)}}};
}

void StringEngine::fret(unsigned s, int fret, int at) {
  StringChange c = stringFret(m_, s, fret, at);
  changes_.push_back({std::move(c.writes), std::move(c.event), int(s), m_.betas[s]});
}

void StringEngine::pluck(unsigned s, const Pluck &how, int at) {
  StringChange c = stringPluck(m_, s, how, at);
  changes_.push_back({std::move(c.writes), std::move(c.event)});
}

void StringEngine::damp(unsigned s, double rate, int at) { changes_.push_back({{}, stringDamp(s, rate, at)}); }

void StringEngine::bend(unsigned s, double semis, double vib, int at) { changes_.push_back({{}, stringBend(m_, s, semis, vib, at)}); }

void StringEngine::slide(unsigned s, int to, double dur, int at) {
  for (const SlideStep &st : slideSteps(m_.frets[s], to, dur)) fret(s, st.fret, at + int(jsRound(st.t * m_.fs)));
}

void StringEngine::runRaw(unsigned n, const std::vector<AsmEventAt> &events, float *out) {
  for (unsigned t0 = 0; t0 < n; t0 += OUT_MAX) {
    const unsigned k = std::min(OUT_MAX, n - t0);
    std::vector<AsmEventAt> ev;
    for (const AsmEventAt &e : events)
      if (e.at >= t0 && e.at < t0 + k) {
        AsmEventAt x = e;
        x.at = e.at - t0;
        ev.push_back(std::move(x));
      }
    const auto o = c_->run(k, ev)[0];
    std::copy(o.begin(), o.end(), out + t0);
  }
}

std::span<const float> StringEngine::run(unsigned n) {
  if (tape_.size() < n) tape_.assign(std::max(n, 1024u), 0.0f);
  std::vector<Change> due, later;
  for (Change &c : changes_) {
    if (c.event.at < n) {
      due.push_back(std::move(c));
    } else {
      c.event.at -= n;
      later.push_back(std::move(c));
    }
  }
  changes_ = std::move(later);
  std::stable_sort(due.begin(), due.end(), [](const Change &x, const Change &y) { return x.event.at < y.event.at; });
  std::size_t i = 0;
  for (unsigned t = 0; t < n;) {
    std::vector<const Change *> batch;
    std::vector<std::pair<std::string, double>> keys;
    double end = n;
    for (; i < due.size(); i++) {
      const Change &c = due[i];
      const bool keyed = !c.writes.empty();
      const std::pair<std::string, double> key{c.event.name, keyed ? c.event.args.at("str") : 0};
      if (batch.size() == EV_MAX || (keyed && std::find(keys.begin(), keys.end(), key) != keys.end())) {
        end = std::max(c.event.at, double(t + 1));
        break;
      }
      if (keyed) keys.push_back(key);
      batch.push_back(&c);
    }
    while (!batch.empty() && batch.back()->event.at >= end) {   // they start the next
      batch.pop_back();
      i--;
    }
    std::vector<AsmEventAt> ev;
    for (const Change *c : batch) {
      for (const Write &w : c->writes) {
        auto dst = c_->array(w.name);
        std::copy(w.data.begin(), w.data.end(), dst.begin() + std::ptrdiff_t(w.at));
      }
      if (c->betaOf >= 0) c_->set("beta_" + a_->parts[std::size_t(c->betaOf)], c->beta);
      AsmEventAt e = c->event;
      e.at = std::max(0.0, e.at - t);
      ev.push_back(std::move(e));
    }
    const unsigned e = unsigned(end);
    runRaw(e - t, ev, tape_.data() + t);
    t = e;
  }
  return {tape_.data(), n};
}

void StringEngine::shape(unsigned s, std::span<float> out) {
  const unsigned N = m_.Ns[s], o = m_.starts[s];
  const auto u = c_->array("u");
  stringShape(m_, s, u.subspan(o, 2 * N), N, fretLength(m_.frets[s], m_.P.scale), out);
}

}  // namespace resonant
