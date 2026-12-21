// The strings (src/strings/model.js, engine.js), in the JavaScript's order of operations throughout.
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

double jsRound(double x) { return std::floor(x + 0.5); }
double sinc(double x) { return std::fabs(x) < 1e-8 ? 1 : pm::sin(x) / x; }

struct Consts {
  double mu, EI, EA, c;
};
Consts stringConsts(const StringSpec &s, double scale, double E = 2e11) {
  const double d = 2 * scale * s.f, r = s.core / 2;
  const double mu = s.T / (d * d);
  return {mu, (s.B * s.T * scale * scale) / (PI * PI), E * PI * (r * r), std::sqrt(s.T / mu)};
}

/** How string s gives at its two buzzing frets and between them (src/strings/engine.js fretCompliance). */
std::array<double, 5> fretCompliance(const StringModel &m, unsigned s) {
  const auto &BZ1 = m.t[6], &BZ2 = m.t[7], &UDH = m.t[3], &LAM = m.t[4];
  double a = 0, b = 0, c = 0, d = 0, e = 0;
  for (std::size_t i = m.starts[s]; i < m.starts[s] + 2 * m.Ns[s]; i++) {
    const double z1 = BZ1[i], z2 = BZ2[i], u = UDH[i], l = LAM[i];
    a += z1 * u * z1;
    b += z2 * u * z2;
    c += z1 * u * z2;
    if (l > 0) {
      d += (z1 * z1) / l;
      e += (z2 * z2) / l;
    }
  }
  return {a, b, c, d, e};
}
}  // namespace

StringParams bassDefaults() {
  StringParams P;
  P.name = "bass";
  P.scale = 0.864;
  P.frets = 20;
  P.muRef = 0.02;
  P.strings = {{"E", 41.203, 185, 6e-5, 0.56e-3},
               {"A", 55.000, 195, 9e-5, 0.50e-3},
               {"D", 73.416, 190, 1.4e-4, 0.43e-3},
               {"G", 97.999, 175, 2.2e-4, 0.36e-3}};
  P.s0 = 0.6;
  P.s1 = 2e-4;
  P.s2 = 1.7e-6;
  P.vertical = 1.3;
  P.split = 4e-4;
  P.fmax = 5000;
  P.pickups = {0.20, 0.09, 0.02, 0.15};
  return P;
}

StringParams guitarDefaults() {
  StringParams P;
  P.name = "guitar";
  P.scale = 0.648;
  P.frets = 22;
  P.muRef = 0.002;
  P.strings = {{"E", 82.407, 78, 1.0e-4, 0.43e-3},  {"A", 110.00, 87, 6.8e-5, 0.40e-3},
               {"D", 146.83, 82, 4.7e-5, 0.36e-3},  {"G", 196.00, 74, 1.1e-4, 0.43e-3},
               {"B", 246.94, 68, 3.9e-5, 0.33e-3},  {"e", 329.63, 72, 1.3e-5, 0.254e-3}};
  P.s0 = 0.2;
  P.s1 = 0;
  P.sn = 0.06;
  P.s2 = 0;
  P.vertical = 2.5;
  P.give = 1e-6;
  P.split = 1.5e-4;
  P.fmax = 7000;
  P.pickups = {0.165, 0.045, 0.014, 0.15};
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

std::array<FretGap, 2> fretGaps(const StringParams &P, int fret, double action, double relief) {
  const double L = fretLength(fret, P.scale), hs = 2 * action, far = 1;
  std::array<FretGap, 2> out{};
  for (int j = 1; j <= 2; j++) {
    if (fret + j > P.frets) {
      out[std::size_t(j - 1)] = {0, far};
      continue;
    }
    const double x = fretLength(fret + j, P.scale), bow = relief * pm::sin((PI * x) / P.scale);
    out[std::size_t(j - 1)] = {x, hs * (1 - x / L) + bow};
  }
  return out;
}

FretResult stringTables(const StringParams &P, unsigned si, unsigned N, int fret, double fs, StringTables &out,
                        std::size_t o, const TableOpts &opts) {
  const double L = fretLength(fret, P.scale), h = 1 / fs;
  const Consts s = stringConsts(P.strings[si], P.scale, P.E_steel);
  const double T = P.strings[si].T, norm = std::sqrt(2 / (s.mu * L));
  const auto frets = fretGaps(P, fret, opts.action, opts.relief);
  const auto [neck, bridge, aperture, horizontal] = P.pickups;
  const double mag = std::sqrt(s.mu / P.muRef);
  auto &[K1, K2, UD, UDH, LAM, PU, BZ1, BZ2, BR] = out;
  for (int pol = 0; pol < 2; pol++) {
    for (unsigned n = 1; n <= N; n++) {
      const std::size_t i = o + std::size_t(pol) * N + n - 1;
      const double k = (n * PI) / L;
      double w = s.c * k * std::sqrt(1 + (s.EI / T) * k * k);
      if (pol == 1) w *= 1 + P.split;
      const double f = w / (2 * PI);
      if (f > 0.25 * fs || f > 2 * P.fmax) {
        K1[i] = 2;
        K2[i] = 1;
        UD[i] = 0;
        UDH[i] = 0;
        LAM[i] = 0;
        PU[i] = 0;
        BZ1[i] = 0;
        BZ2[i] = 0;
        BR[i] = 0;
        continue;
      }
      BZ1[i] = float(pol == 0 && frets[0].x != 0 ? norm * pm::sin(k * frets[0].x) : 0);
      BZ2[i] = float(pol == 0 && frets[1].x != 0 ? norm * pm::sin(k * frets[1].x) : 0);
      const double q = f / BRIDGE_HZ;
      BR[i] = float(pol == 0 && P.give != 0 ? (norm * k * T) / (1 + q * q) : 0);
      const double dec = (P.s0 + opts.age * (P.s1 * f + P.sn * (f / P.strings[si].f) + P.s2 * f * f)) * (pol == 0 ? P.vertical : 1);
      const double R = pm::exp(-dec * h), wd = std::sqrt(std::max(w * w - dec * dec, 0.0));
      const double s0 = (1 - R * R) / (1 + R * R), Kt = 2 - 2 * R * pm::cos(wd * h) * (1 + s0);
      K1[i] = float((2 * s0 + Kt) / (1 + s0));
      K2[i] = float((2 * s0) / (1 + s0));
      UD[i] = float(1 / (1 + s0));
      UDH[i] = float((h * h) / (1 + s0));
      LAM[i] = float((k * k) / s.mu);
      const double win = sinc((k * aperture) / 2);
      auto at = [&](double x) { return x < L ? pm::sin(k * x) : 0.0; };
      PU[i] = float(norm * win * mag * ((1 - opts.pickup) * at(neck) + opts.pickup * at(bridge)) *
                    (pol == 0 ? 1 : horizontal));
    }
  }
  return {(s.EA / (8 * L)) * h * h, frets[0].gap, frets[1].gap};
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
    const FretResult g = stringTables(P, si, m.Ns[si], frets[si], fs, m.t, o, opts);
    m.betas.push_back(g.beta);
    m.gaps.push_back({g.g1, g.g2});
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

AsmModel stringAsm(const StringModel &m, double touch) {
  const AssemblyDef &a = assemblyFor(m);
  AsmModel x;
  for (const char *n : {"u", "up", "PLK", "PLKn"}) x.arrays[n].assign(m.M, 0.0f);
  for (std::size_t k = 0; k < tableCount(m.P); k++) {
    x.arrays[STRING_TABLES[k]] = m.t[k];
    x.arrays[std::string(STRING_TABLES[k]) + "n"] = m.t[k];
  }
  x.counts["M"] = m.M;
  for (std::size_t i = 0; i < m.Ns.size(); i++) x.counts["e" + std::to_string(i)] = m.starts[i] + 2 * m.Ns[i];
  const double bend = -1000 / (BEND_MS * m.fs), vib = (2 * PI * VIBRATO_HZ) / m.fs;
  x.params = {{"h", m.h},
              {"eps", 1e-12},
              {"touch", touch},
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
    const auto c = fretCompliance(m, unsigned(i));
    x.init.insert(x.init.end(), {{"g1_" + p, m.gaps[i][0]},
                                 {"g2_" + p, m.gaps[i][1]},
                                 {"c11_" + p, c[0]},
                                 {"c22_" + p, c[1]},
                                 {"c12_" + p, c[2]},
                                 {"b1_" + p, c[3]},
                                 {"b2_" + p, c[4]}});
  }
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

void StringEngine::rebuild(double fs, const TableOpts &opts) {
  const double ratio = m_.fs / fs;   // the new step over the old
  const std::unique_ptr<Assembly> was = std::move(c_);
  setModel(stringModel(m_.P, fs, m_.frets, opts));
  const auto u = was->array("u"), up = was->array("up");
  std::copy(u.begin(), u.end(), c_->array("u").begin());
  retime(u.data(), up.data(), c_->array("up").data(), u.size(), 1 / ratio);
  for (const char *n : {"PLK", "PLKn"}) {
    const auto x = was->array(n);
    std::copy(x.begin(), x.end(), c_->array(n).begin());
  }
  // the hands' and the bends' states are in seconds and newtons: as they are. The frets' (g1 ... b2) come with the
  // tables; the tension's r is ~ G sqrt(2 beta), and beta has the step squared in it
  for (const std::string &n : a_->states) {
    const std::string kind = n.substr(0, n.find('_'));
    if (kind == "g1" || kind == "g2" || kind == "c11" || kind == "c22" || kind == "c12" || kind == "b1" || kind == "b2") continue;
    c_->set(n, was->get(n) * (kind == "r" ? ratio : 1));
  }
}

StringChange stringFret(StringModel &m, unsigned s, int fret, int at) {
  const unsigned N = m.Ns[s], o = m.starts[s];
  StringTables t;
  for (auto &x : t) x.assign(2 * N, 0.0f);
  const FretResult g = stringTables(m.P, s, N, fret, m.fs, t, 0, m.opts);
  m.betas[s] = g.beta;
  m.gaps[s] = {g.g1, g.g2};
  m.frets[s] = fret;
  StringChange c{{}, AsmEventAt{"tune", double(at), {{"str", s}, {"g1", g.g1}, {"g2", g.g2}}}};
  for (std::size_t k = 0; k < tableCount(m.P); k++) c.writes.push_back({std::string(STRING_TABLES[k]) + "n", o, t[k]});
  return c;
}

StringChange stringPluck(const StringModel &m, unsigned s, const Pluck &how, int at) {
  const unsigned N = m.Ns[s];
  std::vector<float> w(2 * N);
  pluckWeights(m.P, s, N, fretLength(m.frets[s], m.P.scale), how.x, how.width, how.angle, w);
  return {{{"PLKn", m.starts[s], std::move(w)}}, AsmEventAt{"pluck", double(at), {{"str", s}, {"pF", how.force}, {"pT", how.time}}}};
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
