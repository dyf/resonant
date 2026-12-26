#include "resonant/params.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace resonant {

namespace {

const char *const ENGINE_U32[] = {"steps", "K", "mk", "seed"};
const char *const ENGINE_F32[] = {"fx", "fy", "fdamp", "frad", "pl0", "pl1", "rb0", "rb1", "edec", "az0", "av0", "aT", "aw", "ah"};

std::string rampName(const std::string &n) { return n + "_step"; }

double rampAt(const Ramp &r, double t) {
  return t >= r.t1 ? r.to : t <= r.t0 ? r.from : r.from + ((r.to - r.from) * (t - r.t0)) / (r.t1 - r.t0);
}

std::size_t paramIndex(const Spec &spec, const std::string &n) {
  return std::size_t(std::find(spec.params.begin(), spec.params.end(), n) - spec.params.begin());
}

// JavaScript's Math.round, for the values here (non-negative)
double jsRound(double x) { return std::floor(x + 0.5); }

struct After {
  double press1, rub1;
};
After fingerAfter(const Excitation &ex, unsigned k, double fs) {
  const double on = ex.finger ? 1 : 0;
  return {on + (ex.press - on) * std::exp(-double(k) / (engine::pressTime * fs)), ex.rub * std::exp(-double(k) / (engine::rubDecay * fs))};
}

}  // namespace

int Layout::off(std::string_view name) const {
  for (std::size_t i = 0; i < names.size(); i++)
    if (names[i] == name) return 32 + int(i);
  return -1;
}

Layout layout(const Spec &spec) {
  Layout lay;
  for (const char *n : ENGINE_U32) lay.names.emplace_back(n);
  for (const char *n : ENGINE_F32) lay.names.emplace_back(n);
  for (const auto &n : spec.params) lay.names.push_back(n);
  for (const auto &n : spec.ramps) lay.names.push_back(rampName(n));
  const std::size_t words = 32 + lay.names.size();
  lay.size = (words * 4 + 15) / 16 * 16;
  return lay;
}

void rampTo(Excitation &ex, const Spec &spec, const double *P, const double *prev, double fs, bool stepsChanged, double over) {
  if (spec.ramps.empty()) return;
  const std::vector<Ramp> old = ex.ramps;
  ex.ramps.assign(spec.ramps.size(), Ramp{});
  for (std::size_t i = 0; i < spec.ramps.size(); i++) {
    const std::size_t p = paramIndex(spec, spec.ramps[i]);
    const double from = stepsChanged || !prev ? P[p] : !old.empty() ? rampAt(old[i], ex.samp) : prev[p];
    ex.ramps[i] = {from, P[p], ex.samp, ex.samp + std::max(1.0, jsRound(over * fs))};
  }
}

void packParams(const Spec &spec, const Layout &lay, Excitation &ex, const double *P, unsigned K, unsigned k, double fs, void *block) {
  const std::size_t words = lay.size / 4;
  std::vector<float> f(words, 0.0f);
  std::vector<std::uint32_t> u(words, 0u);
  std::vector<bool> isU(words, false);
  auto setF = [&](int at, double v) { f[std::size_t(at)] = float(v); isU[std::size_t(at)] = false; };
  auto setU = [&](int at, std::uint32_t v) { u[std::size_t(at)] = v; isU[std::size_t(at)] = true; };

  if (spec.stick) {   // a stick stays in the place it landed in (src/engine/stick.js)
    for (int h = 0; h < 4; h++) { setF(16 + h * 4, -1e9); setF(16 + h * 4 + 1, 1); }
    for (const Hit &x : ex.hits) {
      const int h = x.slot;
      setF(h * 4, x.x); setF(h * 4 + 1, x.y); setF(h * 4 + 2, std::max(0.6, x.w)); setF(h * 4 + 3, x.amp);
      setF(16 + h * 4, (x.startS - ex.samp) * K); setF(16 + h * 4 + 1, x.durS * K);
    }
  } else for (int h = 0; h < 4; h++) {
    if (std::size_t(h) < ex.hits.size()) {
      const Hit &x = ex.hits[std::size_t(h)];
      const double steps = x.durS * K;
      setF(h * 4, x.x); setF(h * 4 + 1, x.y); setF(h * 4 + 2, std::max(0.7, x.w));
      setF(h * 4 + 3, (x.amp / stepScale(K, fs)) * 2 / steps);
      setF(16 + h * 4, (x.startS - ex.samp) * K); setF(16 + h * 4 + 1, steps);
    } else {
      setF(16 + h * 4, -1e9); setF(16 + h * 4 + 1, 1);
    }
  }
  ex.seed = ex.seed * 1664525u + 1013904223u;
  setU(lay.off("steps"), k * K); setU(lay.off("K"), K); setU(lay.off("mk"), ex.mk); setU(lay.off("seed"), ex.seed);
  const After a1 = fingerAfter(ex, k, fs);
  setF(lay.off("fx"), ex.fpos[0]); setF(lay.off("fy"), ex.fpos[1]);
  const double r = stepScale(K, fs);
  setF(lay.off("fdamp"), ex.finger ? spec.fingerDamp / r : 0); setF(lay.off("frad"), ex.frad);
  setF(lay.off("pl0"), (engine::pressForce * spec.fingerPush * ex.press) / (r * r)); setF(lay.off("pl1"), (engine::pressForce * spec.fingerPush * a1.press1) / (r * r));
  setF(lay.off("rb0"), (engine::rubForce * spec.fingerPush * ex.rub) / std::pow(r, 1.5)); setF(lay.off("rb1"), (engine::rubForce * spec.fingerPush * a1.rub1) / std::pow(r, 1.5));
  setF(lay.off("edec"), std::exp(-1 / (engine::glowTime * fs * K)));
  const Actuator &a = ex.act;
  setF(lay.off("az0"), a.z); setF(lay.off("av0"), a.v); setF(lay.off("aT"), a.T); setF(lay.off("aw"), a.w); setF(lay.off("ah"), 1 / (fs * K));
  for (std::size_t i = 0; i < spec.params.size(); i++) setF(lay.off(spec.params[i]), P[i]);
  // ramped parameters: their value at the batch's start, and a step's change towards their value at its end
  for (std::size_t i = 0; i < spec.ramps.size(); i++) {
    const double Pn = P[paramIndex(spec, spec.ramps[i])];
    const bool has = !ex.ramps.empty();
    const double v0 = has ? rampAt(ex.ramps[i], ex.samp) : Pn, v1 = has ? rampAt(ex.ramps[i], ex.samp + k) : Pn;
    setF(lay.off(spec.ramps[i]), v0); setF(lay.off(rampName(spec.ramps[i])), (v1 - v0) / (double(k) * K));
  }

  auto *out = static_cast<unsigned char *>(block);
  for (std::size_t w = 0; w < words; w++) std::memcpy(out + 4 * w, isU[w] ? static_cast<const void *>(&u[w]) : &f[w], 4);
  advance(ex, k, fs);
}

void advance(Excitation &ex, unsigned k, double fs) {
  const After a1 = fingerAfter(ex, k, fs);
  ex.press = a1.press1; ex.rub = a1.rub1; ex.samp += k;
  ex.act = actuatorAt(ex.act, double(k) / fs);
  std::erase_if(ex.hits, [&](const Hit &h) { return !(h.startS + h.durS > ex.samp - 1); });
}

Actuator actuatorAt(const Actuator &a, double t) {
  const double A = a.z - a.T, B = a.v + a.w * A, e = std::exp(-a.w * t);
  return {a.T + (A + B * t) * e, (B - a.w * (A + B * t)) * e, a.T, a.w};
}

bool fingerActive(const Excitation &ex) { return ex.finger || ex.press > 1e-4 || ex.rub > 1e-4; }

void addHit(Excitation &ex, const Hit &h) {
  if (ex.hits.size() > 3) ex.hits.erase(ex.hits.begin());
  Hit x = h;
  for (x.slot = 0; std::any_of(ex.hits.begin(), ex.hits.end(), [&](const Hit &o) { return o.slot == x.slot; });) x.slot++;
  ex.hits.push_back(x);
  ex.lastHit = std::max(ex.lastHit, h.startS);
}

void retime(const float *cur, const float *prev, float *out, std::size_t n, double ratio) {
  for (std::size_t i = 0; i < n; i++) out[i] = float(double(cur[i]) - (double(cur[i]) - double(prev[i])) / ratio);
}

void gridLaplacian(unsigned G, const std::uint32_t *ix, std::size_t nix, const float *v, float *out, std::size_t n) {
  std::fill(out, out + n, 0.0f);
  for (std::size_t j = 0; j < nix; j++) {
    const std::size_t k = ix[j];
    out[k] = float(double(v[k - 1]) + double(v[k + 1]) + double(v[k - G]) + double(v[k + G]) - 4 * double(v[k]));
  }
}

}  // namespace resonant
