#include "resonant/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <stdexcept>

#include "kit.h"

namespace resonant {

namespace {

constexpr double PI = 3.141592653589793, SQRT2 = 1.4142135623730951;

// biquads (RBJ cookbook), normalised, as dsp.js
Biquad norm(double b0, double b1, double b2, double a0, double a1, double a2) { return {b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0}; }
double W(double fs, double f) { return (2 * PI * std::min(f, 0.45 * fs)) / fs; }
Biquad lp(double fs, double f, double Q) {
  const double w = W(fs, f), a = std::sin(w) / (2 * Q), c = std::cos(w);
  return norm((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + a, -2 * c, 1 - a);
}
Biquad hp(double fs, double f, double Q) {
  const double w = W(fs, f), a = std::sin(w) / (2 * Q), c = std::cos(w);
  return norm((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + a, -2 * c, 1 - a);
}
Biquad peak(double fs, double f, double Q, double dB) {
  const double w = W(fs, f), a = std::sin(w) / (2 * Q), c = std::cos(w), A = std::pow(10, dB / 40);
  return norm(1 + a * A, -2 * c, 1 - a * A, 1 + a / A, -2 * c, 1 - a / A);
}
Biquad shelfLo(double fs, double f, double dB) {
  const double w = W(fs, f), c = std::cos(w), A = std::pow(10, dB / 40), a = std::sin(w) / SQRT2, s = 2 * std::sqrt(A) * a;
  return norm(A * ((A + 1) - (A - 1) * c + s), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - s), (A + 1) + (A - 1) * c + s,
              -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - s);
}
Biquad shelfHi(double fs, double f, double dB) {
  const double w = W(fs, f), c = std::cos(w), A = std::pow(10, dB / 40), a = std::sin(w) / SQRT2, s = 2 * std::sqrt(A) * a;
  return norm(A * ((A + 1) + (A - 1) * c + s), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - s), (A + 1) - (A - 1) * c + s,
              2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - s);
}

double bessel0(double x) {
  double s = 1, t = 1;
  for (int k = 1; k < 30; k++) {
    const double q = x / (2 * k);
    t *= q * q;
    s += t;
  }
  return s;
}

AmpKnobs merge(AmpKnobs a, const AmpKnobs &b) {
  if (b.tone) a.tone = b.tone;
  if (b.drive) a.drive = b.drive;
  if (b.mid) a.mid = b.mid;
  if (b.inGain) a.inGain = b.inGain;
  if (b.direct) a.direct = b.direct;
  if (b.coilHz) a.coilHz = b.coilHz;
  if (b.coilQ) a.coilQ = b.coilQ;
  return a;
}

constexpr int UP_MAX = 8;   // the most output samples per input sample

}  // namespace

std::array<double, 2> coilOf(AmpKind kind, const AmpKnobs &p) {
  std::array<double, 2> c;
  if (kind == AmpKind::bass) {   // fitted at tone 0.3 (790 Hz, Q 0.92)
    const double tone = p.tone.value_or(0.3);
    c = {400 * std::pow(8, tone), 0.66 + 0.4 * tone};
  } else c = {4175 + 3500 * p.tone.value_or(0.55), 1.55};   // fitted at tone 0.55 (6100 Hz, Q 1.55)
  return {p.coilHz.value_or(c[0]), p.coilQ.value_or(c[1])};
}

AmpDesign ampDesign(double fs, AmpKind kind, const AmpKnobs &p) {
  AmpDesign c;
  const auto [coilHz, coilQ] = coilOf(kind, p);
  if (p.direct.value_or(0) > 0) {   // the coils alone; a clipping stage so far from clipping that it is a straight line
    c.pre = {lp(fs, coilHz, coilQ)};
    c.g = 1e-4; c.bias = 0; c.stages = 1; c.level = 1e4;
    return c;
  }
  if (kind == AmpKind::bass) {
    const double drive = p.drive.value_or(0.2);
    c.pre = {lp(fs, coilHz, coilQ)};   // the pickups' coils against the cable and the tone knob
    c.g = 1 + 14 * drive * drive; c.bias = 0.15 * drive; c.stages = 1;
    c.post = {hp(fs, 40, 0.7), lp(fs, 4000, 0.7)};
  } else {
    const double tone = p.tone.value_or(0.55), drive = p.drive.value_or(0.25), mid = p.mid.value_or(0.5), F = 2 * fs;
    c.pre = {lp(fs, coilHz, coilQ), hp(fs, 90 + 60 * drive, 0.7), peak(fs, 750, 0.8, 9 * drive)};
    c.os = {lp(F, 0.22 * F, 0.6), lp(F, 0.22 * F, 1.3)};   // around the clipping, at twice the rate
    c.g = 2.5 * std::pow(160, drive); c.bias = 0.12; c.stages = 2;
    c.post = {shelfLo(fs, 120, 3 - 6 * mid), peak(fs, 650, 0.7, 10 * (mid - 0.5)), shelfHi(fs, 3000, -6 + 12 * tone),
              hp(fs, 75, 0.7), peak(fs, 110, 1.2, 4), peak(fs, 2600, 1.5, 3), lp(fs, 5200, 0.9), lp(fs, 6500, 0.6)};
  }
  // about the same level whatever the drive: the guitar's divides out how loud a strummed chord leaves the clipping,
  // which grows with the gain up to about GUITAR_FULL and then levels off (measured)
  constexpr double GUITAR_FULL = 14;
  c.level = c.stages == 1 ? 0.6 / std::tanh(c.g * 0.6) : 0.64 * std::pow(1 + std::pow(GUITAR_FULL / c.g, 1.5), 2.0 / 3);
  return c;
}

double ampGain(AmpKind kind, const AmpKnobs &p) {
  const AmpDesign c = ampDesign(48000, kind, p);
  return 2 * p.inGain.value_or(1) * c.g * c.level * (c.stages == 2 ? 1.8 : 1);
}

double pickupGain(int kind, double gain, double ref, double fs) { return gain * std::pow(fs / ref, kind); }
float pickupNear(double nearHz, double fs) { return float((2 * PI * nearHz) / fs); }
float pickupCancel(double cancelHz, double fs) { return float(1 - std::exp((-2 * PI * cancelHz) / fs)); }

std::vector<float> resampleTable(double inRate, double outRate) {
  const double cut = 0.95 * std::min(1.0, outRate / inRate), i0b = bessel0(8);
  std::vector<float> table(std::size_t(RS_PHASES + 1) * RS_TAPS);
  for (int p = 0; p <= RS_PHASES; p++) {
    const double frac = double(p) / RS_PHASES;
    double sum = 0;
    for (int t = 0; t < RS_TAPS; t++) {
      const double x = t - (RS_TAPS / 2.0 - 1) - frac;   // distance from the output point, in input samples
      const double sinc = x == 0 ? 1 : std::sin(PI * cut * x) / (PI * cut * x);
      const double r = x / (RS_TAPS / 2.0);
      const double w = bessel0(8 * std::sqrt(std::max(0.0, 1 - r * r))) / i0b;
      const double v = cut * sinc * w;
      table[std::size_t(p) * RS_TAPS + t] = float(v);
      sum += v;
    }
    for (int t = 0; t < RS_TAPS; t++) {
      float &e = table[std::size_t(p) * RS_TAPS + t];
      e = float(double(e) / sum);   // unity gain at DC
    }
  }
  return table;
}

// ---- the blocks

void DspBlock::Free::operator()(void *p) const { ::operator delete(p, std::align_val_t(16)); }
DspBlock::DspBlock(std::size_t bytes) : p_(::operator new(std::max<std::size_t>(bytes, 16), std::align_val_t(16))) {
  std::memset(p_.get(), 0, std::max<std::size_t>(bytes, 16));
}

Pickup::Pickup(int kind, float g, float lows, float cancel) : b_(dsp_pickup_size()) { set(kind, g, lows, cancel); }
void Pickup::set(int kind, float g, float lows, float cancel) { dsp_pickup_init(b_.get(), kind, g, lows, cancel); }
void Pickup::past(float before, float last) { dsp_pickup_past(b_.get(), before, last); }
void Pickup::run(float *x, unsigned n) { dsp_pickup_run(b_.get(), x, n); }

StringAmp::StringAmp(double fs, AmpKind kind) : b_(dsp_amp_size()), fs_(fs), kind_(kind) {
  reset();
  set({});
}
void StringAmp::set(const AmpKnobs &p, std::optional<double> out) {
  p_ = merge(p_, p);
  if (out) out_ = *out;
  const AmpDesign c = ampDesign(fs_, kind_, p_);
  dsp_amp_cfg(b_.get(), int(c.pre.size()), int(c.os.size()), int(c.post.size()), c.stages, c.g, c.bias, c.level, p_.inGain.value_or(1), out_);
  int k = 0;
  for (const auto *list : {&c.pre, &c.os, &c.post})
    for (const Biquad &f : *list) dsp_amp_bq(b_.get(), k++, f.b0, f.b1, f.b2, f.a1, f.a2);
}
void StringAmp::reset() { dsp_amp_reset(b_.get()); }
void StringAmp::run(float *x, unsigned n) { dsp_amp_run(b_.get(), x, n); }

Resampler::Resampler(double inRate, double outRate) : b_(dsp_rs_size()) { setRates(inRate, outRate); }
void Resampler::setRates(double inRate, double outRate) {
  if (outRate > UP_MAX * inRate) throw std::invalid_argument("resampler: too far up");
  in_ = inRate; out_ = outRate; step_ = inRate / outRate; same_ = inRate == outRate;
  dsp_rs_init(b_.get(), step_);
  if (!same_) {
    const std::vector<float> t = resampleTable(inRate, outRate);
    std::memcpy(dsp_rs_table(b_.get()), t.data(), t.size() * sizeof(float));
  }
}
void Resampler::push(const float *x, std::size_t n, std::vector<float> &out) {
  if (same_) { out.insert(out.end(), x, x + n); return; }
  const unsigned inMax = dsp_rs_in_max();
  scratch_.resize(std::size_t(inMax) * (1 + UP_MAX) + 8);
  for (std::size_t i = 0; i < n; i += inMax) {
    const unsigned k = unsigned(std::min<std::size_t>(inMax, n - i));
    const unsigned got = dsp_rs_push(b_.get(), x + i, k, scratch_.data());
    out.insert(out.end(), scratch_.data(), scratch_.data() + got);
  }
}

int Limiter::init(void *lim, double sr, LimiterSettings s) {
  const int L = std::max(1, int(std::floor(s.ahead * sr + 0.5)));   // Math.round
  return dsp_lim_init(lim, L, float(s.ceiling), float(1 - std::exp(-3.0 / L)), float(1 - std::exp(-1 / (s.release * sr))));
}
Limiter::Limiter(double sr, LimiterSettings s) : b_(dsp_lim_size()), L_(init(b_.get(), sr, s)) {}
float Limiter::gain() const { return dsp_lim_gain(b_.get()); }
void Limiter::run(float *l, float *r, unsigned n) { dsp_lim_run(b_.get(), l, r, n); }

Bus::Bus(double sr) : b_(dsp_bus_size()) {
  dsp_bus_init(b_.get(), float(sr));
  Limiter::init(dsp_bus_lim(b_.get()), sr);
}
void Bus::set(float gain, float send) { dsp_bus_set(b_.get(), gain, send); }
void Bus::run(float *l, float *r, const float *wet, unsigned n) { dsp_bus_run(b_.get(), l, r, wet, n); }

}  // namespace resonant
