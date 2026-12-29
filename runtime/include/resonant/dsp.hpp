// The signal processing after the simulation: the filters' design
// and owners for the per-sample blocks (src/dsp_blocks.h).
//
//   Pickup     a grid instrument's pickup: displacement, velocity or acceleration, times a gain
//   StringAmp  a bass's or guitar's amp (its filters designed here)
//   Resampler  the simulation rate to the output rate (windowed sinc; its table made here)
//   Limiter    the look-ahead peak limiter
//   Bus        the master bus: room, DC blocker, gain, limiter
#pragma once
#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <vector>

struct dsp_pickup;   // src/dsp_blocks.h
struct dsp_amp;
struct dsp_rs;
struct dsp_lim;
struct dsp_bus;

namespace resonant {

/** A biquad, normalised (a0 = 1). */
struct Biquad {
  double b0, b1, b2, a1, a2;
};

enum class AmpKind { bass, guitar };

/** An amp's knobs, each 0..1; unset takes the amp's default. */
struct AmpKnobs {
  std::optional<double> tone, drive, mid, inGain;
  std::optional<double> direct{};          // 1: no amp, the pickups straight into the recorder
  std::optional<double> coilHz{}, coilQ{};   // the pickups' coils with the cable: their resonance (the tone knob's, unset)
};

/** An amp's filters (before, around and after the clipping), the clipping's gain and bias, and the output level. */
struct AmpDesign {
  std::vector<Biquad> pre, os, post;
  double g, bias, level;
  int stages;
};

AmpDesign ampDesign(double fs, AmpKind kind, const AmpKnobs &p);
/** The coils' resonance as the tone knob has it, or as given: Hz, Q. */
std::array<double, 2> coilOf(AmpKind kind, const AmpKnobs &p);
/** About the most an amp with knobs p turns a quiet signal up (a bound, for telling when a voice is silent). */
double ampGain(AmpKind kind, const AmpKnobs &p);
/** A pickup's gain at rate fs: gain * (fs / ref)^kind (kind 0..2: displacement, velocity, acceleration). */
double pickupGain(int kind, double gain, double ref, double fs);
/** An acceleration pickup's share of velocity, per sample: the two are equal at `nearHz`, and below it velocity leads. */
float pickupNear(double nearHz, double fs);

inline constexpr int RS_TAPS = 32, RS_PHASES = 256;
/** The resampler's polyphase table, (RS_PHASES + 1) x RS_TAPS, Kaiser-windowed sinc, unity gain at DC. */
std::vector<float> resampleTable(double inRate, double outRate);

/** The memory of one of dsp_blocks.h's blocks, 16-byte aligned, zeroed. */
template <class T> class DspBlock {
 public:
  explicit DspBlock(std::size_t bytes) : p_(::operator new(bytes, std::align_val_t(16))) { std::memset(p_.get(), 0, bytes); }
  T *get() const { return static_cast<T *>(p_.get()); }

 private:
  struct Free {
    void operator()(void *p) const { ::operator delete(p, std::align_val_t(16)); }
  };
  std::unique_ptr<void, Free> p_;
};

class Pickup {
 public:
  Pickup(int kind, float g, float lows = 0);
  void set(int kind, float g, float lows = 0);
  /** The two samples before the next one, for the differences. */
  void past(float before, float last);
  void run(float *x, unsigned n);

 private:
  DspBlock<dsp_pickup> b_;
};

class StringAmp {
 public:
  StringAmp(double fs, AmpKind kind);
  /** New knobs (merged with the ones set before); out: a gain after the amp. */
  void set(const AmpKnobs &p, std::optional<double> out = {});
  void reset();
  void run(float *x, unsigned n);
  const AmpKnobs &knobs() const { return p_; }

 private:
  DspBlock<dsp_amp> b_;
  double fs_;
  AmpKind kind_;
  AmpKnobs p_;
  double out_ = 1;
};

class Resampler {
 public:
  Resampler(double inRate, double outRate);
  /** Start again at other rates. */
  void setRates(double inRate, double outRate);
  /** Push n input samples; the output samples they complete are appended to out. */
  void push(const float *x, std::size_t n, std::vector<float> &out);

 private:
  DspBlock<dsp_rs> b_;
  double in_ = 0, out_ = 0, step_ = 1;
  bool same_ = true;
  std::vector<float> scratch_;
};

struct LimiterSettings {
  double ahead = 0.003, release = 0.15, ceiling = 0.89;
};

class Limiter {
 public:
  explicit Limiter(double sr, LimiterSettings s = {});
  /** Set up the limiter inside another block (the bus's). */
  static int init(dsp_lim *lim, double sr, LimiterSettings s = {});
  float gain() const;
  void run(float *l, float *r, unsigned n);

 private:
  DspBlock<dsp_lim> b_;
};

class Bus {
 public:
  explicit Bus(double sr);
  void set(float gain, float send);
  /** l, r in place; wet: the room's send. */
  void run(float *l, float *r, const float *wet, unsigned n);

 private:
  DspBlock<dsp_bus> b_;
};

}  // namespace resonant
