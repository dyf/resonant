// The parameter block a grid kernel reads, and the excitation that fills it: hits, the finger, the actuator,
// ramped parameters. A port of src/engine/params.js (docs/native.md, step 3, module 1); the block's layout is the
// one the C and WGSL kernels declare (src/engine/c.js: p_Params).
//
// Arithmetic is in double, in the JavaScript's order, so the block comes out the same (test/runtime).
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "resonant/spec.hpp"

namespace resonant {

/** Forces and per-step losses are defined per step at 48 kHz, one step per sample (see stepScale). */
inline constexpr double REF_RATE = 48000;
/** How many steps a 48 kHz sample is split into at another simulation rate fs with K steps per sample. */
inline double stepScale(double K, double fs) { return (K * fs) / REF_RATE; }

namespace engine {
inline constexpr double pressForce = 0.007;   // finger press, per audio-rate step
inline constexpr double rubForce = 0.004;     // finger rub noise
inline constexpr double pressTime = 0.006;    // seconds for a press to settle
inline constexpr double rubDecay = 0.06;      // seconds for rub energy to fade
inline constexpr double glowTime = 0.06;      // seconds for the vibration glow to fade
inline constexpr double fingerRadius = 0.05;  // in instrument radii
}  // namespace engine

/** A control turned while the instrument rings glides this long (s). */
inline constexpr double RAMP_TIME = 0.03;

/** Where each name sits in the block, in 4-byte words (after hit[16], ht[16]); size in bytes, padded to 16. */
struct Layout {
  std::vector<std::string> names;
  std::size_t size;
  int off(std::string_view name) const;
};
Layout layout(const Spec &spec);

/** A hit, in grid units: position, width, strength, duration and start in samples. */
struct Hit {
  double x, y, w, amp, durS, startS;
  std::optional<double> at = std::nullopt;   // the audio time (s) it was asked for, if one was
  int slot = 0;                              // which of the four it is (addHit): a stick's state stays there
};
/** A ramp, in samples: from `from` at t0 to `to` at t1. */
struct Ramp {
  double from, to, t0, t1;
};
/** An actuator (a hi-hat rod) moving towards T, critically damped at rate w (1/s). */
struct Actuator {
  double z = 0, v = 0, T = 0, w = 0;
};

/** Hits, finger, mic, actuator and ramps of one voice. Positions are in grid cells. */
struct Excitation {
  std::vector<Hit> hits;   // at most four
  bool finger = false;
  double fpos[2] = {0, 0};
  double frad = 2, press = 0, rub = 0;
  std::uint32_t mk = 0, seed = 1;
  double samp = 0;                  // samples so far
  Actuator act;
  std::vector<Ramp> ramps;          // one per spec.ramps once rampTo has run; empty before
  double lastHit = -1e9;            // when the last hit was added to start (samples)
};

/**
 * New parameters P (doubles, in spec.params order; prev: the ones before, or nullptr): the ramped ones glide
 * from where they are to P's over `over` seconds (fs: the simulation rate); a new step count jumps.
 */
void rampTo(Excitation &ex, const Spec &spec, const double *P, const double *prev, double fs, bool stepsChanged = false,
            double over = RAMP_TIME);

/** Fill the block (layout.size bytes) for the next batch of k samples of K steps, then advance ex by k samples. */
void packParams(const Spec &spec, const Layout &lay, Excitation &ex, const double *P, unsigned K, unsigned k, double fs,
                void *block);

/** Move ex k samples on: press and rub settle, the actuator moves, finished hits are dropped. */
void advance(Excitation &ex, unsigned k, double fs);

/** The actuator t seconds on (z, v; T and w kept). */
Actuator actuatorAt(const Actuator &a, double t);

/** Is the finger touching, or still settling or ringing from a rub? */
bool fingerActive(const Excitation &ex);

/** Add a hit starting at h.startS; keeps the last four. */
void addHit(Excitation &ex, const Hit &h);

/**
 * Keep the motion when the step changes length: out = cur - (cur - prev) / ratio, ratio = old step / new step.
 * (out may be prev.)
 */
void retime(const float *cur, const float *prev, float *out, std::size_t n, double ratio);

/** The kernels' 5-point Laplacian over the inside cells ix (out is zero elsewhere); out has n cells. */
void gridLaplacian(unsigned G, const std::uint32_t *ix, std::size_t nix, const float *v, float *out, std::size_t n);

}  // namespace resonant
