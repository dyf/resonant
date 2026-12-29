// The shaped drum: an ideal membrane (the 2-D wave equation) whose losses grow with the pitch, clamped at the rim
// (membrane_step.cpp).
#include <cmath>

#include "grid_kernels.hpp"
#include "instrument_specs.hpp"
#include "resonant/geometry.hpp"
#include "resonant/pmath.hpp"

namespace resonant {
namespace {

// its outlines, in radii, y down (the page draws the same: src/app/draw.js)
double inRound(double x, double y, const double *) { return x * x + y * y < 1.0; }
double inSquare(double x, double y, const double *) { return std::fabs(x) < 0.886 && std::fabs(y) < 0.886; }   // as large as the circle
double inStar(double x, double y, const double *) {
  const double angle = std::atan2(-y, x) - 1.5707963267948966;
  return hypot(x, y) < 0.6 + 0.32 * std::cos(5.0 * angle);
}
double inHeart(double x, double y, const double *) {
  const double a = std::fabs(x) * 0.62, b = -y * 0.62 + 0.5;
  return a + b > 1.0 ? hypot(a - 0.25, b - 0.75) < 0.35355 : a < b;
}

struct Controls { double tension, damp; };
/** membrane_step.cpp's, then the wave speed, for the page's readout of the pitch. */
struct Params { double c2, s0, s1, speed; };

constexpr double FUNDAMENTAL = 0.3828;   // of a round membrane, in wave speeds a radius: j01 / 2 pi
constexpr double FASTEST = 0.68;         // cells a step: the scheme is stable below 0.707
/** The note it is tuned to: 60 to 240 Hz. */
double noteOf(const Controls &c) { return 60.0 * pm::pow(2.0, c.tension * 2.0); }

/** One step a sample, unless the waves would run too fast for it (high tension, a low rate, a fine grid). */
double steps(const double *in, double fs, double R) {
  return std::fmax(1.0, std::ceil(noteOf(readAs<Controls>(in)) * R / (FUNDAMENTAL * fs * FASTEST) - 1e-9));
}
void params(const double *in, double fs, double K, double R, double *out) {
  const auto c = readAs<Controls>(in);
  const double speed = std::fmin(FASTEST, noteOf(c) * R / (FUNDAMENTAL * fs * K));
  const double T60 = 0.15 + 3.8 * pm::pow(1.0 - c.damp, 1.6);
  writeTo(out, Params{.c2 = speed * speed, .s0 = 6.9 / (T60 * fs * K), .s1 = (0.0004 + 0.0035 * c.damp) * 48000.0 / (fs * K), .speed = speed});
}

}  // namespace

Spec drumSpec() {
  return {
      .id = "drum",
      .params = {"c2", "s0", "s1"},
      .ramps = {"c2"},
      .fingerDamp = 0.03,
      .pickup = int(PickupKind::displacement),
      .outlines = {{"round", inRound}, {"square", inSquare}, {"star", inStar}, {"heart", inHeart}},
      .cpu = {64, 28.0},
      .gpu = {64, 28.0},
      .coarsest = 16,
      .fine = 64,
      .carries = {"lp"},
      .hit = {0.025, 0.059, 0.00025, 0.0032, 0.5},
      .kernels = membraneKernels,
      .control = {{{"tension", 0.4}, {"damp", 0.3}}, {"_c"}, steps, params},
  };
}

}  // namespace resonant
