// The cymbals: a dished, hammered bronze plate, its middle resting on felts and its rim free (cymbal_step.cpp, and plate_step.hpp for
// the physics). The crash and the ride are two such plates, each fitted to recorded strokes.
#include "grid_kernels.hpp"
#include "plate_spec.hpp"
#include "resonant/geometry.hpp"

namespace resonant {
namespace {

struct Values : Metal {
  double felt;
};
const Values CRASH = {{.stiff = 1.571, .stretch = 156.9, .bell = 0.2227, .shoulder = 0.2153, .rim = 0.2407, .uneven = 0.1405, .spot = 0.1394,
                       .ring = 46.8, .metal = 1.625e-06, .air = 0.000123, .lift = 0.01668, .seat = 92.24, .heat = 2.615, .heatHz = 2439,
                       .speed = 16.0, .touch = 0.4436, .high = 2.763, .strike = 0.97}, 0.0006671};
const Values RIDE = {{.stiff = 1.264, .stretch = 1640.0, .bell = 0.1774, .shoulder = 0.225, .rim = 0.7183, .uneven = 0.2793, .spot = 0.1509,
                      .ring = 31.91, .metal = 2.815e-06, .air = 8.123e-05, .lift = 0.01125, .seat = 23.52, .heat = 12.89, .heatHz = 2439,
                      .speed = 11.12, .touch = 0.1499, .high = 6.866, .strike = 0.4807}, 0.0007547};
std::vector<PhysicsValue> physics() {
  auto rows = metalRows<Values>();
  rows.push_back({"felt", "", 0, 0.1, "what the felts of the stand take where they rub", &Values::felt});
  return physicsOf(rows, {CRASH, RIDE});
}

// ---- its outline and fields, in radii ----

double inside(double x, double y, const double *) { return hypot(x, y) < 1.0; }
double stiffness(double x, double y, const double *own) {
  const auto v = readAs<Values>(own);
  return stiffnessAt(v, hypot(x, y), hammered(x, y, v.spot));
}
double clamp(double x, double y, const double *) { return hypot(x, y) < 0.0863; }   // held by the stand's felts
double felt(double x, double y, const double *) { return hypot(x, y) < 0.1863; }    // rubbed by them

// ---- its controls ----

struct Controls { double size, tension, wash, damp, hard; };
struct Params { double mu2, s0, s1, s2, vk, rk, hd, hr, stm, stk, stv, eh, er, es, sh, sf, kr; };

constexpr double RATIO = 27.5 / 64;   // its radius in cells over the grid's side: some room round it for the free rim's ring
constexpr GridTune TUNE = {RATIO, 36, 4, {1.1133, 1.0964, 1.0815, 1.0638, 1.0439, 1.0373, 1.0266, 1}};
/** With the bending corrected, which leaves a grid less to make up for. (By grid_tune.js too; the grid it was fitted on goes without.) */
constexpr GridTune CORRECTED = {RATIO, 36, 4, {1.0586, 1.0514, 1.0479, 1.0436, 1.0283, 1.0067, 0.9987, 1}};
constexpr double COARSER = 63.5 * RATIO;   // (than that grid, however its radius is rounded)
constexpr double GRAMS = 62.53;       // the stick
constexpr double UNITS = 140;         // of displacement a metre
constexpr double TURN = 6.28318530717959;

/** The stiffness a step at 48 kHz. The metal is 0.5 * 4^tension mm thick; tones go as thickness over diameter squared. */
double muOf(const Controls &c, const Values &v, double R, const GridTune &tune = TUNE) {
  return 2.0 * pm::pow(14.0 / c.size, 2.0) * 0.5 * pm::pow(4.0, c.tension) * v.stiff * pm::pow(R / R_UNIT, 2.0) * tune.at(R);
}
double correctedMu(const Controls &c, const Values &v, double R) { return R < COARSER ? muOf(c, v, R, CORRECTED) : 0; }
double steps(const double *in, double fs, double R) {
  return plateSteps(muOf(readAs<Controls>(in), readAs<Values>(in + COUNT<Controls>), R), fs);
}
double longSteps(const double *in, double fs, double R) {
  return correctedSteps(correctedMu(readAs<Controls>(in), readAs<Values>(in + COUNT<Controls>), R), 1.0, fs);
}
void params(const double *in, double fs, double K, double R, double *out) {
  const auto c = readAs<Controls>(in);
  const auto v = readAs<Values>(in + COUNT<Controls>);
  const double r = K * fs / 48000.0, h2 = pm::pow(R / R_UNIT, 2.0), dt = 1.0 / (fs * K);
  const double mu = muEither(muOf(c, v, R) / r, correctedMu(c, v, R) / r), heat = TURN * v.heatHz;
  const Bending bending = bendingOf(v, c.wash, c.damp, r, h2, mu, heat);
  const double T60 = v.ring * pm::pow(1.0 - c.damp, 4.5) + 0.5 * c.damp;
  const double radius = c.size * 0.0127;   // m
  // the stick: its tip's share of its weight over a cell of the plate's, and its speed a step
  const double stm = GRAMS / RIGID * pm::pow(R + 1.09, 2.0) / (8500.0 * 0.5 * pm::pow(4.0, c.tension) * radius * radius);
  const double stv = v.speed * UNITS * dt;
  // the curve's spring: sound in bronze times the curvature of a cap this high, 2 height / radius^2
  const double sh = pm::pow(2 * BRONZE * v.lift * dt / radius, 2.0);
  writeTo(out, Params{.mu2 = mu * mu, .s0 = 6.9 / (T60 * fs * K), .s1 = bending.s1, .s2 = bending.s2, .vk = bending.vk,
                      .rk = pm::pow(TURN * v.seat / (fs * K), 2.0), .hd = bending.hd, .hr = 1.0 - pm::exp(-heat / (fs * K)),
                      .stm = stm, .stk = tipSpring(v, stm, stv, c.hard, dt), .stv = stv,
                      .eh = v.high, .er = radius / 343.0 * fs, .es = v.strike,
                      .sh = sh, .sf = v.felt / r,
                      // the felts and the wing nut hold it from bobbing and rocking, at 3 Hz (a loose one slower; neither is heard)
                      .kr = std::fmin(1.0, pm::pow(18.84955592153876 * dt, 2.0) / sh)});
}

}  // namespace

Spec cymbalSpec() {
  return {
      .id = "cymbal",
      .params = {"mu2", "s0", "s1", "s2", "vk", "rk", "hd", "hr", "stm", "stk", "stv", "eh", "er", "es", "sh", "sf", "kr"},
      .ramps = {"mu2"},
      .fingerDamp = 0.012,
      // of the engine's press and rub, which on this plate's cells would be some 1700 N (the ride): a fingertip's 3 N
      .fingerPush = 0.0018,
      .pickup = int(PickupKind::velocity),   // (the microphone's: the air's pressure goes as its change)
      .gain = 88000.0,
      .fields = {"dk", "clamp", "felt"},
      .outlines = {{"crash", inside, {stiffness, clamp, felt}, true}, {"ride", inside, {stiffness, clamp, felt}, true}},
      .cpu = {36, 36 * RATIO},
      // live, the GPU plays it on 48 cells (the whole kit in 7.2 ms for 10.7 ms of sound on an RTX 5070 Ti; 9.7 on 56, 13.8 on 64);
      // offline renders take the 64 it was fitted on
      .gpu = {48, 48 * RATIO},
      .coarsest = 36,   // on fewer the ring round the free rim would not fit, and the rim would be held where it is cut
      .fine = 64,
      .carries = {"lp", "bp", "hb", "wh", "dw"},
      .coupling = CouplingKind::stretch,
      .hit = {0.0206, 0.03, 0.25, 0.0, 1.0},   // (a stick: how long it rings on; its speed)
      .kernels = cymbalKernels,
      .control = {{{"size", 18.0}, {"tension", 0.4}, {"wash", 0.5}, {"damp", 0.0}, {"hard", 1.0}}, steps, params, longSteps},
      .stick = true,
      .shell = true,
      .physics = physics(),
  };
}

}  // namespace resonant
