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
const Values CRASH = {{.stiff = 1.617, .stretch = 81.05, .bell = 0.2044, .shoulder = 0.2107, .rim = 0.296, .uneven = 0.1336, .spot = 0.0647,
                       .ring = 42.09, .metal = 1.387e-06, .air = 5.99e-05, .lift = 0.02295, .seat = 82.1, .heat = 2.342, .heatHz = 2439,
                       .speed = 16.0, .touch = 0.4436, .high = 2.763, .strike = 0.97}, 0.0008775};
const Values RIDE = {{.stiff = 1.565, .stretch = 1307, .bell = 0.1205, .shoulder = 0.1122, .rim = 0.3103, .uneven = 0.2185, .spot = 0.08154,
                      .ring = 16.94, .metal = 1.229e-06, .air = 0.0002075, .lift = 0.012, .seat = 25.08, .heat = 6.926, .heatHz = 2439,
                      .speed = 11.12, .touch = 0.1499, .high = 6.866, .strike = 0.4807}, 0.0007071};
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
constexpr GridTune TUNE = {RATIO, 36, 4, {1.1119, 1.1073, 1.0833, 1.0732, 1.0471, 1.0392, 1.0306, 1}};
constexpr double COARSER = 63.5 * RATIO;   // than the grid it was fitted on, which keeps to its steps
constexpr double GRAMS = 62.53;       // the stick
constexpr double UNITS = 140;         // of displacement a metre
constexpr double TURN = 6.28318530717959;

/** The stiffness a step at 48 kHz. The metal is 0.5 * 4^tension mm thick; tones go as thickness over diameter squared. */
double muOf(const Controls &c, const Values &v, double R) {
  return 2.0 * pm::pow(14.0 / c.size, 2.0) * 0.5 * pm::pow(4.0, c.tension) * v.stiff * pm::pow(R / R_UNIT, 2.0) * TUNE.at(R);
}
double steps(const double *in, double fs, double R) {
  return plateSteps(muOf(readAs<Controls>(in), readAs<Values>(in + COUNT<Controls>), R), fs);
}
/**
 * The longest step on the grids a CPU plays live: the ride's on 48 cells, at one a sample. In so long a step the bell's waves round
 * 4 kHz lag (the stencil that holds its shortest ones to what the step can follow slows those too), so they stay in the bell, and the
 * felts there would take 2.9 times as much of them as on the fine grid, 1.1 to 1.3 times as much of the octaves beside
 * (test/reference/felt_share.js). So past the usual step the felts rub less: by half at the ride's, which brings its octaves nearest
 * the fine grid's.
 */
constexpr double LONGEST = 0.77, RIDE_STEP = 0.756;
double feltShare(double mu) { return std::fmin(1.0, 1.0 - 0.5 * (mu - CORRECTED_MOST) / (RIDE_STEP - CORRECTED_MOST)); }
double longSteps(const double *in, double fs, double R) {
  const double longest = R < 48.5 * RATIO ? LONGEST : CORRECTED_MOST;
  return R < COARSER ? correctedSteps(muOf(readAs<Controls>(in), readAs<Values>(in + COUNT<Controls>), R), 1.0, fs, longest) : 0;
}
void params(const double *in, double fs, double K, double R, double *out) {
  const auto c = readAs<Controls>(in);
  const auto v = readAs<Values>(in + COUNT<Controls>);
  const double r = K * fs / 48000.0, h2 = pm::pow(R / R_UNIT, 2.0), dt = 1.0 / (fs * K);
  const double mu = muOf(c, v, R) / r, heat = TURN * v.heatHz;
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
                      .sh = sh, .sf = v.felt * feltShare(mu) / r,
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
      // live on a CPU thread, at one step a sample (plate_step.hpp, Corrected): in the page twice as fast as it plays
      .cpu = {48, 48 * RATIO},
      // live, the GPU plays it on 52 cells, the most that one step a sample will do for; offline renders take the 64 it was fitted on
      .gpu = {52, 52 * RATIO},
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
