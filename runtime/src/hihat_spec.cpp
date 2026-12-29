// The hi-hat: two 14 inch cymbals face to face, side by side on the grid, the top one left (hihat_step.cpp has what is the hat's own,
// plate_step.hpp the plates' physics). One hat, fitted to recorded strokes open, half open, closed and by the foot.
//
// The top cymbal sits on the clutch's felts, a stiff spring that gives a little late (it takes up the stroke's bounce), and the
// clutch on the rod, which the pedal moves. The bottom one's middle is held fast by the stand's cup, tilted so that shutting the hat
// does not trap the air.
#include "grid_kernels.hpp"
#include "plate_spec.hpp"
#include "resonant/geometry.hpp"

namespace resonant {
namespace {

struct Values : Metal {   // (stiff at a thickness of 1.07 mm, 900 g a cymbal)
  double bottom, clamp, late, hard, sticky, rub, shut, tilt, slit, grams;
};
const Values HAT = {{.stiff = 1.856, .stretch = 479.4, .bell = 0.4469, .shoulder = 0.6468, .rim = 0.147, .uneven = 0.3, .spot = 0.147,
                     .ring = 33.66, .metal = 1.857e-8, .air = 1.345e-5, .lift = 0.05442, .seat = 2391, .heat = 17.73, .heatHz = 2439,
                     .speed = 14.07, .touch = 0.188, .high = 3.859, .strike = 0.78},
                    0.873, 0.1116, 0.1404, 270.3, 0.03511, 0.000626, 1.462, 4.51, 0.003535, 52};
std::vector<PhysicsValue> physics() {
  auto rows = metalRows<Values>();
  rows.insert(rows.end(), {
      {"bottom", "share", 0.3, 3, "how stiff the bottom cymbal is, of the top one", &Values::bottom},
      {"clamp", "radii", 0.02, 0.4, "how far out the felts of the clutch hold the top cymbal", &Values::clamp},
      {"late", "", 0, 1, "how much those felts give a little late: their loss factor", &Values::late},
      {"hard", "", 1, 1e5, "how stiff the cymbals are where they touch", &Values::hard},
      {"sticky", "", 0, 10, "what a touch loses as they close", &Values::sticky},
      {"rub", "share", 0, 0.5, "what rubbing takes of the motion where they touch, a 48 kHz sample", &Values::rub},
      {"shut", "s", 0.005, 100, "pressed together, how soon the pair stops, 60 dB down", &Values::shut},
      {"tilt", "mm", 0, 12, "how much further apart the tilt of the bottom one puts the near rims than the far, each radius", &Values::tilt},
      {"slit", "m", 1e-4, 0.1, "the way out for the air at the rim", &Values::slit},
      {"grams", "g", 5, 300, "how heavy the stick is", &Values::grams},
  });
  return physicsOf(rows, {HAT});
}

constexpr double RADIUS = 14 * 0.0127;   // m
constexpr double AREA = 3.141592653589793 * (RADIUS * RADIUS);
constexpr double GRAMS = 900;            // a cymbal
constexpr double MM = 0.14;              // displacement units a millimetre
constexpr double TURN = 6.283185307179586;

// ---- its outline and fields, in units of the grid's R (31/64 of its side) ----

// each disc's middle, left and right, and its radius: a cymbal on half the grid's width as on a grid of its own (27.5 of 64 cells),
// some empty cells between the two, so that neither's bending reaches into the other
constexpr double MIDDLE = 16.0 / 31, DISC = 13.75 / 31;

/** A place on one of the discs, in its radii: across it, down it, from its middle. */
struct Place { double x, y, r; bool top; };
Place placeOf(double x, double y) {
  const bool top = x < 0.0;
  const double across = x - (top ? -MIDDLE : MIDDLE);
  return {across / DISC, y / DISC, hypot(across, y) / DISC, top};
}

/** How far the rims stray from true (mm) at a place on the top disc: a few waves round the rim, 2 to 7 a turn, 0.3 mm rms and 1 mm at
 * most. So a closing pair meets at scattered places round the rim, not all along one side. */
double wavy(double x, double y) {
  struct Wave { double height, c, s; };
  static const auto WAVES = [] {
    std::array<Wave, 6> w;
    constexpr double shape[6][2] = {{0.55, 0.3}, {0.45, -0.8}, {0.3, 0.5}, {0.3, 1.0}, {0.2, -0.4}, {0.2, 0.9}};   // height, phase
    for (std::size_t i = 0; i < w.size(); i++) w[i] = {shape[i][0], pm::cos(shape[i][1]), pm::sin(shape[i][1])};
    return w;
  }();
  const double r = hypot(x + MIDDLE, y), c = r > 1e-9 ? (x + MIDDLE) / r : 1.0, s = r > 1e-9 ? y / r : 0.0;
  // the angle's multiples, from its cosine and sine by plain arithmetic: the same bits everywhere, as atan2 would not be
  double sum = 0.0, cn = c, sn = s;
  for (const Wave &wave : WAVES) {
    const double next = cn * c - sn * s;
    sn = sn * c + cn * s;
    cn = next;
    sum += wave.height * (cn * wave.c - sn * wave.s);
  }
  return sum * 0.5;
}

double inside(double x, double y, const double *) { return placeOf(x, y).r < 1.0; }
double stiffness(double x, double y, const double *own) {
  const auto v = readAs<Values>(own);
  const Place p = placeOf(x, y);
  const double stiff = stiffnessAt(v, p.r, hammered(p.x, p.y, v.spot, !p.top));
  return x > 0.0 ? stiff * v.bottom : stiff;
}
double isTop(double x, double, const double *) { return x < 0.0; }
double clamp(double x, double y, const double *own) { return placeOf(x, y).r < readAs<Values>(own).clamp; }
/** How far the top one is from the one it faces, where the rims first meet. They bow towards each other, 14 mm further apart at the
 * middle than at the rim; the tilt has the edges meet first on the side away from the player (x > 0 on the disc). */
double gap(double x, double y, const double *own) {
  const Place p = placeOf(x, y);
  if (!p.top) return 1e9;
  const double bow = 14.0 * std::pow(std::fmax(0.0, 1.0 - p.r), 1.5), tilt = readAs<Values>(own).tilt * (1.0 - p.x);
  return MM * std::fmax(0.0, bow + tilt + wavy(x, y) * std::pow(std::fmin(p.r, 1.0), 4.0));
}

// ---- its controls ----

struct Controls { double tension, damp, wash, hard; };
struct Params { double mu2, s0, s1, s2, vk, rk, hd, hr, stm, stk, stv, eh, er, es, sh, fk, fr, sc, ck, cv, cf, ax, al, af, ab; };

constexpr double RATIO = 31.0 / 64;
constexpr GridTune TUNE = {RATIO, 72, 8, {1.1139, 1.1053, 1.0885, 1.0759, 1.0457, 1.0427, 1.036, 1}};
/** With the bending corrected, which leaves a grid less to make up for. (By grid_tune.js too; the grid it was fitted on goes without.) */
constexpr GridTune CORRECTED = {RATIO, 72, 8, {1.0678, 1.0689, 1.0628, 1.0581, 1.0124, 1.014, 1.0108, 1}};
constexpr double COARSER = 127.5 * RATIO;   // (than that grid, however its radius is rounded)

/** How much thicker than the fitted hat's (1 at tension 0.4): 0.75 to 1.8 mm, 630 to 1530 g a cymbal. */
double thicker(const Controls &c) { return pm::pow(2.43, c.tension - 0.4); }
/** The top one's stiffness a step at 48 kHz. */
double muOf(const Controls &c, const Values &v, double R, const GridTune &tune = TUNE) {
  return v.stiff * thicker(c) * pm::pow(R / (R_UNIT / DISC), 2.0) * tune.at(R);
}
double correctedMu(const Controls &c, const Values &v, double R) { return R < COARSER ? muOf(c, v, R, CORRECTED) : 0; }

double steps(const double *in, double fs, double R) {   // (short enough for the stiffer of the two)
  const auto v = readAs<Values>(in + COUNT<Controls>);
  return plateSteps(muOf(readAs<Controls>(in), v, R) * std::fmax(1.0, v.bottom), fs);
}
double longSteps(const double *in, double fs, double R) {
  const auto v = readAs<Values>(in + COUNT<Controls>);
  return correctedSteps(correctedMu(readAs<Controls>(in), v, R), std::fmax(1.0, v.bottom), fs);
}
void params(const double *in, double fs, double K, double R, double *out) {
  const auto c = readAs<Controls>(in);
  const auto v = readAs<Values>(in + COUNT<Controls>);
  const double r = K * fs / 48000.0, dt = 1.0 / (fs * K);
  const double cells = R * DISC, h2 = pm::pow(cells / R_UNIT, 2.0), cell = RADIUS / cells;   // a cymbal's radius in cells; a cell's side, m
  const double mu = muEither(muOf(c, v, R) / r, correctedMu(c, v, R) / r), th = thicker(c), heat = TURN * v.heatHz;
  const Bending bending = bendingOf(v, c.wash, c.damp, r, h2, mu, heat);
  const double T60 = v.ring * pm::pow(1.0 - c.damp, 4.5) + 0.4 * c.damp;
  // the clutch's felts: a spring, and beside it one that lets go within the time sound takes to cross them, for their loss factor
  const double rk = pm::pow(TURN * v.seat * dt, 2.0) / th;
  // the stick, as the cymbal's
  const double stm = v.grams / RIGID * (3.141592653589793 / GRAMS) * pm::pow(cells + 1.09, 2.0) / th;
  const double stv = v.speed * 1000.0 * MM * dt;
  writeTo(out, Params{.mu2 = mu * mu, .s0 = 6.9 * dt / T60, .s1 = bending.s1, .s2 = bending.s2, .vk = bending.vk,
                      .rk = rk, .hd = bending.hd, .hr = 1.0 - pm::exp(-heat * dt),
                      .stm = stm, .stk = tipSpring(v, stm, stv, c.hard, dt), .stv = stv,
                      .eh = v.high, .er = RADIUS / 343 * fs, .es = v.strike,
                      .sh = pm::pow(2 * BRONZE * v.lift / RADIUS * dt, 2.0),
                      .fk = rk * (2.0 * v.late * (v.late + std::sqrt(1.0 + v.late * v.late))), .fr = pm::exp(-(TURN * v.seat * v.clamp) * dt),
                      .sc = 6.9 * dt / v.shut,
                      .ck = v.hard / (r * r * th), .cv = v.sticky / (r * th), .cf = 1.0 - pm::pow(1.0 - v.rub, 1.0 / r),
                      // the air: a cell's side and the rim's slit (m), a pascal's push, and what leaves at the rim as the cymbal's motion
                      .ax = cell, .al = v.slit, .af = dt * dt * (1000 * MM * AREA / (GRAMS / 1000)) / th, .ab = cell * dt * (1000 * MM / AREA)});
}

}  // namespace

Spec hihatSpec() {
  return {
      .id = "hihat",
      .params = {"mu2", "s0", "s1", "s2", "vk", "rk", "hd", "hr", "stm", "stk", "stv", "eh", "er", "es", "sh",
                 "fk", "fr", "sc", "ck", "cv", "cf", "ax", "al", "af", "ab"},
      .ramps = {"mu2"},
      .fingerDamp = 0.012,
      .fingerPush = 0.0018,   // (as on the cymbal)
      .pickup = int(PickupKind::velocity),
      // sets the closed hat about level with the ride (test/native/test_real.py, test_balance): a quarter of the cymbals', whose
      // microphones are further off
      .gain = 22000.0,
      .fields = {"dk", "top", "clamp", "gap"},
      .outlines = {{"default", inside, {stiffness, isTop, clamp, gap}, true}},
      // half the grid's side holds one cymbal: 128 is the 64 cells it was fitted on, which offline renders take
      .cpu = {72, 72 * RATIO},
      .gpu = {72, 72 * RATIO},
      .coarsest = 72,
      .fine = 128,
      .carries = {"lp", "bp", "hb", "wh", "dw", "fe"},
      .coupling = CouplingKind::stretch,
      .hit = {0.0163 * DISC, 0.024 * DISC, 0.25, 0.0, 1.0},
      .rod = RodTravel{.open = 6 * MM, .press = 1.51 * MM},
      .kernels = hihatKernels,
      .control = {{{"tension", 0.4}, {"damp", 0.0}, {"wash", 0.5}, {"hard", 1.0}}, steps, params, longSteps},
      .stick = true,
      .shell = true,
      .plate = DISC,
      .least = 3,
      .physics = physics(),
  };
}

}  // namespace resonant
