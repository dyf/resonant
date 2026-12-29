// What the cymbals (cymbal_spec.cpp) and the hi-hat's two (hihat_spec.cpp) share: a dished, hammered bronze plate and the wooden
// stick that strikes it. Its physical values were fitted to recorded strokes; here is what they are per step and per cell.
#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "instrument_specs.hpp"
#include "plate_steps.hpp"
#include "resonant/pmath.hpp"

namespace resonant {

/** A plate's physical values, and the stick's and the microphone's (metalRows says what each is). */
struct Metal {
  double stiff, stretch, bell, shoulder, rim, uneven, spot, ring, metal, air, lift, seat, heat, heatHz, speed, touch, high, strike;
};

/** A physical value as a score names it (PhysicsValue), and which member of an instrument's struct of them it is. */
template <class Values>
struct Row {
  const char *id, *unit;
  double min, max;
  const char *about;
  double Values::*value;
};
/** Metal's rows, of an instrument whose values have them too. */
template <class Values>
std::vector<Row<Values>> metalRows() {
  return {
      {"stiff", "", 0.2, 6, "how stiff it is, over a plain plate of its thickness", &Metal::stiff},
      {"stretch", "", 0, 2e4, "how much its metal stretches as it bends, which spreads the energy up into the wash", &Metal::stretch},
      {"bell", "radii", 0.02, 0.6, "the radius of the bell", &Metal::bell},
      {"shoulder", "share", 0.02, 1, "how stiff it is just outside the bell, of the stiffness there", &Metal::shoulder},
      {"rim", "share", 0.02, 1, "how stiff it is at the rim, the same", &Metal::rim},
      {"uneven", "", 0, 0.6, "how much the hammering varies its thickness", &Metal::uneven},
      {"spot", "radii", 0.03, 0.5, "how wide the hammered spots are", &Metal::spot},
      {"ring", "s", 0.05, 200, "how long its lowest tones ring, 60 dB down", &Metal::ring},
      {"metal", "", 0, 0.01, "the losses that grow with the pitch", &Metal::metal},
      {"air", "", 0, 0.01, "the losses that grow as the pitch squared", &Metal::air},
      {"lift", "radii", 0, 0.2, "how high it is dished", &Metal::lift},
      {"seat", "Hz", 0, 5000, "its middle on its felts: how fast a piece of it alone would swing there", &Metal::seat},
      {"heat", "dB/s", 0, 200, "what the bronze loses as heat flows between its two faces", &Metal::heat},
      {"heatHz", "Hz", 50, 2e4, "where that levels off", &Metal::heatHz},
      {"speed", "m/s", 0.1, 60, "the tip of the stick in a full stroke (velocity 1)", &Metal::speed},
      {"touch", "ms", 0.05, 10, "how long a wood tip stays on the metal", &Metal::touch},
      {"high", "radii", 0.3, 30, "how high over the plate the microphone is", &Metal::high},
      {"strike", "radii", 0, 1.2, "how far out the stick is as the microphone hears it (a gesture says where its stroke lands)", &Metal::strike},
  };
}
/** Spec::physics from the rows and what each shape has. */
template <class Values>
std::vector<PhysicsValue> physicsOf(const std::vector<Row<Values>> &rows, const std::vector<Values> &shapes) {
  if (rows.size() != COUNT<Values>) throw std::logic_error("a physical value without a row");
  std::vector<PhysicsValue> out;
  for (const Row<Values> &row : rows) {
    PhysicsValue p{row.id, row.unit, row.min, row.max, row.about, {}};
    for (const Values &shape : shapes) {
      const double v = shape.*row.value;
      if (&(shape.*row.value) != reinterpret_cast<const double *>(&shape) + out.size()) throw std::logic_error(p.id + ": not in its struct's order");
      if (!(v >= p.min && v <= p.max)) throw std::logic_error(p.id + ": " + std::to_string(v) + " is out of its range");
      p.value.push_back(v);
    }
    out.push_back(std::move(p));
  }
  return out;
}

/** How much thicker the hammering leaves a plate at (x, y), in radii, its spots `width` radii wide: about 1 rms over the disc
 * (hammered.cpp). another: of another plate of the same make, its thick places elsewhere. */
double hammered(double x, double y, double width, bool another = false);

/** How stiff a plate is r radii from its middle, over its bell: 0 on the ring outside its free rim. thicker: hammered's. */
inline double stiffnessAt(const Metal &m, double r, double thicker) {
  if (r >= 1.0) return 0.0;
  const double profile = r >= m.bell ? m.shoulder + (m.rim - m.shoulder) * (r - m.bell) / (1.0 - m.bell) : 1.0;
  return std::fmin(1.0, profile * std::exp(3.0 * m.uneven * std::fmax(-2.0, std::fmin(2.0, thicker))));
}

/**
 * Every grid plays the plate that was fitted: a coarser one has bigger cells, so its stiffness a step goes as the square of the
 * plate's radius in cells, and it keeps the plate's tones, losing only those above its finest wave. What a coarse grid still puts
 * them off by, a factor on the stiffness makes up for, found for a few grids (test/reference/grid_tune.js: the median of the lowest
 * 16 tones' ratios) and in a straight line between them.
 */
struct GridTune {
  double ratio;                  // a grid's R over its cells across
  int first, apart;              // the grids: cells across the first, and from one to the next
  std::array<double, 8> factor;  // (the last is the grid it was fitted on: 1)
  double at(double R) const {
    const auto radius = [&](std::size_t i) { return (first + double(i) * apart) * ratio; };
    const std::size_t last = factor.size() - 1;
    if (R <= radius(0)) return factor[0];
    if (R >= radius(last)) return factor[last];
    std::size_t i = 0;
    while (R > radius(i + 1)) i++;
    return factor[i] + (factor[i + 1] - factor[i]) * (R - radius(i)) / (radius(i + 1) - radius(i));
  }
};

constexpr double R_UNIT = 37.1;       // the plate's radius in cells that the fitted values are per cell of
constexpr double BRONZE = 3600;       // m/s: how fast sound runs in it
constexpr double RIGID = 5.2078;      // the stick's weight over what its tip feels of it when it moves as a whole (plate_step.hpp)

/** The fewest steps a sample that keep the scheme stable. mu: the stiffness a step at 48 kHz (PLAIN_MOST). */
inline double plateSteps(double mu, double fs) { return std::fmax(2.0, std::ceil(mu * 48000.0 / fs / PLAIN_MOST - 1e-9)); }
/** The same with the bending corrected for the grid and the step (plate_step.hpp, Corrected), mu the stiffness that takes (0: this grid
 * goes without), over: how much stiffer than that the stiffest plate is. 0: the plain one's few will do. */
inline double correctedSteps(double mu, double over, double fs) {
  if (mu <= 0) return 0.0;
  const double each = mu * 48000.0 / fs, steps = std::ceil(each * over / CORRECTED_MOST - 1e-9);
  return each / steps > PLAIN_MOST ? steps : 0.0;
}

/** The stiffness a step, of the plain bending's and the corrected one's: a step too long for the plain one is the corrected's. */
inline double muEither(double plain, double corrected) { return corrected > PLAIN_MOST ? corrected : plain; }

/** What bending costs: by the pitch, by its square, and as heat; and how strongly the metal stretches. */
struct Bending { double s1, s2, hd, vk; };
/** r: steps per 48 kHz sample, so that tones and decays stay as they are at any rate; h2: a cell's side squared, over R_UNIT's;
 * mu: the stiffness a step; heat: heatHz as an angle. */
inline Bending bendingOf(const Metal &m, double wash, double damp, double r, double h2, double mu, double heat) {
  return {.s1 = (m.metal + 2e-5 * damp) * 4.0 / r * h2,
          .s2 = m.air * 4.0 / r * h2 * h2,
          .hd = 2.0 * m.heat / 8.686 / heat * mu * mu,
          .vk = m.stretch * pm::pow(2.0 * wash, 2.0) / (r * r) * h2 * h2};
}

/** The spring between the stick's tip and the metal, which lets a full stroke's tip go after `touch` ms (a felt one's after twelve
 * times that). mass: the tip's share of the stick's weight over a cell of the plate's; speed: its own, a step. */
inline double tipSpring(const Metal &m, double mass, double speed, double hard, double dt) {
  const double w = 3141.59265358979 * dt / (m.touch * pm::pow(12.0, 1.0 - hard));
  return mass * w * w / pm::pow(speed / w, 0.5);
}

}  // namespace resonant
