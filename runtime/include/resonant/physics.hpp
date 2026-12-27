// A drum's physical values by name (the kick, the toms, the snare): what a piece's `physics` setting may give in place
// of what its controls make of them (docs/headless.md), for fitting a drum to a recording (docs/fitting.md) and for
// drums the controls don't reach.
#pragma once
#include <span>
#include <string_view>
#include <vector>

#include "resonant/instruments.hpp"

namespace resonant {

/** A drum's values as the engine takes them: the model's, the beater's (or stick's) contact, a full stroke's speed (m/s). */
struct DrumPhysics {
  KickParams P;
  Beater beater;
  double speed;
};

/** One of them: its unit, the least and most the engine takes (far wider than real drums), what it is. */
struct PhysicsField {
  std::string_view id, unit;
  double min, max;
  std::string_view about;
  std::span<double> (*at)(DrumPhysics &);   // its number, or numbers (none: this drum hasn't it)
  std::size_t count;                        // how many numbers it is
};
const std::vector<PhysicsField> &physicsFields();
const PhysicsField *physicsField(std::string_view id);

/** Whether an instrument's physical values can be given (the two-head drums). */
inline bool hasPhysics(const InstrumentDef &def) { return def.kind == "kick"; }

/** The setting each number is kept under: "physics.fB", "physics.mount.1". */
std::string physicsKey(const PhysicsField &f, std::size_t i);

/** What the settings make of a drum: its controls' values, then its `physics` over them. */
DrumPhysics drumPhysics(std::string_view inst, const Settings &ui);

}  // namespace resonant
