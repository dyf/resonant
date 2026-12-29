// An instrument's physical values by name (a drum's heads, a cymbal's metal, a string's tension): what a piece's `physics`
// setting may give in place of what its controls make of them (docs/headless.md), for fitting an instrument to a
// recording (docs/fitting.md) and for instruments the controls don't reach.
#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "resonant/instruments.hpp"

namespace resonant {

/** One of them: its unit, the least and most the engine takes (far wider than real instruments), what it is. */
struct PhysicsField {
  std::string_view id, unit;
  double min, max;
  std::string_view about;
  std::size_t count;   // how many numbers it is
};
/** An instrument's, in order (none: it has no physical values to give). */
const std::vector<PhysicsField> &physicsFields(const InstrumentDef &def);
const PhysicsField *physicsField(const InstrumentDef &def, std::string_view id);
inline bool hasPhysics(const InstrumentDef &def) { return !physicsFields(def).empty(); }

/** The setting each number is kept under: "physics.fB", "physics.mount.1". */
std::string physicsKey(const PhysicsField &f, std::size_t i);

/** A piece's physical values kept, each number under its own name. */
void putPhysics(const InstrumentDef &def, Settings &s, const Json &values);

/** Each field's numbers with these settings, as physicsFields has them (empty: this one hasn't it, a drum without wires say). */
std::vector<std::vector<double>> physicsNow(const InstrumentDef &def, const Settings &ui);

/** A drum's values as the engine takes them: the model's, the beater's (or stick's) contact, a full stroke's speed (m/s). */
struct DrumPhysics {
  DrumParams P;
  Beater beater;
  double speed;
};
/** What the settings make of a drum: its controls' values, then its `physics` over them. */
DrumPhysics drumPhysics(std::string_view inst, const Settings &ui);

/** The same of a bass or guitar (its hands: stringHand; its action and pickups' blend: stringTablesFor). */
struct StringPhysics {
  StringParams P;
};
StringPhysics stringPhysics(std::string_view inst, const Settings &ui);
/** The same of the piano. */
PianoParams pianoPhysics(std::string_view inst, const Settings &ui);

}  // namespace resonant
