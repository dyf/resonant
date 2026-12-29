// The voices that simulate on the CPU: a private header of the runtime's, for session.cpp.
#pragma once
#include <memory>
#include <optional>
#include <string>

#include "resonant/physics.hpp"
#include "resonant/session.hpp"

namespace resonant {

/** A two-head drum by its settings, its head shapes as high as its detail reaches (kHz; 0: it has no such setting). */
struct DrumAsked {
  DrumPhysics drum;
  unsigned detail = 0;
  double fmax;   // of the shapes the page draws
};
DrumAsked drumAsked(const InstrumentDef &def, const Settings &ui, std::optional<unsigned> chosen, bool offline);

/** A voice on the CPU for an instrument of any kind. */
std::unique_ptr<Voice> cpuVoice(std::string id, const InstrumentDef &def, Session &session);

}  // namespace resonant
