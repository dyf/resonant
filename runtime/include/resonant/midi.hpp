// MIDI files as scores (docs/native.md, step 10): a Standard MIDI File's notes, controllers and pitch wheel turned
// into a score's gestures (docs/headless.md) the way the page turns live MIDI into them (src/app/midi.js, with the
// kit's map: src/core/kit.js midiMap). Channel 10 plays the drums by the General MIDI drum map; the guitar takes
// channel 2's notes and the bass every other channel's; the foot controller (4) moves the hi-hat's pedal.
#pragma once
#include <cstdint>
#include <span>

#include "resonant/json.hpp"

namespace resonant {

/** Whether these bytes start like a MIDI file ("MThd"). */
bool isMidi(std::span<const std::uint8_t> bytes);

/**
 * A score from a MIDI file's bytes: { kit: { piece: {} } for every piece it plays, events: [...] } in time order
 * (ties: the file's order), times in seconds by its tempo map. Notes no piece plays, and those no
 * string of its piece has, are left out (leftOut: how many). Throws std::invalid_argument on a file it cannot read.
 * bars: the file's own, to its last event, by its time signatures and tempos: [{ t, beats, unit }], and one more { t }
 * for when the last ends (none, in an SMPTE file).
 */
Json midiScore(std::span<const std::uint8_t> bytes, unsigned *leftOut = nullptr, Json *bars = nullptr);

}  // namespace resonant
