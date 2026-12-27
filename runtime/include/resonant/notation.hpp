// The music notation (docs/notation.md): a plain text that says what each piece plays, bar by bar and beat by beat, and
// how many milliseconds off the beat. A score (resonant/score.hpp) is what it plays as. Mistakes throw
// std::invalid_argument, saying on which line, what is wrong and what would be right.
#pragma once
#include <string>
#include <string_view>

#include "resonant/json.hpp"

namespace resonant {

/** Whether a text is in the notation (its first word, past comments, is "resonant"), not a JSON score. */
bool isNotation(std::string_view text);
/** As a score: its kit, master and seed, its events in time order (s), and when its last bar ends ("seconds" is that and 2 more). */
Json notationScore(std::string_view text);
/** The same music in its one standard spelling. Writing that again changes nothing, and it plays the same events. */
std::string standardNotation(std::string_view text);
/** A score from a text: in the notation, or JSON. */
inline Json scoreFrom(std::string_view text) { return isNotation(text) ? notationScore(text) : Json::parse(text); }

}  // namespace resonant
