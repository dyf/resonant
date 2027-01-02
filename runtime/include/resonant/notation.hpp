// The music notation (docs/notation.md): a plain text that says what each piece plays, bar by bar and beat by beat, and
// how many milliseconds off the beat. A score (resonant/score.hpp) is what it plays as. Mistakes throw
// std::invalid_argument, saying on which line, what is wrong and what would be right.
#pragma once
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "resonant/json.hpp"

namespace resonant {

/** Whether a text is in the notation (its first word, past comments, is "resonant"), not a JSON score. */
bool isNotation(std::string_view text);
/** As a score: its kit, master, room and seed, its events in time order (s), and when its last bar ends ("seconds" is that and 2 more).
 * notes: what a text in an older version says that is left out, a sentence each. */
Json notationScore(std::string_view text, std::vector<std::string> *notes = nullptr);
/** The same music in its one standard spelling. Writing that again changes nothing, and it plays the same events. */
std::string standardNotation(std::string_view text, std::vector<std::string> *notes = nullptr);
/** A score's events (seconds) written in bars, in the standard spelling: every thing on the coarsest steps that explain when
 * it is played, and the rest as ms. bars: { start, bars: [{ beats, unit, tempo }] }, long enough for all of it. */
struct Written {
  std::string text;
  std::map<std::string, int> leftOut;   // what the notation can't say, and how often
  double cost = 0;                      // how unlikely the times are in these bars (nats): less is a better fit
  double off = 0;                       // how far off the steps they are (ms), about
};
Written writeNotation(const Json &score, const Json &bars);
/** A score from a text: in the notation, or JSON. */
inline Json scoreFrom(std::string_view text, std::vector<std::string> *notes = nullptr) {
  return isNotation(text) ? notationScore(text, notes) : Json::parse(text);
}

}  // namespace resonant
