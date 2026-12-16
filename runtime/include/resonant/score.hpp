// Checking a score before it plays (docs/headless.md): the engine plays what it understands and passes over the rest,
// as a live instrument must, so a misspelled field or a pitch no string has would only be silence. Whoever takes a
// score from outside (resonant-render, the Python module) checks it here first. Each function throws
// std::invalid_argument, saying what is wrong and what would be right.
#pragma once
#include <string>

#include "resonant/json.hpp"

namespace resonant {

/** A whole score: its own fields, the master's, each piece's settings, each event (named by its number and time). */
void checkScore(const Json &score);
/** One event: a gesture its piece takes, with that gesture's fields, or a set. */
void checkEvent(const Json &event);
/** A piece's settings, as the score's kit has them. */
void checkSettings(const std::string &piece, const Json &settings);

/** Patterns as timed events, in time order, and when the last section ends (s). tempo: beats a minute (none: 120). */
struct PatternEvents {
  Json::Array events;
  double seconds = 0;
};
PatternEvents patternEvents(const Json &patterns, const Json *tempo);
/** A score checked (checkScore), its patterns and tempo turned into events: what Offline plays. */
Json expandScore(const Json &score);

}  // namespace resonant
