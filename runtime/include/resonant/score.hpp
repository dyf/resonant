// Checking a score before it plays (docs/headless.md): the engine plays what it understands and passes over the rest,
// as a live instrument must, so a misspelled field or a pitch no string has would only be silence. Whoever takes a
// score from outside (resonant-render, the Python module) checks it here first. Each function throws
// std::invalid_argument, saying what is wrong and what would be right.
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "resonant/json.hpp"

namespace resonant {

/** A whole score: its own fields, the master's, each piece's settings, each event (named by its number and time). */
void checkScore(const Json &score);
/** One event: a gesture its piece takes, with that gesture's fields, or a set. */
void checkEvent(const Json &event);
/** A piece's settings, as the score's kit has them. */
void checkSettings(const std::string &piece, const Json &settings);

/** A note's name ("E1", "F#2", "Bb1") as its MIDI number, C4 = 60; -1: not one. */
int noteNumber(std::string_view name);
/** A chord as it is written: its name ("Em"), or its frets from the lowest string ("x-x-7-9-10-x"; x: not played).
 * where: what a mistake's message begins with. */
std::vector<std::optional<int>> chordFrets(const std::string &where, const struct StringsDef &def, std::string_view word);

/** Patterns as timed events, in time order, and when the last section ends (s). tempo: beats a minute (none: 120);
 * feel: how far from the grid a person plays them, 0 to 1 (none: 0), and seed which way; start: when they begin (s). */
struct PatternEvents {
  Json::Array events;
  double seconds = 0;
};
PatternEvents patternEvents(const Json &patterns, const Json *tempo, const Json *feel = nullptr, std::uint32_t seed = 1,
                            double start = 0);
/** A score checked (checkScore), its patterns, tempo and feel turned into events: what Offline plays. seed: the
 * feel's, if not the score's own. */
Json expandScore(const Json &score, std::optional<std::uint32_t> seed = std::nullopt);

}  // namespace resonant
