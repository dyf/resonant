// A score's patterns (docs/headless.md) as its timed events: a drum's is a character a step ("X--x"), a string
// instrument's a word a step ("E1 - . (Em)"). Mistakes are errors, as in score.cpp.
#include <algorithm>
#include <cmath>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "resonant/instruments.hpp"
#include "resonant/score.hpp"

namespace resonant {
namespace {

[[noreturn]] void bad(const std::string &why) { throw std::invalid_argument(why); }
std::string shown(double v) {
  char s[32];
  std::snprintf(s, sizeof s, "%g", v);
  return s;
}
std::string inQuotes(std::string_view s) { return "'" + std::string(s) + "'"; }

/** What a step does: nothing (a drum: no stroke; a string: what rings is let go), hold, or play. */
struct Step {
  enum Kind { REST, HOLD, PLAY } kind = REST;
  double vel = 0;
  int pitch = -1;        // a note
  bool mute = false;     // a scratch, on the chord's strings
  std::vector<std::optional<int>> chord = {};   // or a chord: frets, one a string from the lowest (nothing: not played)
};

std::vector<Step> strokes(const std::string &piece, const std::string &text) {
  std::vector<Step> out;
  for (const char c : text) {
    if (c == ' ' || c == '|') continue;
    Step s;
    if (c == 'x') s = {Step::PLAY, 0.7};
    else if (c == 'X') s = {Step::PLAY, 1};
    else if (c == 'g') s = {Step::PLAY, 0.3};
    else if (c >= '1' && c <= '9') s = {Step::PLAY, (c - '0') / 10.0};
    else if (c != '-' && c != '.')
      bad(piece + "'s pattern, step " + std::to_string(out.size() + 1) + ", is " + inQuotes(std::string(1, c)) +
          ": a step is x (a stroke), X (an accent), g (a ghost note), 1 to 9 (a velocity, tenths) or - (none)");
    out.push_back(s);
  }
  return out;
}

/** A note's name ("E1", "F#2", "Bb1") as its MIDI number, C4 = 60; -1: not one. */
int noteNumber(std::string_view s) {
  static constexpr int OF[7] = {9, 11, 0, 2, 4, 5, 7};   // A to G
  if (s.size() < 2) return -1;
  const char c = s[0] >= 'a' ? char(s[0] - 32) : s[0];
  if (c < 'A' || c > 'G') return -1;
  int n = OF[c - 'A'];
  std::size_t i = 1;
  if (s[i] == '#') n++, i++;
  else if (s[i] == 'b') n--, i++;
  if (i + 1 != s.size() || s[i] < '0' || s[i] > '9') return -1;
  return n + 12 * (s[i] - '0' + 1);
}

/** A chord in a pattern: its name ("Em"), or its frets from the lowest string ("x-x-7-9-10-x"; x: not played). */
std::vector<std::optional<int>> chordFrets(const std::string &where, const StringsDef &def, std::string_view word) {
  const std::size_t count = def.open.size();
  if (word.find('-') == std::string_view::npos) {
    const auto it = chords().find(word);
    if (it == chords().end()) {
      std::string all;
      for (const auto &[name, c] : chords()) all += (all.empty() ? "" : ", ") + name;
      bad(where + "no such chord; there are " + all + ", or write its frets, one a string from the lowest (x: not played)");
    }
    if (it->second.size() != count) bad(where + "the named chords are the guitar's");
    return {it->second.begin(), it->second.end()};
  }
  std::vector<std::optional<int>> out;
  for (std::size_t i = 0; i <= word.size();) {
    const std::size_t j = std::min(word.find('-', i), word.size());
    const std::string_view f = word.substr(i, j - i);
    i = j + 1;
    if (f == "x") {
      out.emplace_back();
      continue;
    }
    int fret = -1;
    const auto [end, err] = std::from_chars(f.data(), f.data() + f.size(), fret);
    if (err != std::errc{} || end != f.data() + f.size() || fret < 0 || fret > def.P->frets)
      bad(where + "a fret is 0 (open) to " + shown(def.P->frets) + ", or x (not played), not " + inQuotes(f));
    out.emplace_back(fret);
  }
  if (out.size() != count) bad(where + "that is " + std::to_string(out.size()) + " strings, and it has " + std::to_string(count));
  if (std::none_of(out.begin(), out.end(), [](const auto &f) { return f.has_value(); })) bad(where + "that plays no string");
  return out;
}

std::vector<Step> notes(const std::string &piece, const InstrumentDef &def, const std::string &text) {
  std::vector<Step> out;
  bool ringing = false;
  for (std::size_t i = 0; i < text.size();) {
    if (text[i] == ' ' || text[i] == '|') {
      i++;
      continue;
    }
    std::size_t j = text.find_first_of(" |", i);
    if (j == std::string::npos) j = text.size();
    std::string_view word(text.data() + i, j - i);
    i = j;
    const std::string where = piece + "'s pattern, step " + std::to_string(out.size() + 1) + ", is " + inQuotes(word) + ": ";
    Step s;
    if (word == "-") {
      if (!ringing) bad(where + "that holds a note on, but none is ringing (a rest is .)");
      s.kind = Step::HOLD;
    } else if (word != ".") {
      s = {Step::PLAY, 0.8};
      if (word.ends_with("!")) {
        s.vel = 1;
        word.remove_suffix(1);
      }
      if (word == "x") {
        s.mute = true;
        s.vel -= 0.15;
      } else if (word.size() > 2 && word.front() == '(' && word.back() == ')') {
        s.chord = chordFrets(where, stringsDef(def.id), word.substr(1, word.size() - 2));
      } else {
        s.pitch = noteNumber(word);
        if (s.pitch < 0)
          bad(where + "a step is a note (E1, F#2), a chord ((Em)) or a scratch (x), each with ! (an accent), - (hold it) or . (a rest)");
        if (!placeNote(def.id, s.pitch)) {
          const StringsDef &d = stringsDef(def.id);
          bad(where + "the " + piece + " plays notes " + std::to_string(d.open.front()) + " to " +
              std::to_string(d.open.back() + d.P->frets) + " (this is " + std::to_string(s.pitch) + ")");
        }
      }
    }
    ringing = s.kind != Step::REST && !s.mute;
    out.push_back(s);
  }
  // a scratch is on the strings of the chord or note before it (the first ones': after)
  const std::vector<std::optional<int>> none(stringsDef(def.id).open.size());
  std::vector<std::optional<int>> hand = none;
  const auto held = [&](const Step &s) {
    if (s.kind != Step::PLAY || s.mute) return;
    hand = s.chord;
    if (!hand.empty()) return;
    const auto at = placeNote(def.id, s.pitch);
    hand = none;
    hand[at->s] = at->fret;
  };
  for (auto s = out.rbegin(); s != out.rend(); ++s) held(*s);
  for (std::size_t i = 0; i < out.size(); i++) {
    held(out[i]);
    if (!out[i].mute) continue;
    if (hand == none) bad(piece + "'s pattern, step " + std::to_string(i + 1) + ", is a scratch (x), on the strings of a chord or note, and the pattern has none");
    out[i].chord = hand;
  }
  return out;
}

/** How a person plays a pattern: not exactly on the grid, nor every stroke as hard. Everything here is a function of
 * the time on the grid, the piece and the seed, so it doesn't depend on what else plays or in what order it is asked. */
struct Human {
  std::uint32_t seed = 1;

  /** Four uniform numbers added up, scaled: near enough a normal one (SD 1, never past 3.5), the same everywhere. */
  double normal(std::uint64_t of, std::string_view who) const {
    std::uint64_t h = 14695981039346656037ull ^ seed;   // FNV-1a over the name, then splitmix64
    for (const char c : who) h = (h ^ std::uint8_t(c)) * 1099511628211ull;
    h ^= of * 0x9E3779B97F4A7C15ull;
    double sum = 0;
    for (int i = 0; i < 4; i++) {
      std::uint64_t z = (h += 0x9E3779B97F4A7C15ull);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      sum += double((z ^ (z >> 31)) >> 11) / 9007199254740992.0;
    }
    return (sum - 2) * 1.7320508075688772;
  }
  static std::uint64_t at(double t) { return std::uint64_t(std::llround(t * 1e6)); }

  /** The band's common time, wandering slowly (s, SD about 0.008): they listen to each other, so it moves them all. */
  double drift(double t) const {
    double d = 0;
    for (const int period : {1, 2, 4, 8}) {   // as much at each time scale, as people's timing wanders
      const double x = t / period, i = std::floor(x), f = x - i, w = f * f * (3 - 2 * f);
      const std::string who = "drift " + std::to_string(period);
      d += normal(std::uint64_t(i), who) * (1 - w) + normal(std::uint64_t(i) + 1, who) * w;
    }
    return 0.0047 * d;
  }
  /** How late (early: negative) a piece plays what the grid has at t (s), at feel 1: the band's drift and its own miss. */
  double late(double t, const std::string &piece) const { return drift(t) + 0.010 * normal(at(t), piece); }
  /** What a stroke's velocity is multiplied by, at feel 1: harder on the beat than between, and no two the same. */
  double strength(double t, const std::string &piece, bool onBeat) const {
    return 1 + (onBeat ? 0.08 : -0.08) + 0.13 * normal(at(t), piece + " strength");
  }
};

double option(const Json &v, const char *name, double lo, double hi, bool whole) {
  if (!v.isNumber() || !(v.number() >= lo && v.number() <= hi) || (whole && v.number() != std::floor(v.number())))
    bad(std::string(name) + " must be a " + (whole ? "whole number" : "number") + " from " + shown(lo) + " to " + shown(hi) + ", not " + v.dump());
  return v.number();
}

void section(const Json &given, double tempo, double feel, const Human &human, PatternEvents &out) {
  double steps = 4, swing = 0, repeat = 1;
  const Json *play = &given;
  if (given.get("play")) {
    play = given.get("play");
    for (const auto &[k, v] : given.object()) {
      if (k == "play") continue;
      if (k == "tempo") tempo = option(v, "tempo", 10, 1000, false);
      else if (k == "steps") steps = option(v, "steps (a beat)", 1, 64, true);
      else if (k == "swing") swing = option(v, "swing", 0, 1, false);
      else if (k == "feel") feel = option(v, "feel", 0, 1, false);
      else if (k == "repeat") repeat = option(v, "repeat", 1, 10000, true);
      else bad("there is no " + inQuotes(k) + ": a section takes play, steps, repeat, swing, feel and tempo");
    }
  }
  if (!play->isObject() || play->object().empty()) bad("the patterns must be an object ({\"snare\": \"----X---\"}), not " + play->dump());

  struct Part {
    const std::string *piece;
    bool strings;
    std::vector<Step> steps;
  };
  std::vector<Part> parts;
  for (const auto &[id, v] : play->object()) {
    checkSettings(id, Json(Json::Object{}));   // a piece of the kit
    if (!v.isString()) bad(id + "'s pattern must be text, not " + v.dump());
    const InstrumentDef &def = *instrument(piece(id)->inst);
    const bool strings = def.kind == "strings";
    parts.push_back({&id, strings, strings ? notes(id, def, v.string()) : strokes(id, v.string())});
    if (parts.back().steps.empty()) bad(id + "'s pattern has no steps");
  }
  const Part &longest = *std::max_element(parts.begin(), parts.end(), [](const Part &a, const Part &b) { return a.steps.size() < b.steps.size(); });
  const std::size_t L = longest.steps.size();
  for (const Part &p : parts)
    if (L % p.steps.size())
      bad(*p.piece + "'s pattern has " + std::to_string(p.steps.size()) + " steps and " + *longest.piece + "'s " + std::to_string(L) +
          ": a shorter one repeats, so it must fit a whole number of times");

  const double step = 60 / tempo / steps, start = out.seconds;
  const std::size_t total = L * std::size_t(repeat);
  // swing: every second step comes late, at 1 by a third of a step (a pair of steps as a triplet's long and short)
  const auto at = [&](std::size_t i) { return start + (double(i) + (i % 2 ? swing / 3 : 0)) * step; };
  const double end = start + double(total) * step;
  for (const Part &p : parts) {
    // As a person plays it. Steps stay in order (a swung pair's short one is two thirds of a step). The section's first
    // is never early and its last note's end never late, so one section's notes are over before the next one's begin.
    const auto played = [&](std::size_t i) {
      const double t = at(i);
      if (feel == 0) return t;
      const double late = std::clamp(feel * human.late(t, *p.piece), -0.3 * step, 0.3 * step);
      return t + (i ? late : std::max(0.0, late));
    };
    const auto velocity = [&](std::size_t i, double vel) {
      if (feel == 0 || vel == 0) return vel;
      const double k = human.strength(at(i), *p.piece, i % std::size_t(steps) == 0);
      return std::clamp(vel * (1 + feel * (k - 1)), 0.05, 1.0);
    };
    const Step *ringing = nullptr;
    const auto event = [&](double t, Json::Object fields) {
      Json::Object e{{"t", t}, {"piece", *p.piece}};
      for (auto &f : fields) e.push_back(std::move(f));
      out.events.push_back(Json(std::move(e)));
    };
    const auto letGo = [&](double t) {
      if (!ringing) return;
      if (!ringing->chord.empty()) event(t, {{"gesture", std::string("chord")}, {"on", false}});
      else event(t, {{"gesture", std::string("note")}, {"on", false}, {"pitch", double(ringing->pitch)}});
      ringing = nullptr;
    };
    for (std::size_t i = 0; i < total; i++) {
      const Step &s = p.steps[i % p.steps.size()];
      if (!p.strings) {
        if (s.kind == Step::PLAY) event(played(i), {{"gesture", std::string("strike")}, {"vel", velocity(i, s.vel)}});
        continue;
      }
      if (s.kind == Step::HOLD) continue;
      const double t = played(i);
      letGo(t);
      if (s.kind != Step::PLAY) continue;
      if (!s.chord.empty()) {
        Json::Array frets;
        for (const auto &f : s.chord) frets.push_back(f ? Json(double(*f)) : Json());
        // the hand swings down on the beat and up between, whether or not it plays
        Json::Object e{{"gesture", std::string("chord")}, {"on", true}, {"frets", Json(std::move(frets))}, {"vel", velocity(i, s.vel)}};
        if (i % std::size_t(steps) % 2) e.emplace_back("up", true);
        if (s.mute) e.emplace_back("mute", true);
        event(t, std::move(e));
      } else {
        event(t, {{"gesture", std::string("note")}, {"on", true}, {"pitch", double(s.pitch)}, {"vel", velocity(i, s.vel)}});
      }
      ringing = s.mute ? nullptr : &s;
    }
    letGo(feel == 0 ? end : end + std::clamp(feel * human.late(end, *p.piece), -0.3 * step, 0.0));
  }
  out.seconds = end;
}

}  // namespace

PatternEvents patternEvents(const Json &patterns, const Json *tempo, const Json *feel, std::uint32_t seed, double start) {
  PatternEvents out;
  out.seconds = start;
  const Human human{seed};
  const double loose = feel ? option(*feel, "feel", 0, 1, false) : 0;
  const double bpm = tempo ? option(*tempo, "tempo", 10, 1000, false) : 120;
  if (!patterns.isArray()) {
    if (!patterns.isObject()) bad("patterns must be an object ({\"snare\": \"----X---\"}) or a list of sections, not " + patterns.dump());
    section(patterns, bpm, loose, human, out);
  } else {
    for (std::size_t i = 0; i < patterns.array().size(); i++) {
      try {
        section(patterns.array()[i], bpm, loose, human, out);
      } catch (const std::invalid_argument &why) {
        bad("patterns, section " + std::to_string(i + 1) + ": " + why.what());
      }
    }
  }
  std::stable_sort(out.events.begin(), out.events.end(), [](const Json &a, const Json &b) { return *a.num("t") < *b.num("t"); });
  return out;
}

Json expandScore(const Json &score, std::optional<std::uint32_t> seed) {
  checkScore(score);
  const Json *patterns = score.get("patterns");
  if (!patterns) return score;
  Json::Array events;
  if (const Json *e = score.get("events")) events = e->array();
  PatternEvents p = patternEvents(*patterns, score.get("tempo"), score.get("feel"),
                                  seed ? *seed : std::uint32_t(long(score.num("seed").value_or(1))));
  for (Json &e : p.events) events.push_back(std::move(e));
  Json::Object out;
  for (const auto &kv : score.object())
    if (kv.first != "patterns" && kv.first != "tempo" && kv.first != "feel" && kv.first != "events") out.push_back(kv);
  out.emplace_back("events", Json(std::move(events)));
  return Json(std::move(out));
}

}  // namespace resonant
