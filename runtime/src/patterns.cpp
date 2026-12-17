// A score's patterns (docs/headless.md) as its timed events: a drum's is a character a step ("X--x"), a string
// instrument's a word a step ("E1 - . (Em)"). Mistakes are errors, as in score.cpp.
#include <algorithm>
#include <cmath>
#include <cstdio>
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
  const Chord *chord = nullptr;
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
      if (word.size() > 2 && word.front() == '(' && word.back() == ')') {
        const auto it = chords().find(word.substr(1, word.size() - 2));
        if (it == chords().end()) {
          std::string all;
          for (const auto &[name, c] : chords()) all += (all.empty() ? "" : ", ") + name;
          bad(where + "no such chord; there are " + all);
        }
        if (it->second.size() != stringsDef(def.id).open.size()) bad(where + "the chords are the guitar's");
        s.chord = &it->second;
      } else {
        s.pitch = noteNumber(word);
        if (s.pitch < 0)
          bad(where + "a step is a note (E1, F#2), a chord ((Em)), either with ! (an accent), - (hold it) or . (a rest)");
        if (!placeNote(def.id, s.pitch)) {
          const StringsDef &d = stringsDef(def.id);
          bad(where + "the " + piece + " plays notes " + std::to_string(d.open.front()) + " to " +
              std::to_string(d.open.back() + d.P->frets) + " (this is " + std::to_string(s.pitch) + ")");
        }
      }
    }
    ringing = s.kind != Step::REST;
    out.push_back(s);
  }
  return out;
}

double option(const Json &v, const char *name, double lo, double hi, bool whole) {
  if (!v.isNumber() || !(v.number() >= lo && v.number() <= hi) || (whole && v.number() != std::floor(v.number())))
    bad(std::string(name) + " must be a " + (whole ? "whole number" : "number") + " from " + shown(lo) + " to " + shown(hi) + ", not " + v.dump());
  return v.number();
}

void section(const Json &given, double tempo, PatternEvents &out) {
  double steps = 4, swing = 0, repeat = 1;
  const Json *play = &given;
  if (given.get("play")) {
    play = given.get("play");
    for (const auto &[k, v] : given.object()) {
      if (k == "play") continue;
      if (k == "tempo") tempo = option(v, "tempo", 10, 1000, false);
      else if (k == "steps") steps = option(v, "steps (a beat)", 1, 64, true);
      else if (k == "swing") swing = option(v, "swing", 0, 1, false);
      else if (k == "repeat") repeat = option(v, "repeat", 1, 10000, true);
      else bad("there is no " + inQuotes(k) + ": a section takes play, steps, repeat, swing and tempo");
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
  for (const Part &p : parts) {
    const Step *ringing = nullptr;
    const auto event = [&](double t, Json::Object fields) {
      Json::Object e{{"t", t}, {"piece", *p.piece}};
      for (auto &f : fields) e.push_back(std::move(f));
      out.events.push_back(Json(std::move(e)));
    };
    const auto letGo = [&](double t) {
      if (!ringing) return;
      if (ringing->chord) event(t, {{"gesture", std::string("chord")}, {"on", false}});
      else event(t, {{"gesture", std::string("note")}, {"on", false}, {"pitch", double(ringing->pitch)}});
      ringing = nullptr;
    };
    for (std::size_t i = 0; i < total; i++) {
      const Step &s = p.steps[i % p.steps.size()];
      if (!p.strings) {
        if (s.kind == Step::PLAY) event(at(i), {{"gesture", std::string("strike")}, {"vel", s.vel}});
        continue;
      }
      if (s.kind == Step::HOLD) continue;
      letGo(at(i));
      if (s.kind != Step::PLAY) continue;
      if (s.chord) {
        Json::Array frets;
        for (const auto &f : *s.chord) frets.push_back(f ? Json(double(*f)) : Json());
        event(at(i), {{"gesture", std::string("chord")}, {"on", true}, {"frets", Json(std::move(frets))}, {"vel", s.vel}});
      } else {
        event(at(i), {{"gesture", std::string("note")}, {"on", true}, {"pitch", double(s.pitch)}, {"vel", s.vel}});
      }
      ringing = &s;
    }
    letGo(start + double(total) * step);
  }
  out.seconds = start + double(total) * step;
}

}  // namespace

PatternEvents patternEvents(const Json &patterns, const Json *tempo) {
  PatternEvents out;
  const double bpm = tempo ? option(*tempo, "tempo", 10, 1000, false) : 120;
  if (!patterns.isArray()) {
    if (!patterns.isObject()) bad("patterns must be an object ({\"snare\": \"----X---\"}) or a list of sections, not " + patterns.dump());
    section(patterns, bpm, out);
  } else {
    for (std::size_t i = 0; i < patterns.array().size(); i++) {
      try {
        section(patterns.array()[i], bpm, out);
      } catch (const std::invalid_argument &why) {
        bad("patterns, section " + std::to_string(i + 1) + ": " + why.what());
      }
    }
  }
  std::stable_sort(out.events.begin(), out.events.end(), [](const Json &a, const Json &b) { return *a.num("t") < *b.num("t"); });
  return out;
}

Json expandScore(const Json &score) {
  checkScore(score);
  const Json *patterns = score.get("patterns");
  if (!patterns) return score;
  Json::Array events;
  if (const Json *e = score.get("events")) events = e->array();
  PatternEvents p = patternEvents(*patterns, score.get("tempo"));
  for (Json &e : p.events) events.push_back(std::move(e));
  Json::Object out;
  for (const auto &kv : score.object())
    if (kv.first != "patterns" && kv.first != "tempo" && kv.first != "events") out.push_back(kv);
  out.emplace_back("events", Json(std::move(events)));
  return Json(std::move(out));
}

}  // namespace resonant
