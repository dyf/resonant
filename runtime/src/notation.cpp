// The music notation (docs/notation.md). A text is read into spans: what sounds, from where to where, in bars, beats and
// fractions of one, each end with its milliseconds off the grid. A score's events and the standard spelling are both made
// from the spans, so the spelling depends on the music and not on how it was typed.
#include "resonant/notation.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "resonant/instruments.hpp"
#include "resonant/room.hpp"
#include "resonant/score.hpp"

namespace resonant {
namespace {

[[noreturn]] void bad(const std::string &why) { throw std::invalid_argument(why); }
std::string inQuotes(std::string_view s) { return "'" + std::string(s) + "'"; }
std::string shown(double v) {   // the shortest text that reads back the same
  char s[32];
  return {s, std::to_chars(s, s + sizeof s, v).ptr};
}
bool isDigit(char c) { return c >= '0' && c <= '9'; }
constexpr int MOST_STEPS = 64, FAR = 500;   // steps in a beat; ms off the grid
constexpr double TAIL = 2;                  // s: what rings on after the last bar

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

/** A chord as it is written: its name ("Em"), or its frets from the lowest string ("x-x-7-9-10-x"; x: not played).
 * where: what a mistake's message begins with. */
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

/** A place in the music: a bar, a beat of it, and k of n steps into that beat (in lowest terms; k < n). */
struct Place {
  int bar = 0, beat = 0, k = 0, n = 1;
  bool operator==(const Place &) const = default;
  bool operator<(const Place &o) const { return std::tuple(bar, beat, k * o.n) < std::tuple(o.bar, o.beat, o.k * n); }
};
/** A place, and how late it was played (ms; early: negative). */
struct When {
  Place at;
  int ms = 0;
  bool operator==(const When &) const = default;
  bool operator<(const When &o) const { return at == o.at ? ms < o.ms : at < o.at; }
};

/** What is struck, plucked, strummed or pressed. vel: tenths. */
struct Item {
  enum Kind { STROKE, CHOKE, PEDAL, FOOT, NOTE, CHORD, SCRATCH } kind = STROKE;
  int vel = 7, ms = 0;
  std::string spot = {};                         // a stroke: a named spot, or "x,y"; a note: its string's name
  int value = 0;                                 // a pedal: 0 (the hi-hat's: open) to 100 (shut; a piano's: all the way down); a note: its pitch
  bool buzz = false;                             // a stroke: the stick pressed and left to bounce
  bool up = false;                               // a strum upwards
  char join = 0;                                 // a note from the one before it on its string: h hammered, / slid to
  std::vector<std::optional<int>> frets = {};    // a chord (a scratch: the strings it is on)
  double bend = 0, vib = 0;                      // semitones; a note's or a chord's as it starts
  bool rings() const { return kind == CHOKE || kind == FOOT || kind == NOTE || kind == CHORD; }
};
/** What changes while a span rings: the next note on its string, or how far it is bent. */
struct Mark {
  When at;
  std::optional<Item> to;
  double bend = 0, vib = 0;
};
struct Span {
  std::vector<Item> items;   // together, on one step
  Place at;
  std::vector<Mark> marks;
  When end;                  // of what rings
  bool rings() const { return items.front().rings(); }
};
struct Bar {
  int beats = 4, unit = 4;
  double tempo = 120;
  std::string name;
  std::vector<std::string> also;                                     // sounds the kit has not
  std::vector<std::tuple<std::string, std::string, Value>> sets;     // from this bar on: piece (or master, or room), setting, value
};
struct Lane {
  std::string piece;
  std::string pedal = {};   // the pedal it is of (pedalsOf), or none: what the hands play
  std::vector<Span> spans;
};
/** The lines a piece has beside its own, one for each pedal. */
std::vector<std::string> pedalsOf(const Piece &p) {
  if (p.id == "hihat") return {"pedal"};
  if (instrument(p.inst)->kind == "piano") return {"sustain", "sostenuto", "soft"};
  return {};
}
std::vector<std::string> linesOf(const Piece &p) {   // (its own: none)
  std::vector<std::string> all = pedalsOf(p);
  all.insert(all.begin(), std::string());
  return all;
}
struct Music {
  double start = 0;
  std::optional<double> seed;
  std::vector<Bar> bars;
  std::vector<Lane> lanes;   // in the kit's order
};
/** When things happen (s), from the bars' tempos. */
class Clock {
 public:
  Clock(double start, const std::vector<Bar> &bars) {
    for (const Bar &b : bars) {
      starts_.push_back(start);
      beats_.push_back(60 / b.tempo);
      start += b.beats * beats_.back();
    }
    starts_.push_back(start);
    beats_.push_back(0);
  }
  double bar(std::size_t b) const { return starts_[b]; }
  double end() const { return starts_.back(); }
  double operator()(const When &w) const {
    const std::size_t b = std::size_t(w.at.bar);
    return std::max(0.0, starts_[b] + (w.at.beat + double(w.at.k) / w.at.n) * beats_[b] + w.ms / 1000.0);
  }

 private:
  std::vector<double> starts_, beats_;
};

/* ---- reading ---- */

/** The words of a line; one in quotes or braces may have spaces in it. */
std::vector<std::string_view> words(std::string_view s) {
  std::vector<std::string_view> out;
  for (std::size_t i = 0; i < s.size();) {
    if (s[i] == ' ' || s[i] == '\t') {
      i++;
      continue;
    }
    std::size_t j = i;
    if (s[i] == '|') j++;
    else
      while (j < s.size() && s[j] != ' ' && s[j] != '\t' && s[j] != '|') {
        const char close = s[j] == '{' ? '}' : s[j] == '"' ? '"' : 0;
        if (close) {
          const std::size_t end = s.find(close, j + 1);
          if (end == std::string_view::npos) bad("there is no " + inQuotes(std::string(1, close)) + " to end " + inQuotes(s.substr(i)));
          j = end;
        }
        j++;
      }
    out.push_back(s.substr(i, j - i));
    i = j;
  }
  return out;
}

std::optional<double> numberOf(std::string_view s) {
  double x = 0;
  const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), x);
  if (err != std::errc{} || end != s.data() + s.size() || !std::isfinite(x)) return std::nullopt;
  return x;
}
/** The number s begins with, taken off it (a sign may lead: +, too, if it has to). */
double take(std::string_view &s, const std::string &where, const char *what, double lo, double hi) {
  double x = 0;
  const std::size_t plus = !s.empty() && s[0] == '+' ? 1 : 0;
  const auto [end, err] = std::from_chars(s.data() + plus, s.data() + s.size(), x, std::chars_format::fixed);
  if (err != std::errc{} || !(x >= lo && x <= hi)) bad(where + what + " is a number from " + shown(lo) + " to " + shown(hi));
  s.remove_prefix(std::size_t(end - s.data()));
  return x;
}

/** What follows a step's head: a velocity (:7, !), a spot or string (@), a bend (^), vibrato (~), and ms (+5, -5). */
struct After {
  std::optional<int> vel, ms;
  std::string spot;
  std::optional<double> bend, vib;
};
After after(std::string_view s, const std::string &where) {
  After a;
  const auto once = [&](bool had) {
    if (had) bad(where + "it says the same thing twice");
  };
  while (!s.empty()) {
    const char c = s[0];
    if (c == '!') {
      once(a.vel.has_value());
      a.vel = 10;
      s.remove_prefix(1);
    } else if (c == ':') {
      once(a.vel.has_value());
      s.remove_prefix(1);
      const double v = take(s, where, "a velocity (:)", 1, 10);
      if (v != std::floor(v)) bad(where + "a velocity is a whole number, 1 to 10");
      a.vel = int(v);
    } else if (c == '@') {
      once(!a.spot.empty());
      std::size_t j = s.find_first_of("!:^~+", 1);   // (a place's numbers may be negative)
      const std::size_t comma = s.find(',');
      if (j == std::string_view::npos) j = s.size();
      const std::size_t minus = s.find('-', comma == std::string_view::npos ? 1 : comma + 2);
      j = std::min(j, minus);
      a.spot = s.substr(1, j - 1);
      if (a.spot.empty()) bad(where + "@ needs a name or a place (x,y) after it");
      s.remove_prefix(j);
    } else if (c == '^') {
      once(a.bend.has_value());
      s.remove_prefix(1);
      a.bend = take(s, where, "a bend (^), in semitones,", -12, 12);
    } else if (c == '~') {
      once(a.vib.has_value());
      s.remove_prefix(1);
      a.vib = take(s, where, "vibrato (~), in semitones,", 0, 12);
    } else if (c == '+' || c == '-') {
      once(a.ms.has_value());
      const double ms = take(s, where, "how late (+) or early (-), in ms,", -FAR, FAR);
      if (ms != std::floor(ms)) bad(where + "how late or early is in whole ms");
      a.ms = int(ms);
    } else {
      bad(where + inQuotes(s) + " is not a velocity (:7 or !), a spot or string (@), a bend (^1), vibrato (~0.3) or ms late or early (+5, -5)");
    }
  }
  return a;
}

/** A step as it is typed: nothing, what rings held on, or things played. */
struct Cell {
  enum Kind { REST, HOLD, PLAY } kind = REST;
  std::vector<Item> items = {};
  int ms = 0;                                    // a rest that lets go, or a bend: when
  std::optional<double> bend = {}, vib = {};     // a hold that bends
};

/** One kind of line: how it reads a word as steps. */
class LineReader {
 public:
  LineReader(const Lane &lane) : lane_(lane), piece_(*resonant::piece(lane.piece)), def_(*instrument(piece_.inst)) {
    if (def_.kind == "strings") strings_ = &stringsDef(def_.id);
    keys_ = def_.kind == "piano";
  }

  std::vector<Cell> cells(std::string_view word, const std::string &where) const {
    if (!strings_ && !keys_ && lane_.pedal.empty() && word.find_first_not_of("xXg.123456789") == std::string_view::npos) {   // a run: a character a step
      std::vector<Cell> out;
      for (char c : word) out.push_back(c == '.' ? Cell{} : Cell{Cell::PLAY, {stroke(std::string_view(&c, 1), where)}});
      return out;
    }
    if (word[0] == '.') {
      const After a = after(word.substr(1), where);
      if (a.vel || !a.spot.empty() || a.bend || a.vib) bad(where + "nothing is played there: a . takes only ms (.+5)");
      return {Cell{Cell::REST, {}, a.ms.value_or(0)}};
    }
    if (word[0] == '-') {
      const After a = after(word.substr(1), where);
      if (a.vel || !a.spot.empty()) bad(where + "a - holds what rings: it takes only a bend (-^1) or vibrato (-~0.3)");
      if (a.ms && !a.bend && !a.vib) bad(where + "a - holds what rings, so there is nothing to be late or early");
      if ((a.bend || a.vib) && !strings_) bad(where + "only strings bend");
      return {Cell{Cell::HOLD, {}, a.ms.value_or(0), a.bend, a.vib}};
    }
    Cell c{Cell::PLAY};
    if (word[0] == '{') {
      if (word.back() != '}') bad(where + "nothing can follow a }: velocities and ms go on what is inside");
      for (const std::string_view w : words(word.substr(1, word.size() - 2))) c.items.push_back(item(w, where));
      if (c.items.size() < 2) bad(where + "braces hold two or more things played on one step");
      for (const Item &i : c.items) {
        if (i.kind != Item::STROKE && i.kind != Item::NOTE) bad(where + "braces hold strokes or notes");
        if (i.join) bad(where + "a note in braces can't be hammered or slid to: give it a line of its own");
      }
      std::stable_sort(c.items.begin(), c.items.end(), earlier);
      for (std::size_t i = 1; i < c.items.size(); i++)
        if (!earlier(c.items[i - 1], c.items[i])) bad(where + "it has the same thing twice at the same time");
    } else {
      c.items.push_back(item(word, where));
    }
    return {c};
  }
  static bool earlier(const Item &a, const Item &b) { return std::tie(a.ms, a.value, a.spot) < std::tie(b.ms, b.value, b.spot); }

 private:
  Item item(std::string_view w, const std::string &where) const { return !lane_.pedal.empty() ? pedal(w, where) : keys_ ? key(w, where) : strings_ ? plucked(w, where) : stroke(w, where); }

  /** The note a word begins with (E1, F#2), taken off it; or less than 0. */
  static int pitch(std::string_view &w) {
    std::size_t n = 1;
    if (n < w.size() && (w[n] == '#' || w[n] == 'b')) n++;
    if (n < w.size() && isDigit(w[n])) n++;
    const int p = !w.empty() && w[0] >= 'A' && w[0] <= 'G' ? noteNumber(w.substr(0, n)) : -1;
    if (p >= 0) w.remove_prefix(n);
    return p;
  }

  Item key(std::string_view w, const std::string &where) const {
    Item i;
    i.kind = Item::NOTE;
    i.value = pitch(w);
    if (i.value < 0) bad(where + "a step is a note (C4, F#2), notes together ({C4 E4 G4}), - (hold it) or . (nothing)");
    const After a = after(w, where);
    if (!a.spot.empty() || a.bend || a.vib) bad(where + "a piano's note takes only a velocity (:7 or !) and ms late or early");
    i.vel = a.vel.value_or(8);
    i.ms = a.ms.value_or(0);
    if (i.value < int(PIANO_LOW) || i.value >= int(PIANO_LOW + PIANO_KEYS)) bad(where + "the " + lane_.piece + "'s keys go from A0 to C8");
    return i;
  }

  Item stroke(std::string_view w, const std::string &where) const {
    Item i;
    if (w.starts_with("choke")) {
      if (def_.id != "cymbal") bad(where + "only the crash and the ride are choked");
      i.kind = Item::CHOKE;
      w.remove_prefix(5);
    } else if (w[0] == 'x') i.vel = 7, w.remove_prefix(1);
    else if (w[0] == 'g') i.vel = 3, w.remove_prefix(1);
    else if (w[0] == 'X') i.vel = 10, w.remove_prefix(1);
    else if (w[0] >= '1' && w[0] <= '9') i.vel = w[0] - '0', w.remove_prefix(1);
    else bad(where + "a stroke is x, X (an accent), g (a ghost note) or 1 to 9 (tenths); choke grabs a cymbal; . is nothing");
    if (i.kind == Item::STROKE && w.starts_with('z')) {
      if (def_.id != "snare") bad(where + "only the snare is buzzed (z)");
      i.buzz = true;
      w.remove_prefix(1);
    }
    const After a = after(w, where);
    if (a.vel) bad(where + "a stroke's velocity is its own character: 1 to 9, or X");
    if (a.bend || a.vib) bad(where + "only strings bend");
    if (i.kind == Item::CHOKE && !a.spot.empty()) bad(where + "a choke takes no spot");
    i.spot = a.spot;
    i.ms = a.ms.value_or(0);
    if (!i.spot.empty() && !spotOf(i.spot)) {
      std::string names;
      for (const auto &[n, at] : piece_.spots) names += n + ", ";
      bad(where + "the " + lane_.piece + " has no spot " + inQuotes(i.spot) + ": it takes " + names + "or a place such as 0.3,-0.1 (the centre is 0,0, the rim 1 from it)");
    }
    if (const std::size_t comma = i.spot.find(','); comma != std::string::npos) {   // one spelling for a place
      const auto u = *spotOf(i.spot);
      i.spot = shown(u[0]) + "," + shown(u[1]);
    }
    return i;
  }
  std::optional<std::array<double, 2>> spotOf(const std::string &s) const {
    for (const auto &[n, at] : piece_.spots)
      if (n == s) return at;
    const std::size_t comma = s.find(',');
    if (comma == std::string::npos) return std::nullopt;
    const auto x = numberOf(std::string_view(s).substr(0, comma)), y = numberOf(std::string_view(s).substr(comma + 1));
    if (!x || !y || std::hypot(*x, *y) > 1) return std::nullopt;
    return std::array<double, 2>{*x + 0.0, *y + 0.0};
  }

  Item pedal(std::string_view w, const std::string &where) const {
    Item i;
    i.kind = Item::PEDAL;
    if (w[0] == 'f' && !keys_) i.kind = Item::FOOT, w.remove_prefix(1);
    else if (isDigit(w[0])) i.value = int(take(w, where, "the pedal's place", 0, 100));
    else if (keys_) bad(where + "a pedal goes to a place, 0 (up) to 100 (all the way down)");
    else bad(where + "the pedal goes to a place, 0 (open) to 100 (shut), or f stamps it");
    const After a = after(w, where);
    if (a.vel || !a.spot.empty() || a.bend || a.vib) bad(where + "the pedal takes only ms late or early");
    i.ms = a.ms.value_or(0);
    return i;
  }

  Item plucked(std::string_view w, const std::string &where) const {
    Item i;
    i.kind = Item::NOTE;
    i.vel = 8;
    if (w[0] == 'h' || w[0] == '/') i.join = w[0], w.remove_prefix(1);
    else if (w[0] == 'u') i.up = true, w.remove_prefix(1);
    if (w.empty()) bad(where + "there is no note after that");
    if (w[0] == 'x') {
      i.kind = Item::SCRATCH;
      i.vel = 7;
      w.remove_prefix(1);
    } else if (w[0] == '(') {
      const std::size_t end = w.find(')');
      if (end == std::string_view::npos) bad(where + "there is no ) to end the chord");
      i.kind = Item::CHORD;
      i.frets = chordFrets(where, *strings_, w.substr(1, end - 1));
      w.remove_prefix(end + 1);
    } else {
      i.value = pitch(w);
      if (i.value < 0) bad(where + "a step is a note (E1, F#2), a chord ((Em), (0-2-2-0-0-0)), a scratch (x), - (hold it) or . (nothing)");
    }
    if (i.up && i.kind == Item::NOTE) bad(where + "u strums a chord or a scratch upwards, not a note");
    if (i.join && i.kind != Item::NOTE) bad(where + "only a note is hammered or slid to");
    const After a = after(w, where);
    if (a.vel && i.join) bad(where + "a note hammered or slid to is not plucked, so it has no velocity");
    if (i.join) i.vel = 0;
    i.vel = a.vel.value_or(i.vel);
    i.ms = a.ms.value_or(0);
    if (i.kind == Item::SCRATCH && (a.bend || a.vib)) bad(where + "a scratch doesn't ring, so it can't bend");
    i.bend = a.bend.value_or(0);
    i.vib = a.vib.value_or(0);
    i.spot = a.spot;
    if (i.kind != Item::NOTE) {
      if (!i.spot.empty()) bad(where + "a chord says its strings by its frets");
      return i;
    }
    if (!i.spot.empty() && !fretOn(i, where)) bad(where + "that note is not on the " + i.spot + " string");
    if (!placeNote(def_.id, i.value))
      bad(where + "the " + lane_.piece + "'s notes go from " + std::to_string(strings_->open.front()) + " to " +
          std::to_string(strings_->open.back() + strings_->P->frets) + " (this is " + std::to_string(i.value) + ")");
    return i;
  }

 public:
  /** The string and fret of a note that names its string. */
  std::optional<std::pair<int, int>> fretOn(const Item &i, const std::string &where) const {
    std::string names;
    for (std::size_t s = 0; s < strings_->open.size(); s++) {
      const std::string name(strings_->P->strings[s].name);
      if (name == i.spot) {
        const int fret = i.value - strings_->open[s];
        if (fret < 0 || fret > int(strings_->P->frets)) return std::nullopt;
        return std::pair(int(s), fret);
      }
      names += (names.empty() ? "" : ", ") + name;
    }
    bad(where + "there is no string " + inQuotes(i.spot) + ": they are " + names);
  }
  const Piece &piece() const { return piece_; }
  const InstrumentDef &def() const { return def_; }
  const StringsDef *strings() const { return strings_; }
  std::optional<std::array<double, 2>> spot(const Item &i) const { return spotOf(i.spot); }

 private:
  const Lane &lane_;
  const Piece &piece_;
  const InstrumentDef &def_;
  const StringsDef *strings_ = nullptr;
  bool keys_ = false;   // a piano
};

struct SourceLine {
  int number = 0;
  std::string_view text;
};
struct SourceBar {
  Bar bar;
  std::map<std::string, std::vector<SourceLine>> lines;   // a piece's (or a pedal's), in order: one for each voice
};

[[noreturn]] void onLine(int number, const std::string &why) { bad("line " + std::to_string(number) + ": " + why); }

std::string quoted(std::string_view w, const char *what) {
  if (w.size() < 3 || w.front() != '"' || w.back() != '"') bad(std::string(what) + " goes in quotes, not " + inQuotes(w));
  return std::string(w.substr(1, w.size() - 2));
}

/** "4/4", or nothing. */
bool metre(std::string_view w, Bar &b) {
  const std::size_t slash = w.find('/');
  if (slash == std::string_view::npos) return false;
  const auto beats = numberOf(w.substr(0, slash)), unit = numberOf(w.substr(slash + 1));
  if (!beats || !unit || *beats != std::floor(*beats) || *beats < 1 || *beats > 64 || !(*unit == 1 || *unit == 2 || *unit == 4 || *unit == 8 || *unit == 16 || *unit == 32))
    bad("a metre is beats in the bar / what a beat is (4/4, 6/8), not " + inQuotes(w));
  b.beats = int(*beats), b.unit = int(*unit);
  return true;
}

/** One lane's spans from its lines in every bar. voice: which of the lines a bar has for it. */
void readVoice(const LineReader &reader, const Clock &clock, const std::vector<SourceBar> &bars, const std::string &key, std::size_t voice, std::vector<Span> &out) {
  std::optional<Span> ringing;
  int since = 0;   // the line it began on
  const auto lately = [&] {   // when something last happened to it
    return clock(ringing->marks.empty() ? When{ringing->at, ringing->items.back().ms} : ringing->marks.back().at);
  };
  const auto letGo = [&](const When &end) {
    if (!ringing) return;
    if (!(lately() < clock(end))) onLine(since, "something rings no time at all: it is let go before it is played (look at the ms on it and on what follows)");
    ringing->end = end;
    out.push_back(std::move(*ringing));
    ringing.reset();
  };
  for (int b = 0; b < int(bars.size()); b++) {
    const auto it = bars[std::size_t(b)].lines.find(key);
    if (it == bars[std::size_t(b)].lines.end() || voice >= it->second.size()) {
      letGo({{b, 0, 0, 1}, 0});
      continue;
    }
    const SourceLine &line = it->second[voice];
    try {
      const int beats = bars[std::size_t(b)].bar.beats;
      std::vector<std::vector<Cell>> cells(1);
      for (const std::string_view w : words(line.text)) {
        if (w == "|") {
          if (cells.back().empty()) bad(key + ", beat " + std::to_string(cells.size()) + ", has no steps (a . is an empty beat)");
          cells.emplace_back();
          continue;
        }
        const std::string where = key + ", beat " + std::to_string(cells.size()) + ", is " + inQuotes(w) + ": ";
        for (Cell &c : reader.cells(w, where)) cells.back().push_back(std::move(c));
      }
      if (cells.back().empty()) bad(key + ", beat " + std::to_string(cells.size()) + ", has no steps (a . is an empty beat)");
      if (int(cells.size()) != beats) bad(key + " has " + std::to_string(cells.size()) + " beats, and the bar " + std::to_string(beats) + " (| goes between beats)");
      for (int q = 0; q < beats; q++) {
        const int n = int(cells[std::size_t(q)].size());
        if (n > MOST_STEPS) bad(key + ", beat " + std::to_string(q + 1) + ", has more than " + std::to_string(MOST_STEPS) + " steps");
        for (int k = 0; k < n; k++) {
          Cell &c = cells[std::size_t(q)][std::size_t(k)];
          const int g = std::gcd(k, n);
          const Place at{b, q, k / g, n / g};
          const std::string where = key + ", beat " + std::to_string(q + 1) + ", step " + std::to_string(k + 1) + ": ";
          if (c.kind == Cell::HOLD) {
            if (!ringing) bad(where + "a - holds what rings, and nothing does (nothing is .)");
            if (!c.bend && !c.vib) continue;
            const auto [bend, vib] = ringing->marks.empty() ? std::pair(ringing->items.front().bend, ringing->items.front().vib)
                                                            : std::pair(ringing->marks.back().bend, ringing->marks.back().vib);
            const Mark m{{at, c.ms}, std::nullopt, c.bend.value_or(bend), c.vib.value_or(vib)};
            if (m.bend == bend && m.vib == vib) continue;   // as it is already
            if (!(lately() < clock(m.at))) bad(where + "that comes before what it follows (look at the ms)");
            ringing->marks.push_back(m);
          } else if (c.kind == Cell::REST) {
            if (!ringing && c.ms) bad(where + "nothing rings there to be let go of late or early");
            letGo({at, c.ms});
          } else if (c.items.front().join) {
            Item &to = c.items.front();
            if (!ringing || ringing->items.size() > 1 || ringing->items.front().kind != Item::NOTE)
              bad(where + "a note is hammered (h) or slid to (/) from a single note still ringing on its line");
            const Item *from = &ringing->items.front();
            for (const Mark &m : ringing->marks) if (m.to) from = &*m.to;
            if (from->value == to.value) bad(where + "it is the note already ringing");
            const Mark m{{at, to.ms}, to, to.bend, to.vib};
            if (!(lately() < clock(m.at))) bad(where + "that comes before what it follows (look at the ms)");
            ringing->marks.push_back(m);
          } else {
            letGo({at, c.items.front().ms});
            Span s{std::move(c.items), at, {}, {at, 0}};
            if (s.rings()) ringing = std::move(s), since = line.number;
            else out.push_back(std::move(s));
          }
        }
      }
    } catch (const std::invalid_argument &why) {
      if (std::string_view(why.what()).starts_with("line ")) throw;
      onLine(line.number, why.what());
    }
  }
  letGo({{int(bars.size()), 0, 0, 1}, 0});
}

/** Two ringing spans that are one step's braces: the same start, end and marks. */
bool together(const Span &a, const Span &b) {
  if (a.at != b.at || a.rings() != b.rings()) return false;
  if (!a.rings()) return a.items.front().kind == Item::STROKE && b.items.front().kind == Item::STROKE;
  if (a.items.front().kind != Item::NOTE || b.items.front().kind != Item::NOTE || a.end != b.end || a.marks.size() != b.marks.size()) return false;
  if (std::tie(a.items.front().bend, a.items.front().vib) != std::tie(b.items.front().bend, b.items.front().vib)) return false;
  for (std::size_t i = 0; i < a.marks.size(); i++) {
    const Mark &x = a.marks[i], &y = b.marks[i];
    if (x.to || y.to || x.at != y.at || x.bend != y.bend || x.vib != y.vib) return false;
  }
  return true;
}

/** Spans in their one order, what is played together as one. */
std::vector<Span> standard(const std::vector<Span> &given) {
  std::vector<Span> one;   // a thing each
  for (const Span &s : given)
    for (const Item &i : s.items) {
      one.push_back(s);
      one.back().items = {i};
    }
  std::vector<Span> spans;
  for (Span &s : one) {
    const auto with = std::find_if(spans.begin(), spans.end(), [&](const Span &x) { return together(x, s); });
    if (with == spans.end()) spans.push_back(std::move(s));
    else with->items.push_back(s.items.front());
  }
  for (Span &s : spans) std::stable_sort(s.items.begin(), s.items.end(), LineReader::earlier);
  const auto key = [](const Span &s) {
    const Item &i = s.items.front();
    return std::tuple(int(i.kind), i.ms, i.value, i.spot, i.frets, i.vel, i.up, i.buzz);
  };
  std::stable_sort(spans.begin(), spans.end(), [&](const Span &a, const Span &b) {
    if (a.at != b.at) return a.at < b.at;
    if (key(a) != key(b)) return key(a) < key(b);
    return a.end < b.end;
  });
  return spans;
}

/** The scratches' strings: those of the chord or note before each (the first ones': after). */
void placeScratches(const LineReader &reader, std::vector<Span> &spans) {
  const std::vector<std::optional<int>> none(reader.strings()->open.size());
  std::vector<std::optional<int>> hand = none;
  const auto held = [&](const Span &s) {
    if (s.items.front().kind == Item::CHORD) hand = s.items.front().frets;
    if (s.items.front().kind != Item::NOTE) return;
    hand = none;
    for (const Item &i : s.items) {
      if (!i.spot.empty()) {
        const auto [str, fret] = *reader.fretOn(i, "");
        hand[std::size_t(str)] = fret;
      } else if (const auto p = placeNote(reader.def().id, i.value)) hand[p->s] = p->fret;
    }
  };
  for (auto s = spans.rbegin(); s != spans.rend(); ++s) held(*s);
  for (Span &s : spans) {
    held(s);
    if (s.items.front().kind != Item::SCRATCH) continue;
    if (hand == none) bad(reader.piece().id + " has a scratch (x), on the strings of a chord or note, and no chord or note");
    s.items.front().frets = hand;
  }
}

/** The hands let a note go by its pitch, and a chord whole, so the same can't ring twice at once (nor a stroke land twice). */
void onceEach(const std::string &key, const Clock &clock, const std::vector<Span> &spans) {
  std::map<std::pair<int, int>, std::pair<double, bool>> until;   // what (a kind, a pitch) -> when it is over, and whether at its very end it still counts
  const auto where = [&](const Place &p) { return key + ", bar " + std::to_string(p.bar + 1) + ", beat " + std::to_string(p.beat + 1) + ": "; };
  struct Ring {
    std::pair<int, int> what;
    double from, to;
    bool joined;   // on to another note: let go of just after that one begins
    Place at;
  };
  std::vector<Ring> rings;
  for (const Span &s : spans) {
    for (std::size_t i = 1; i < s.items.size(); i++)
      if (!LineReader::earlier(s.items[i - 1], s.items[i])) bad(where(s.at) + "the same thing is played twice at the same time");
    if (!s.rings()) continue;
    for (const Item &i : s.items) {
      Ring r{{i.kind, i.kind == Item::NOTE ? i.value : 0}, clock({s.at, i.ms}), clock(s.end), false, s.at};
      for (const Mark &m : s.marks)
        if (m.to) {
          rings.push_back({r.what, r.from, clock(m.at), true, r.at});
          r.what.second = m.to->value, r.from = clock(m.at), r.at = m.at.at;
        }
      rings.push_back(r);
    }
  }
  std::stable_sort(rings.begin(), rings.end(), [](const Ring &a, const Ring &b) { return a.from < b.from; });
  for (const Ring &r : rings) {
    if (const auto it = until.find(r.what); it != until.end() && (it->second.first > r.from || (it->second.second && it->second.first == r.from)))
      bad(where(r.at) + (r.what.first == Item::NOTE ? "that note is still ringing on another line" : "one is still held on another line"));
    until[r.what] = {r.to, r.joined};
  }
}

Value settingValue(std::string_view w) {
  if (const auto x = numberOf(w)) return *x;
  return std::string(w);
}
Json jsonOf(const Value &v) {
  if (const double *d = std::get_if<double>(&v)) return Json(*d);
  return Json(std::get<std::string>(v));
}

/** notes: what an older version says that is no longer in the notation, and is left out. */
Music readMusic(std::string_view text, std::vector<std::string> *notes) {
  Music m;
  std::vector<SourceBar> bars;
  std::vector<std::pair<std::size_t, int>> repeats;   // a bar's place in `bars`, and how many times in all
  std::vector<std::tuple<std::string, std::string, Value>> sets;
  int version = 0;   // (1: no room, and a reverb effect in the mix, master's room)
  int number = 0;
  for (std::size_t i = 0; i <= text.size();) {
    std::size_t j = text.find('\n', i);
    if (j == std::string_view::npos) j = text.size();
    std::string_view line = text.substr(i, j - i);
    i = j + 1;
    number++;
    if (line.ends_with('\r')) line.remove_suffix(1);
    if (number == 1 && line.starts_with("\xEF\xBB\xBF")) line.remove_prefix(3);
    const std::size_t from = line.find_first_not_of(" \t");
    if (from == std::string_view::npos || line[from] == '#') continue;
    line.remove_prefix(from);
    try {
      const std::size_t space = std::min(line.find_first_of(" \t"), line.size());
      const std::string head(line.substr(0, space));
      const std::string_view rest = line.substr(space);
      if (!version) {
        const auto w = words(rest);
        if (head != "resonant" || w.size() != 1 || (w[0] != "1" && w[0] != "2")) bad("the first line is the notation's version: resonant 2 (or 1)");
        version = w[0] == "1" ? 1 : 2;
        continue;
      }
      if (head == "start" || head == "seed") {
        const auto w = words(rest);
        const auto x = w.size() == 1 ? numberOf(w[0]) : std::nullopt;
        if (!bars.empty()) bad(head + " goes before the first bar");
        if (head == "start") {
          if (!x || *x < 0 || *x > 86400) bad("start takes when the first bar begins, in seconds");
          m.start = *x;
        } else {
          if (!x || *x < 0 || *x > 4294967295.0 || *x != std::floor(*x)) bad("seed takes a whole number");
          m.seed = *x;
        }
      } else if (head == "set") {
        const auto w = words(rest);
        if (w.size() < 2) bad("set takes a piece (or master, or room) and its settings: set hihat pedal=0.8");
        const std::string who(w[0]);
        if (who == "room" && version < 2) bad("the room came with version 2 of the notation: the first line is resonant 2");
        if (who == "room" && !bars.empty()) bad("the room is set before the first bar: the band stays in it");
        for (std::size_t k = 1; k < w.size(); k++) {
          const std::size_t eq = w[k].find('=');
          if (eq == std::string_view::npos || eq + 1 == w[k].size()) bad("a setting is name=value, not " + inQuotes(w[k]));
          const std::string key(w[k].substr(0, eq));
          const Value v = settingValue(w[k].substr(eq + 1));
          if (who == "master" && key == "room" && version < 2) {
            if (notes) notes->push_back("line " + std::to_string(number) + ": the master's room is left out: it was a reverb effect, in version 1 of the notation only. set room, in version 2, puts the band in a room");
            continue;
          }
          if (who == "master") {
            const double *d = std::get_if<double>(&v);
            if (key != "volume") bad("the master has no setting " + inQuotes(key) + ": it has volume");
            if (!d || *d < 0 || *d > 1) bad("the master's volume is 0 to 1, not " + inQuotes(w[k].substr(eq + 1)));
          } else if (who == "room") {
            roomOf(Json(Json::Object{{key, jsonOf(v)}}));
          } else {
            checkSettings(who, Json(Json::Object{{key, jsonOf(v)}}));
          }
          sets.emplace_back(who, key, v);
        }
      } else if (head == "bar") {
        SourceBar b;
        const bool first = bars.empty();
        if (!first) b.bar.beats = bars.back().bar.beats, b.bar.unit = bars.back().bar.unit, b.bar.tempo = bars.back().bar.tempo;
        bool metred = false, timed = false;
        int times = 1;
        for (const std::string_view w : words(rest)) {
          if (w[0] == '"') b.bar.name = quoted(w, "a bar's name");
          else if (w[0] == 'x' && numberOf(w.substr(1))) {
            const double n = *numberOf(w.substr(1));
            if (n < 1 || n > 1000 || n != std::floor(n)) bad("a bar is played 1 to 1000 times (x4)");
            times = int(n);
          } else if (metre(w, b.bar)) metred = true;
          else if (const auto x = numberOf(w)) {
            if (!(*x >= 10 && *x <= 1000)) bad("a tempo is 10 to 1000 beats a minute, not " + shown(*x));
            b.bar.tempo = *x;
            timed = true;
          } else bad("a bar takes a metre (4/4), a tempo (120), a name (\"verse\") and how many times (x4), not " + inQuotes(w));
        }
        if (first && !(metred && timed)) bad("the first bar says its metre and tempo: bar 4/4 120");
        b.bar.sets = std::move(sets);
        sets.clear();
        bars.push_back(std::move(b));
        repeats.emplace_back(bars.size() - 1, times);
      } else {
        if (bars.empty()) bad(inQuotes(head) + " comes before the first bar (a header has start, seed and set)");
        if (!sets.empty()) bad("set goes before a bar, not inside one");
        if (head == "also") {
          for (const std::string_view w : words(rest)) bars.back().bar.also.emplace_back(w);
          if (bars.back().bar.also.empty()) bad("also names what else is heard: also voice keys");
          continue;
        }
        std::string ids, feet;
        bool known = false;
        for (const Piece &p : pieces()) {
          ids += p.id + ", ";
          known |= p.id == head;
          for (const std::string &f : pedalsOf(p)) feet += f + ", ", known |= f == head;
        }
        if (!known) {
          feet.resize(feet.size() - 2);
          bad("there is no " + inQuotes(head) + ": a line begins with a piece (" + ids + "or a pedal: " + feet + "), or bar, set, also, start or seed");
        }
        bars.back().lines[head].push_back({number, rest});
      }
    } catch (const std::invalid_argument &why) {
      onLine(number, why.what());
    }
  }
  if (!version) bad("line 1: the first line is the notation's version: resonant 2");
  if (bars.empty()) bad("it has no bars");
  if (!sets.empty()) bad("the last set has no bar after it");

  std::vector<SourceBar> all;   // each bar as often as it is played
  for (const auto &[at, times] : repeats)
    for (int k = 0; k < times; k++) {
      all.push_back(bars[at]);
      if (k) all.back().bar.sets.clear(), all.back().bar.name.clear();
      if (all.size() > 100000) bad("it has more than 100000 bars");
    }
  for (SourceBar &b : all) {
    std::sort(b.bar.also.begin(), b.bar.also.end());
    b.bar.also.erase(std::unique(b.bar.also.begin(), b.bar.also.end()), b.bar.also.end());
    m.bars.push_back(b.bar);
  }
  const Clock clock(m.start, m.bars);
  for (const Piece &p : pieces()) {
    for (const std::string &pedal : linesOf(p)) {
      Lane lane{p.id, pedal, {}};
      const std::string key = pedal.empty() ? p.id : pedal;
      std::size_t voices = 0;
      for (const SourceBar &b : all)
        if (const auto it = b.lines.find(key); it != b.lines.end()) voices = std::max(voices, it->second.size());
      const LineReader reader(lane);
      for (std::size_t v = 0; v < voices; v++) readVoice(reader, clock, all, key, v, lane.spans);
      lane.spans = standard(lane.spans);
      onceEach(key, clock, lane.spans);
      if (reader.strings()) placeScratches(reader, lane.spans);
      if (!lane.spans.empty()) m.lanes.push_back(std::move(lane));
    }
  }
  return m;
}

/* ---- as a score ---- */

/** Something the hands do at a time; order: what is let go first, then bends, then what is played, then what a joined note leaves. */
struct Act {
  double t;
  int order;
  Json::Object fields;
  bool bends = false;   // a bend, or a note that starts at one
  double bend = 0, vib = 0;
};

Json scoreOf(const Music &m) {
  const Clock seconds(m.start, m.bars);
  const auto word = [](const char *s) { return Json(std::string(s)); };

  Json::Object kit, master, room;
  Json::Array events;
  const auto put = [](Json::Object &o, const std::string &k, Json v) {
    for (auto &[key, was] : o)
      if (key == k) return void(was = std::move(v));
    o.emplace_back(k, std::move(v));
  };
  std::map<std::string, Json::Object> settings;
  std::string anyPiece = m.lanes.empty() ? "snare" : m.lanes.front().piece;
  for (std::size_t b = 0; b < m.bars.size(); b++)
    for (const auto &[who, key, v] : m.bars[b].sets) {
      if (b == 0) {
        put(who == "master" ? master : who == "room" ? room : settings[who], key, jsonOf(v));
        continue;
      }
      const std::string k = who == "master" && key == "volume" ? "vol" : key;   // (an event's name for it)
      if (who != "master") settings[who];
      events.push_back(Json(Json::Object{{"t", Json(seconds.bar(b))}, {"piece", Json(who == "master" ? anyPiece : who)}, {"set", Json(Json::Object{{k, jsonOf(v)}})}}));
    }
  for (const Piece &p : pieces()) {
    const bool plays = std::any_of(m.lanes.begin(), m.lanes.end(), [&](const Lane &l) { return l.piece == p.id; });
    if (plays || settings.count(p.id)) kit.emplace_back(p.id, Json(settings[p.id]));
  }

  for (const Lane &lane : m.lanes) {
    const LineReader reader(lane);
    std::vector<Act> acts;
    const auto note = [&](const Item &i, bool on) {
      Json::Object f{{"gesture", word("note")}, {"on", Json(on)}, {"pitch", Json(double(i.value))}};
      if (!on) return f;
      if (!i.join) f.emplace_back("vel", Json(i.vel / 10.0));
      if (!i.spot.empty()) {
        const auto [s, fret] = *reader.fretOn(i, "");
        f.emplace_back("s", Json(double(s)));
        f.emplace_back("fret", Json(double(fret)));
      }
      return f;
    };
    for (const Span &s : lane.spans) {
      for (const Item &i : s.items) {
        Act a{seconds({s.at, i.ms}), 2, {}};
        const double end = s.rings() ? seconds(s.end) : 0;
        if (i.kind == Item::STROKE) {
          a.fields = {{"gesture", word("strike")}, {"vel", Json(i.vel / 10.0)}};
          if (i.buzz) a.fields.emplace_back("buzz", Json(true));
          if (!i.spot.empty()) {   // a named spot is where a player aims; a place is exact
            const auto u = *reader.spot(i);
            a.fields.emplace_back(i.spot.find(',') == std::string::npos ? "where" : "u", Json(Json::Array{Json(u[0]), Json(u[1])}));
          }
        } else if (i.kind == Item::CHOKE) {
          a.fields = {{"gesture", word("press")}, {"on", Json(true)}, {"u", Json(Json::Array{Json(0.95), Json(0.0)})}};
          acts.push_back({end, 0, {{"gesture", word("press")}, {"on", Json(false)}}});
        } else if (i.kind == Item::PEDAL && lane.pedal != "pedal") {
          a.fields = {{"gesture", word("pedal")}, {"which", Json(lane.pedal)}, {"value", Json(i.value / 100.0)}};
        } else if (i.kind == Item::PEDAL) {
          a.fields = {{"gesture", word("pedal")}, {"value", Json(i.value / 100.0)}, {"follow", Json(true)}};
        } else if (i.kind == Item::FOOT) {
          a.fields = {{"gesture", word("foot")}, {"down", Json(true)}};
          acts.push_back({end, 0, {{"gesture", word("foot")}, {"down", Json(false)}}});
        } else if (i.kind == Item::NOTE) {
          a.fields = note(i, true);
          a.bends = true, a.bend = i.bend, a.vib = i.vib;
          const Item *now = &i;
          if (s.items.size() == 1)
            for (const Mark &k : s.marks)
              if (k.to) {
                const double at = seconds(k.at);
                Act next{at, 2, note(*k.to, true), true, k.bend, k.vib};
                next.fields.emplace_back("from", Json(double(now->value)));
                if (k.to->join == '/') next.fields.emplace_back("slide", Json(true));
                acts.push_back(std::move(next));
                acts.push_back({at, 3, note(*now, false)});
                now = &*k.to;
              }
          acts.push_back({end, 0, note(*now, false)});
        } else {
          Json::Array frets;
          for (const auto &f : i.frets) frets.push_back(f ? Json(double(*f)) : Json());
          a.fields = {{"gesture", word("chord")}, {"on", Json(true)}, {"frets", Json(std::move(frets))}, {"vel", Json(i.vel / 10.0)}};
          if (i.up) a.fields.emplace_back("up", Json(true));
          if (i.kind == Item::SCRATCH) a.fields.emplace_back("mute", Json(true));
          else {
            a.bends = true, a.bend = i.bend, a.vib = i.vib;
            acts.push_back({end, 0, {{"gesture", word("chord")}, {"on", Json(false)}}});
          }
        }
        acts.push_back(std::move(a));
      }
      for (const Mark &k : s.marks)
        if (!k.to) acts.push_back({seconds(k.at), 1, {}, true, k.bend, k.vib});
    }
    std::stable_sort(acts.begin(), acts.end(), [](const Act &a, const Act &b) { return std::tie(a.t, a.order) < std::tie(b.t, b.order); });
    double bend = 0, vib = 0;
    const auto emit = [&](double at, Json::Object f) {
      Json::Object e{{"t", Json(at)}, {"piece", Json(lane.piece)}};
      for (auto &kv : f) e.push_back(std::move(kv));
      events.push_back(Json(std::move(e)));
    };
    for (Act &a : acts) {
      if (a.bends && (a.bend != bend || a.vib != vib)) {
        bend = a.bend, vib = a.vib;
        emit(a.t, {{"gesture", word("bend")}, {"semis", Json(bend)}, {"vib", Json(vib)}});
      }
      if (!a.fields.empty()) emit(a.t, std::move(a.fields));
    }
  }
  std::stable_sort(events.begin(), events.end(), [](const Json &a, const Json &b) { return *a.num("t") < *b.num("t"); });

  Json::Object out;
  if (m.seed) out.emplace_back("seed", Json(*m.seed));
  if (!master.empty()) out.emplace_back("master", Json(std::move(master)));
  if (!room.empty()) out.emplace_back("room", Json(std::move(room)));
  out.emplace_back("seconds", Json(seconds.end() + TAIL));
  out.emplace_back("kit", Json(std::move(kit)));
  out.emplace_back("events", Json(std::move(events)));
  return Json(std::move(out));
}

/* ---- the standard spelling ---- */

std::string pitchName(int p) {
  static constexpr const char *NAMES[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
  return NAMES[p % 12] + std::to_string(p / 12 - 1);
}
std::string offBy(int ms) { return ms ? (ms > 0 ? "+" : "") + std::to_string(ms) : ""; }
std::string bent(double bend, double vib) { return (bend != 0 ? "^" + shown(bend) : "") + (vib != 0 ? "~" + shown(vib) : ""); }
std::string written(const Item &i) {
  std::string s;
  switch (i.kind) {
    case Item::STROKE: return (i.vel == 10 ? "X" : std::to_string(i.vel)) + (i.buzz ? "z" : "") + (i.spot.empty() ? "" : "@" + i.spot) + offBy(i.ms);
    case Item::CHOKE: return "choke" + offBy(i.ms);
    case Item::PEDAL: return std::to_string(i.value) + offBy(i.ms);
    case Item::FOOT: return "f" + offBy(i.ms);
    case Item::NOTE: s = (i.join ? std::string(1, i.join) : "") + pitchName(i.value); break;
    case Item::SCRATCH: s = i.up ? "ux" : "x"; break;
    case Item::CHORD:
      for (const auto &f : i.frets) s += (s.empty() ? "" : "-") + (f ? std::to_string(*f) : "x");
      s = (i.up ? "u(" : "(") + s + ")";
  }
  if (!i.join && i.vel != (i.kind == Item::SCRATCH ? 7 : 8)) s += i.vel == 10 ? "!" : ":" + std::to_string(i.vel);
  if (!i.spot.empty()) s += "@" + i.spot;
  return s + bent(i.bend, i.vib) + offBy(i.ms);
}

/** A lane's spans as few voices as they need: each on one whose last is over. */
std::vector<std::vector<Span>> voicesOf(const Lane &lane) {
  std::vector<std::vector<Span>> voices;
  for (const Span &s : lane.spans) {
    const auto fits = [&](const std::vector<Span> &v) {
      const Span &last = v.back();
      if (!last.rings()) return last.at < s.at;
      return last.end.at < s.at || (last.end.at == s.at && last.end.ms == s.items.front().ms);
    };
    // (of those it fits, the one whose last note is nearest in pitch: a tune stays on its line)
    const auto far = [&](const std::vector<Span> &v) { return fits(v) ? std::abs(v.back().items.back().value - s.items.front().value) : 1 << 20; };
    auto v = std::min_element(voices.begin(), voices.end(), [&](const auto &a, const auto &b) { return far(a) < far(b); });
    if (v != voices.end() && !fits(*v)) v = voices.end();
    if (v == voices.end()) voices.push_back({s});
    else v->push_back(s);
  }
  return voices;
}

std::string text(const Music &m) {
  std::string out = "resonant 2\n";
  if (m.start != 0) out += "start " + shown(m.start) + "\n";
  if (m.seed) out += "seed " + shown(*m.seed) + "\n";
  // every voice's cells: by bar, by beat, what is written at each step that says something
  struct Beat {
    std::map<std::pair<int, int>, std::string> cells;   // (k, n) -> its word
    bool ringing = false;                               // as it begins
  };
  struct Voice {
    std::string name;
    bool notes;   // a string instrument's or a piano's
    std::vector<std::vector<Beat>> bars;
    std::vector<bool> used;
  };
  std::vector<Voice> voices;
  for (const Lane &lane : m.lanes) {
    const std::size_t first = voices.size();
    const std::string &kind = instrument(piece(lane.piece)->inst)->kind;
    for (const std::vector<Span> &spans : voicesOf(lane)) {
      Voice v{lane.pedal.empty() ? lane.piece : lane.pedal, lane.pedal.empty() && (kind == "strings" || kind == "piano"), {}, std::vector<bool>(m.bars.size())};
      for (const Bar &b : m.bars) v.bars.emplace_back(std::size_t(b.beats));
      const auto cell = [&](const Place &p) -> std::string & {
        v.used[std::size_t(p.bar)] = true;
        return v.bars[std::size_t(p.bar)][std::size_t(p.beat)].cells[{p.k, p.n}];
      };
      for (const Span &s : spans) {
        std::string w;
        for (const Item &i : s.items) w += (w.empty() ? "" : " ") + written(i);
        cell(s.at) = s.items.size() > 1 ? "{" + w + "}" : w;
        if (!s.rings()) continue;
        double bend = s.items.front().bend, vib = s.items.front().vib;
        for (const Mark &k : s.marks) {
          std::string &c = cell(k.at.at);
          c = k.to ? written(*k.to) : "-";
          if (!k.to) {   // only what changes
            if (k.bend != bend) c += "^" + shown(k.bend + 0.0);
            if (k.vib != vib) c += "~" + shown(k.vib);
            c += offBy(k.at.ms);
          }
          bend = k.bend, vib = k.vib;
        }
        if (s.end.at.bar < int(m.bars.size())) cell(s.end.at) = "." + offBy(s.end.ms);   // (what follows at once is written over it)
        for (int b = s.at.bar; b <= s.end.at.bar && b < int(m.bars.size()); b++)
          for (int q = 0; q < m.bars[std::size_t(b)].beats; q++) {
            const Place p{b, q, 0, 1};
            if (s.at < p && p < s.end.at) v.bars[std::size_t(b)][std::size_t(q)].ringing = true, v.used[std::size_t(b)] = true;
          }
      }
      voices.push_back(std::move(v));
    }
    for (std::size_t i = voices.size(); i-- > first + 1;)   // a line for each voice before one that is used
      for (std::size_t b = 0; b < m.bars.size(); b++)
        if (voices[i].used[b]) voices[i - 1].used[b] = true;
  }
  const Bar *before = nullptr;
  for (std::size_t b = 0; b < m.bars.size(); b++) {
    const Bar &bar = m.bars[b];
    std::map<std::string, std::map<std::string, Value>> sets;
    for (const auto &[who, key, v] : bar.sets) sets[who][key] = v;
    for (const auto &[who, all] : sets) {
      out += "set " + who;
      for (const auto &[key, v] : all) {
        const double *d = std::get_if<double>(&v);
        out += " " + key + "=" + (d ? shown(*d) : std::get<std::string>(v));
      }
      out += "\n";
    }
    out += "bar";
    if (!before || before->beats != bar.beats || before->unit != bar.unit) out += " " + std::to_string(bar.beats) + "/" + std::to_string(bar.unit);
    if (!before || before->tempo != bar.tempo) out += " " + shown(bar.tempo);
    if (!bar.name.empty()) out += " \"" + bar.name + "\"";
    out += "\n";
    before = &bar;
    for (const Voice &v : voices) {
      if (!v.used[b]) continue;
      out += v.name;
      for (std::size_t q = 0; q < v.bars[b].size(); q++) {
        const Beat &beat = v.bars[b][q];
        if (q) out += " |";
        int n = 1;
        for (const auto &[at, w] : beat.cells) n = std::lcm(n, at.second);
        if (n > MOST_STEPS) bad(v.name + ", bar " + std::to_string(b + 1) + ", beat " + std::to_string(q + 1) + ", needs more than " + std::to_string(MOST_STEPS) + " steps to write");
        bool ringing = beat.ringing;
        for (int k = 0; k < n; k++) {
          const int g = std::gcd(k, n);
          const auto it = beat.cells.find({k / g, n / g});
          if (it == beat.cells.end()) {
            out += ringing ? " -" : " .";
            continue;
          }
          out += " " + it->second;
          const char c = it->second[0];
          ringing = c == '-' || (v.notes ? c != '.' && !it->second.starts_with("x") && !it->second.starts_with("ux") : c == 'c' || c == 'f');
        }
      }
      out += "\n";
    }
    if (!bar.also.empty()) {
      out += "also";
      for (const std::string &a : bar.also) out += " " + a;
      out += "\n";
    }
  }
  return out;
}

/* ---- from a score's times ---- */

/** Where in a beat things can fall: every k/n of the ns. A thing on one of `size` places costs ln(size), and a beat its own
 * unlikeliness, both in nats beside what being off the place costs, so the coarsest steps that explain the times win. */
struct Steps {
  std::vector<int> ns;
  double odd;
  std::vector<std::pair<int, int>> places = {};   // (k, n) in lowest terms, in order
};
const std::vector<Steps> &allSteps() {
  static const std::vector<Steps> all = [] {
    std::vector<Steps> v{{{1}, 0}, {{2}, 0}, {{3}, 0.5}, {{4}, 0}, {{6}, 1}, {{8}, 1}, {{3, 4}, 2}, {{5}, 4}, {{7}, 5}, {{12}, 3}, {{16}, 3}, {{3, 8}, 4}, {{32}, 8}};
    for (Steps &s : v) {
      for (int n : s.ns)
        for (int k = 0; k < n; k++) s.places.emplace_back(k / std::gcd(k, n), n / std::gcd(k, n));
      std::sort(s.places.begin(), s.places.end(), [](auto a, auto b) { return a.first * b.second < b.first * a.second; });
      s.places.erase(std::unique(s.places.begin(), s.places.end()), s.places.end());
    }
    return v;
  }();
  return all;
}
constexpr double TOGETHER = 0.04;   // s: strokes this close are one with its grace notes, not two steps

/** Something a score plays, in seconds: a span before it has a place. */
struct Heard {
  Item item;
  double t = 0, end = 0;
  struct Change {
    double t;
    std::optional<Item> to;
    double bend, vib;
  };
  std::vector<Change> changes = {};
};

/** What a score's events play, a lane at a time, as times. */
class Listener {
 public:
  Listener(const Json &events, double end, std::map<std::string, int> &leftOut) : end_(end), leftOut_(leftOut) {
    std::vector<const Json *> all;
    for (const Json &e : events.array()) all.push_back(&e);
    std::stable_sort(all.begin(), all.end(), [](const Json *a, const Json *b) { return *a->num("t") < *b->num("t"); });
    for (const Json *e : all) hear(*e);
    for (auto &[key, lane] : lanes_)
      for (Heard &h : lane.ringing) h.end = end_, lane.heard.push_back(std::move(h));
  }
  std::vector<Heard> take(const std::string &key) { return std::move(lanes_[key].heard); }

 private:
  struct Lane {
    std::vector<Heard> heard, ringing;
    double bend = 0, vib = 0;
  };
  static double round(double v, double to) { return std::round(v * to) / to; }
  static int tenths(const Json &e, double none) { return std::clamp(int(std::lround(10 * e.num("vel").value_or(none))), 1, 10); }
  template <class Which>
  void letGo(Lane &l, double t, Which which) {
    for (std::size_t i = 0; i < l.ringing.size();)
      if (which(l.ringing[i])) {
        l.ringing[i].end = t;
        l.heard.push_back(std::move(l.ringing[i]));
        l.ringing.erase(l.ringing.begin() + std::ptrdiff_t(i));
      } else i++;
  }
  static int pitchOf(const Heard &h) {
    int p = h.item.value;
    for (const auto &c : h.changes) if (c.to) p = c.to->value;
    return p;
  }

  void hear(const Json &e) {
    const double t = *e.num("t");
    const std::string who = *e.str("piece"), which = e.str("which").value_or("sustain"), g = e.str("gesture").value_or("");
    const Piece *p = piece(who);
    if (g.empty() || !p) return;   // (settings: writeNotation)
    const std::string &kind = instrument(p->inst)->kind;
    Lane &l = lanes_[g == "pedal" && kind == "piano" ? which : g == "pedal" || g == "foot" ? "pedal" : who];
    Heard h;
    h.t = t;
    Item &i = h.item;
    const bool on = !e.get("on") || e.truthy("on");
    if (g == "strike") {
      i.vel = tenths(e, 1);
      i.buzz = e.truthy("buzz");
      const Json *u = e.get("u"), *at = u ? u : e.get("where");
      if (at && at->isArray()) {
        const double x = at->array()[0].number(), y = at->array()[1].number();
        for (const auto &[name, xy] : p->spots)
          if (std::hypot(xy[0] - x, xy[1] - y) < 0.01) i.spot = name;
        if (i.spot.empty() && std::hypot(round(x, 100), round(y, 100)) <= 1) i.spot = shown(round(x, 100) + 0.0) + "," + shown(round(y, 100) + 0.0);
      }
      l.heard.push_back(h);
    } else if (g == "press") {
      letGo(l, t, [](const Heard &) { return true; });
      if (!on) return;
      if (p->inst != "cymbal") return void(leftOut_["a finger on the " + who]++);
      i.kind = Item::CHOKE;
      l.ringing.push_back(h);
    } else if (g == "pedal") {
      i.kind = Item::PEDAL;
      i.value = std::clamp(int(std::lround(100 * e.num("value").value_or(0))), 0, 100);
      if (kind == "piano") {   // a foot's every small movement is not music: a tenth of the way, or all the way
        const int was = l.heard.empty() ? 0 : l.heard.back().item.value;
        if (i.value == was || (std::abs(i.value - was) < 10 && i.value != 0 && i.value != 100)) return;
      }
      l.heard.push_back(h);
    } else if (g == "foot") {
      letGo(l, t, [](const Heard &) { return true; });
      if (e.get("down") && !e.truthy("down")) return;
      i.kind = Item::FOOT;
      l.ringing.push_back(h);
    } else if (g == "bend") {
      l.bend = round(std::clamp(e.num("semis").value_or(l.bend), -12.0, 12.0), 100) + 0.0;
      l.vib = round(std::clamp(e.num("vib").value_or(l.vib), 0.0, 12.0), 100) + 0.0;
      for (Heard &r : l.ringing) {
        if (r.t == t) r.item.bend = l.bend, r.item.vib = l.vib;
        else r.changes.push_back({t, std::nullopt, l.bend, l.vib});
      }
    } else if (g == "note") {
      const StringsDef *def = kind == "strings" ? &stringsDef(p->inst) : nullptr;
      const auto s = def ? e.num("s") : std::nullopt;
      i.kind = Item::NOTE;
      i.value = int(std::lround(s ? def->open[std::size_t(*s)] + e.num("fret").value_or(0) : *e.num("pitch")));
      if (!on) return letGo(l, t, [&](const Heard &r) { return r.item.kind == Item::NOTE && pitchOf(r) == i.value && r.t < t; });
      if (s) i.spot = std::string(def->P->strings[std::size_t(*s)].name);
      i.vel = tenths(e, 0.8);
      i.bend = l.bend, i.vib = l.vib;
      if (const auto from = e.num("from"))
        for (Heard &r : l.ringing)
          if (r.item.kind == Item::NOTE && pitchOf(r) == int(std::lround(*from)) && r.t < t && *from != i.value) {
            i.join = e.truthy("slide") ? '/' : 'h';
            i.vel = 0;
            if (!r.changes.empty() && !r.changes.back().to && r.changes.back().t == t) r.changes.pop_back();   // (the bend it starts at)
            r.changes.push_back({t, i, i.bend, i.vib});
            return;
          }
      letGo(l, t, [&](const Heard &r) { return r.item.kind == Item::NOTE && pitchOf(r) == i.value; });
      l.ringing.push_back(h);
    } else if (g == "chord") {
      if (!on) return letGo(l, t, [&](const Heard &r) { return r.item.kind == Item::CHORD && r.t < t; });
      letGo(l, t, [](const Heard &r) { return r.item.kind == Item::CHORD; });
      i.kind = e.truthy("mute") ? Item::SCRATCH : Item::CHORD;
      i.up = e.truthy("up");
      i.vel = tenths(e, 0.8);
      for (const Json &f : e.get("frets")->array()) i.frets.push_back(f.isNumber() ? std::optional(int(f.number())) : std::nullopt);
      if (i.kind == Item::SCRATCH) return l.heard.push_back(h);
      i.bend = l.bend, i.vib = l.vib;
      l.ringing.push_back(h);
    }
  }

  double end_;
  std::map<std::string, int> &leftOut_;
  std::map<std::string, Lane> lanes_;
};

/** Times to places: each beat's steps are the likeliest for everything that begins in it, on every line. */
class Grid {
 public:
  /** onsets: when things begin, each with its line. */
  Grid(const std::vector<Bar> &bars, const Clock &clock, std::vector<std::pair<double, int>> onsets) {
    for (int b = 0; b < int(bars.size()); b++)
      for (int q = 0; q < bars[std::size_t(b)].beats; q++) beats_.push_back({b, q, clock({{b, q, 0, 1}, 0}), 60 / bars[std::size_t(b)].tempo});
    std::sort(onsets.begin(), onsets.end());
    std::vector<std::vector<std::pair<double, int>>> in(beats_.size());
    for (const auto &o : onsets) in[beatAt(o.first)].push_back(o);
    cost = 1e300;
    for (const double loose : {0.7, 1.0, 2.0, 4.0, 7.0, 12.0, 20.0}) {   // ms: how far off the players are, the likeliest too
      std::vector<const Steps *> best;
      double total = double(onsets.size()) * std::log(loose);
      for (std::size_t i = 0; i < beats_.size(); i++) {
        double least = 1e300;
        const Steps *with = &allSteps().front();
        if (!in[i].empty())
          for (const Steps &s : allSteps())
            if (const double c = costOf(i, in[i], s, loose); c < least - 1e-9) least = c, with = &s;
        best.push_back(with);
        if (!in[i].empty()) total += least;
      }
      if (total < cost - 1e-9) cost = total, off = loose, steps_ = std::move(best);
    }
  }
  double cost = 0, off = 0;   // nats, and the likeliest looseness (ms)

  /** Where something that begins at t is written. */
  When onset(double t) const {
    const std::size_t i = beatAt(t);
    const auto [k, n] = nearest(i, *steps_[i], t);
    return at(i, k, n, t);
  }
  /** Where something that ends or bends at t is, after a place: on the beat's steps or simple ones beside them. */
  std::optional<When> later(double t, const Place &after, double furthest) const {
    const std::size_t i = beatAt(t);
    std::vector<std::pair<int, int>> places = steps_[i]->places;
    const int fine = steps_[i]->ns.back();
    for (const int n : fine % 5 == 0 || fine % 7 == 0 ? std::vector{2} : fine == 32 ? std::vector{4, 8} : std::vector{3, 4, 8})
      for (int k = 0; k < n; k++) places.emplace_back(k / std::gcd(k, n), n / std::gcd(k, n));
    places.emplace_back(1, 1);
    std::optional<When> best;
    double least = 1e300;
    for (const auto &[k, n] : places) {
      if (k == n && i + 1 == beats_.size() && furthest < 1) continue;   // (only an end may be the last bar's)
      const When w = at(i, k, n, t);
      const double off = std::abs(t - beats_[i].t - k * beats_[i].length / n);
      const double c = std::pow(off / 0.02, 2) / 2 + std::log(double(k == n ? 1 : n));
      if (after < w.at && off <= std::max(furthest, 0.0) && std::abs(w.ms) <= FAR && c < least) least = c, best = w;
    }
    return best;
  }

 private:
  struct Beat {
    int bar, beat;
    double t, length;
  };
  std::size_t beatAt(double t) const {
    const auto it = std::upper_bound(beats_.begin(), beats_.end(), t + 1e-7, [](double x, const Beat &b) { return x < b.t; });
    return it == beats_.begin() ? 0 : std::size_t(it - beats_.begin()) - 1;
  }
  When at(std::size_t i, int k, int n, double t) const {
    Place p{beats_[i].bar, beats_[i].beat, k, n};
    if (k == n) p = i + 1 < beats_.size() ? Place{beats_[i + 1].bar, beats_[i + 1].beat, 0, 1} : Place{beats_[i].bar + 1, 0, 0, 1};
    return {p, int(std::lround(1000 * (t - (beats_[i].t + k * beats_[i].length / n))))};
  }
  /** The nearest of the steps' places, the next beat's first among them (k == n) but after the last. */
  std::pair<int, int> nearest(std::size_t i, const Steps &s, double t) const {
    const double x = (t - beats_[i].t) / beats_[i].length;
    std::pair<int, int> best = s.places.front();
    for (const auto &p : s.places)
      if (std::abs(x - double(p.first) / p.second) < std::abs(x - double(best.first) / best.second)) best = p;
    if (i + 1 < beats_.size() && 1 - x < std::abs(x - double(best.first) / best.second)) best = {1, 1};
    return best;
  }
  double costOf(std::size_t i, const std::vector<std::pair<double, int>> &onsets, const Steps &s, double loose) const {
    double c = s.odd;
    std::map<std::pair<int, std::pair<int, int>>, double> taken;   // a line's place -> when it was last played there
    for (const auto &[t, line] : onsets) {
      const auto p = nearest(i, s, t);
      const double ms = 1000 * std::abs(t - beats_[i].t - p.first * beats_[i].length / p.second);
      if (ms > FAR - 1) return 1e200;
      c += std::log1p(ms * ms / (loose * loose)) + std::log(double(s.places.size()));
      const auto [it, first] = taken.try_emplace({line, p}, t);
      if (!first && t > it->second) c += t - it->second <= TOGETHER ? 3 : 30;   // (what is together, a chord's notes, is one step)
      it->second = t;
    }
    return c;
  }
  std::vector<Beat> beats_;
  std::vector<const Steps *> steps_;
};

/** One lane's spans, from what was heard on it. */
std::vector<Span> placed(const std::string &key, std::vector<Heard> heard, const Grid &grid, const Clock &clock, int bars, std::map<std::string, int> &leftOut) {
  std::stable_sort(heard.begin(), heard.end(), [](const Heard &a, const Heard &b) { return a.t < b.t; });
  std::vector<Span> out;
  std::map<double, When> begins;   // when something begins -> where that is written
  for (const Heard &h : heard) begins.emplace(h.t, grid.onset(h.t));
  const When last{{bars, 0, 0, 1}, 0};
  struct Rung {
    std::size_t span;
    int what;   // a note's pitch, or less than 0: a chord, a choke, a foot
  };
  std::vector<Rung> rung;
  for (Heard &h : heard) {
    const When from = begins.at(h.t);
    h.item.ms = from.ms;
    Span s{{h.item}, from.at, {}, {from.at, 0}};
    if (!s.rings()) {
      const auto same = std::find_if(out.begin(), out.end(), [&](const Span &x) { return x.at == s.at && !x.rings() && x.items.front().ms == h.item.ms && x.items.front().spot == h.item.spot && x.items.front().value == h.item.value; });
      if (same == out.end()) out.push_back(std::move(s));
      else if (same->items.front().vel < h.item.vel) same->items.front().vel = h.item.vel, same->items.front().buzz = h.item.buzz;   // (two at the same ms: the harder)
      continue;
    }
    When now = from;
    double bend = h.item.bend, vib = h.item.vib;
    for (const Heard::Change &c : h.changes) {
      if (!c.to && c.bend == bend && c.vib == vib) continue;
      const auto w = c.to ? std::optional(grid.onset(c.t)) : grid.later(c.t, now.at, 0.04);
      if (w && now.at < w->at && clock(now) < clock(*w)) {
        Mark m{*w, c.to, c.bend, c.vib};
        if (m.to) m.to->ms = w->ms;
        s.marks.push_back(m);
        now = *w;
      } else if (c.to) {
        leftOut["notes joined to one just begun on the " + key]++;
        continue;
      } else if (!s.marks.empty()) {   // bent faster than the steps go: where it gets to
        s.marks.back().bend = c.bend, s.marks.back().vib = c.vib;
        if (s.marks.back().to) s.marks.back().to->bend = c.bend, s.marks.back().to->vib = c.vib;
      } else {
        s.items.front().bend = c.bend, s.items.front().vib = c.vib;
      }
      bend = c.bend, vib = c.vib;
    }
    std::optional<When> end;
    if (const auto it = begins.lower_bound(h.end - 0.0012); it != begins.end() && it->first <= h.end + 0.0012 && now.at < it->second.at) end = it->second;   // (let go for the next)
    if (!end) end = grid.later(h.end, now.at, 10);
    s.end = !end || last < *end ? last : *end;
    if (!(clock(now) < clock(s.end))) s.end.ms = int(std::ceil(1000 * (clock(now) - clock({s.end.at, 0})))) + 1;
    out.push_back(std::move(s));
    int what = h.item.kind == Item::NOTE ? h.item.value : -int(h.item.kind);
    rung.push_back({out.size() - 1, what});
    for (const Mark &m : out.back().marks) if (m.to) rung.push_back({out.size() - 1, m.to->value});
  }
  // a note is let go by its pitch, so before the same one is played again
  std::vector<bool> gone(out.size());
  const auto starts = [&](const Rung &r) {
    const Span &s = out[r.span];
    if (s.items.front().kind == Item::NOTE && s.items.front().value != r.what)
      for (const Mark &m : s.marks) if (m.to && m.to->value == r.what) return m.at;
    return When{s.at, s.items.front().ms};
  };
  std::stable_sort(rung.begin(), rung.end(), [&](const Rung &a, const Rung &b) { return clock(starts(a)) < clock(starts(b)); });
  std::map<int, std::size_t> before;
  for (const Rung &r : rung) {
    const auto it = before.find(r.what);
    if (it != before.end() && it->second != r.span && !gone[it->second]) {
      Span &s = out[it->second];
      const When next = starts(r), now = s.marks.empty() ? When{s.at, s.items.front().ms} : s.marks.back().at;
      if (clock(next) < clock(s.end) || (!s.marks.empty() && !(clock(s.end) < clock(next)))) {
        if (now.at < next.at && clock(now) < clock(next)) s.end = next;
        else gone[it->second] = true, leftOut["notes played again at once on the " + key]++;
      }
    }
    before[r.what] = r.span;
  }
  std::vector<Span> kept;
  for (std::size_t i = 0; i < out.size(); i++) if (!gone[i]) kept.push_back(std::move(out[i]));
  return kept;
}

Written write(const Json &score, const Json &given) {
  Written w;
  Music m;
  m.start = given.num("start").value_or(0);
  for (const Json &b : given.get("bars")->array()) {
    Bar bar;
    bar.beats = int(*b.num("beats")), bar.unit = int(*b.num("unit")), bar.tempo = *b.num("tempo");
    m.bars.push_back(std::move(bar));
  }
  if (m.bars.empty()) bad("it needs a bar to write in");
  if (const auto seed = score.num("seed")) m.seed = *seed;
  const Clock clock(m.start, m.bars);

  const auto set = [&](std::size_t bar, const std::string &who, const std::string &key, const Json &v) {
    const auto has = [&] { return key != "backend" && (v.isNumber() || (v.isString() && !v.string().empty() && v.string().find_first_of(" \t|\"{}=") == std::string::npos)); };
    if (!has()) return void(w.leftOut["the " + who + "'s " + key]++);
    auto &sets = m.bars[bar].sets;
    std::erase_if(sets, [&](const auto &s) { return std::get<0>(s) == who && std::get<1>(s) == key; });
    sets.emplace_back(who, key, v.isNumber() ? Value(v.number()) : Value(v.string()));
  };
  if (const Json *master = score.get("master"); master && master->isObject())
    for (const auto &[k, v] : master->object()) set(0, "master", k, v);
  if (const Json *room = score.get("room"); room && room->isObject()) {
    if (room->object().empty()) set(0, "room", "length", Json(RoomSpec{}.length));   // (a room, all as if not given)
    for (const auto &[k, v] : room->object()) set(0, "room", k, v);
  }
  if (const Json *kit = score.get("kit"); kit && kit->isObject())
    for (const auto &[p, settings] : kit->object())
      if (settings.isObject())
        for (const auto &[k, v] : settings.object()) set(0, p, k, v);
  const Json *events = score.get("events");
  static const Json none{Json::Array{}};
  if (!events || !events->isArray()) events = &none;
  for (const Json &e : events->array()) {
    const Json *s = e.get("set");
    if (!s || !s->isObject()) continue;
    const double t = *e.num("t");
    std::size_t b = 0;   // the bar that begins nearest
    while (b + 1 < m.bars.size() && std::abs(clock.bar(b + 1) - t) <= std::abs(clock.bar(b) - t)) b++;
    if (std::abs(clock.bar(b) - t) > 0.001) w.leftOut["settings changed inside a bar (moved to its start or end)"]++;
    for (const auto &[k, v] : s->object()) {
      const bool master = k == "vol";
      set(b, master ? "master" : *e.str("piece"), master ? "volume" : k, v);
    }
  }

  Listener heard(*events, given.num("end").value_or(clock.end()), w.leftOut);   // (what is never let go rings to there)
  std::vector<Lane> lanes;
  std::vector<std::vector<Heard>> all;
  std::vector<std::pair<double, int>> onsets;
  for (const Piece &p : pieces())
    for (const std::string &pedal : linesOf(p)) {
      lanes.push_back({p.id, pedal, {}});
      all.push_back(heard.take(pedal.empty() ? p.id : pedal));
      if (!pedal.empty() && pedal != "pedal") continue;   // (a pianist's feet follow the hands, and say little of the beat)
      for (const Heard &h : all.back()) {
        onsets.emplace_back(h.t, int(lanes.size()));
        for (const auto &c : h.changes) if (c.to) onsets.emplace_back(c.t, int(lanes.size()));
      }
    }
  const Grid grid(m.bars, clock, onsets);
  w.cost = grid.cost, w.off = grid.off;
  for (std::size_t i = 0; i < lanes.size(); i++) {
    Lane &lane = lanes[i];
    const std::string key = lane.pedal.empty() ? lane.piece : lane.pedal;
    lane.spans = standard(placed(key, std::move(all[i]), grid, clock, int(m.bars.size()), w.leftOut));
    onceEach(key, clock, lane.spans);
    const LineReader reader(lane);
    const auto scratch = [](const Span &s) { return s.items.front().kind == Item::SCRATCH; };
    if (reader.strings() && std::all_of(lane.spans.begin(), lane.spans.end(), scratch)) {
      if (!lane.spans.empty()) w.leftOut["scratches on the " + key + " with no chord or note beside them"] += int(lane.spans.size());
      lane.spans.clear();
    }
    if (!lane.spans.empty()) m.lanes.push_back(std::move(lane));
  }
  const auto reaches = [&](const When &x) { return x.at.bar + (x.at.beat > 0 || x.at.k > 0); };   // the bars that takes
  int used = 1;
  for (const Lane &l : m.lanes)
    for (const Span &s : l.spans) used = std::max({used, s.at.bar + 1, s.rings() ? reaches(s.end) : 0});
  while (int(m.bars.size()) > used && m.bars.back().sets.empty()) m.bars.pop_back();
  w.text = text(m);
  return w;
}

}  // namespace

Written writeNotation(const Json &score, const Json &bars) { return write(score, bars); }
bool isNotation(std::string_view s) {
  if (s.starts_with("\xEF\xBB\xBF")) s.remove_prefix(3);
  while (!s.empty()) {
    const std::size_t from = s.find_first_not_of(" \t\r\n");
    if (from == std::string_view::npos) return false;
    s.remove_prefix(from);
    if (s[0] != '#') return s.starts_with("resonant");
    const std::size_t end = s.find('\n');
    if (end == std::string_view::npos) return false;
    s.remove_prefix(end);
  }
  return false;
}
Json notationScore(std::string_view s, std::vector<std::string> *notes) { return scoreOf(readMusic(s, notes)); }
std::string standardNotation(std::string_view s, std::vector<std::string> *notes) { return text(readMusic(s, notes)); }

}  // namespace resonant
