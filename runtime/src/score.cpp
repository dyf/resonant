#include "resonant/score.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "resonant/instruments.hpp"
#include "resonant/physics.hpp"
#include "resonant/room.hpp"
#include "resonant/session.hpp"

namespace resonant {
namespace {

[[noreturn]] void bad(const std::string &why) { throw std::invalid_argument(why); }

std::string text(double v) {
  char s[32];
  std::snprintf(s, sizeof s, "%g", v);
  return s;
}
std::string inQuotes(std::string_view s) { return "'" + std::string(s) + "'"; }
std::string text(const Value &v) {
  if (const double *d = std::get_if<double>(&v)) return text(*d);
  return inQuotes(std::get<std::string>(v));
}
std::string joined(const std::vector<std::string> &names) {
  std::string out;
  for (const std::string &n : names) out += (out.empty() ? "" : ", ") + n;
  return out;
}
bool has(const std::vector<std::string> &names, std::string_view n) { return std::find(names.begin(), names.end(), n) != names.end(); }

/** A number from lo to hi. what: its name in the error ("strike: vel"). */
void number(const Json &v, const std::string &what, double lo, double hi) {
  if (!v.isNumber()) bad(what + " must be a number from " + text(lo) + " to " + text(hi) + ", not " + v.dump());
  if (!(v.number() >= lo && v.number() <= hi)) bad(what + " is " + text(v.number()) + ": it goes from " + text(lo) + " to " + text(hi));
}
void whole(const Json &v, const std::string &what, double lo, double hi) {
  number(v, what, lo, hi);
  if (v.number() != std::floor(v.number())) bad(what + " must be a whole number, not " + text(v.number()));
}
constexpr double DAY = 86400;
void time(const Json &v, const std::string &what) { number(v, what, 0, DAY); }
void flag(const Json &v, const std::string &what) {
  if (!v.isBool()) bad(what + " must be true or false, not " + v.dump());
}
void spot(const Json &v, const std::string &what) {
  if (!v.isArray() || v.array().size() != 2 || !v.array()[0].isNumber() || !v.array()[1].isNumber())
    bad(what + " must be [x, y] (the centre is [0, 0], the rim 1 from it), not " + v.dump());
}
void rate(const Json &v, const std::string &what) { number(v, what, 8000, 192000); }

const Piece &pieceOf(const std::string &id) {
  if (const Piece *p = piece(id)) return *p;
  std::vector<std::string> ids;
  for (const Piece &p : pieces()) ids.push_back(p.id);
  bad("no piece " + inQuotes(id) + " in the kit: its pieces are " + joined(ids));
}

void checkSetting(const std::string &id, const InstrumentDef &def, const std::string &key, const Json &v) {
  const std::string what = id + ": " + key;
  for (const ControlDef &c : def.controls) {
    if (c.id != key) continue;
    if (c.kind == "hold") bad(what + " is a gesture, not a setting");
    if (c.kind != "choice") return number(v, what, c.min, c.max);
    std::vector<std::string> options;
    for (const Value &o : c.options) {
      const double *d = std::get_if<double>(&o);
      if (d ? v.isNumber() && v.number() == *d : v.isString() && v.string() == std::get<std::string>(o)) return;
      options.push_back(text(o));
    }
    bad(what + " can't be " + v.dump() + ": it is one of " + joined(options));
  }
  if (key == "backend") {
    if (!v.isString() || (v.string() != "cpu" && v.string() != "gpu" && v.string() != "auto")) bad(what + " is 'cpu' or 'gpu', not " + v.dump());
  } else if (key == "level") {
    number(v, what, -60, 12);   // dB, a mixer's fader
  } else if (key == "pan") {
    number(v, what, -1, 1);
  } else if (key == "mic") {
    spot(v, what);
  } else if (key == "simRate") {
    number(v, what, 32000, 192000);   // (slower, a drum's highest modes, near 8 kHz, come close to a third of the rate, where its glide can blow up)
  } else if (key == "physics" && hasPhysics(def)) {
    if (!v.isObject()) bad(what + " must be an object such as {\"" + std::string(physicsFields(def).front().id) + "\": ...}, not " + v.dump());
    for (const auto &[k, n] : v.object()) {
      const PhysicsField *f = physicsField(def, k);
      if (!f) {
        std::vector<std::string> ids;
        for (const PhysicsField &x : physicsFields(def)) ids.emplace_back(x.id);
        bad(what + " has no " + inQuotes(k) + ": it takes " + joined(ids));
      }
      if (f->count == 1) {
        number(n, what + "." + k, f->min, f->max);
        continue;
      }
      if (!n.isArray() || n.array().size() != f->count)
        bad(what + "." + k + " must be a list of " + std::to_string(f->count) + " numbers (" + std::string(f->unit) + "), not " + n.dump());
      for (const Json &x : n.array()) number(x, what + "." + k, f->min, f->max);
    }
  } else if (key == "gridSize") {
    if (!v.isObject()) bad(what + " must be an object such as {\"cpu\": 48}, not " + v.dump());
    for (const auto &[k, n] : v.object()) {
      if (k != "cpu" && k != "gpu") bad(what + " has no " + inQuotes(k) + ": it takes cpu and gpu");
      if (!n.isNull()) whole(n, what + "." + k, 1, 4096);
    }
  } else {
    std::vector<std::string> names;
    for (const ControlDef &c : def.controls)
      if (c.kind != "hold") names.push_back(c.id);
    std::vector<std::string> any(ANY_PIECE_SETTINGS.begin(), ANY_PIECE_SETTINGS.end());
    bad(id + " has no setting " + inQuotes(key) + ": its controls are " + joined(names) + ", and any piece has " + joined(any) +
        (hasPhysics(def) ? "; it has physics too" : ""));
  }
}

/** The fields a gesture takes, beside t, piece and gesture. */
std::vector<std::string> fieldsOf(const std::string &gesture, const InstrumentDef &def) {
  const bool piano = def.kind == "piano";
  if (gesture == "strike" && def.id == "snare") return {"vel", "where", "u", "buzz"};
  if (gesture == "strike") return {"vel", "where", "u"};
  if (gesture == "press") return {"on", "u", "rub"};
  if (gesture == "pedal" && piano) return {"value", "which"};
  if (gesture == "pedal") return {"value", "fast", "follow"};
  if (gesture == "foot") return {"down"};
  if (gesture == "note" && piano) return {"on", "pitch", "vel"};
  if (gesture == "note") return {"on", "pitch", "vel", "s", "fret", "slide", "from"};
  if (gesture == "chord") return {"on", "frets", "vel", "up", "mute", "name"};
  if (gesture == "bend") return {"semis", "vib"};
  return {};
}

void checkGesture(const Json &e, const Piece &p, const InstrumentDef &def) {
  const Json *name = e.get("gesture");
  if (!name || !name->isString()) bad("an event for " + p.id + " needs a gesture (" + joined(def.gestures) + ") or a set");
  const std::string &g = name->string();
  if (!has(def.gestures, g)) bad(p.id + " has no gesture " + inQuotes(g) + ": it takes " + joined(def.gestures));
  const std::vector<std::string> fields = fieldsOf(g, def);
  const std::string on = p.id + " " + g + ": ";
  const StringsDef *strings = def.kind == "strings" ? &stringsDef(def.id) : nullptr;
  const double frets = strings ? strings->P->frets : 0, count = strings ? double(strings->open.size()) : 0;
  for (const auto &[k, v] : e.object()) {
    if (k == "t" || k == "piece" || k == "gesture") continue;
    if (!has(fields, k)) bad(p.id + " " + g + " has no field " + inQuotes(k) + ": it takes " + joined(fields));
    if (k == "vel" || k == "rub" || k == "value") number(v, on + k, 0, 1);
    else if (k == "where" || k == "u") spot(v, on + k);
    else if (k == "on" || k == "down" || k == "fast" || k == "follow" || k == "slide" || k == "up" || k == "mute" || k == "buzz") flag(v, on + k);
    else if (k == "pitch" || k == "from") whole(v, on + k, 0, 127);
    else if (k == "s") whole(v, on + k, 0, count - 1);
    else if (k == "fret") whole(v, on + k, 0, frets);
    else if (k == "semis") number(v, on + k, -12, 12);
    else if (k == "vib") number(v, on + k, 0, 12);
    else if (k == "which") {
      if (!v.isString() || (v.string() != "sustain" && v.string() != "sostenuto" && v.string() != "soft"))
        bad(on + "which is 'sustain' (as without it), 'sostenuto' or 'soft', not " + v.dump());
    } else if (k == "name" && !v.isString()) bad(on + "name must be a word, not " + v.dump());
    else if (k == "frets") {
      if (!v.isArray() || v.array().size() != std::size_t(count))
        bad(on + "frets must be a list of " + text(count) + ", one a string from the lowest (null: not played), not " + v.dump());
      for (const Json &f : v.array())
        if (!f.isNull()) whole(f, on + "a fret", 0, frets);
    }
  }
  const auto needs = [&](const char *k, const char *why) {
    if (!e.get(k)) bad(on + "needs " + k + " (" + why + ")");
  };
  if (g == "press") needs("on", "true: the finger rests, false: it lifts");
  else if (g == "pedal") needs("value", "0: up, 1: down");
  else if (g == "foot") needs("down", "true: stamped, false: let go");
  else if (g == "bend" && !e.get("semis") && !e.get("vib")) bad(on + "needs semis or vib (semitones)");
  else if (g == "chord") {
    needs("on", "true: strummed, false: let go");
    if (e.truthy("on")) needs("frets", "one a string from the lowest, null: not played");
  } else if (g == "note") {
    needs("on", "true: played, false: let go");
    if (!e.truthy("on") || !e.get("s")) needs("pitch", "a MIDI note number");
    if (def.kind == "piano") {
      const double pitch = *e.num("pitch"), lo = PIANO_LOW, hi = PIANO_LOW + PIANO_KEYS - 1;
      if (pitch < lo || pitch > hi) bad(on + "pitch is " + text(pitch) + ": the piano's keys go from " + text(lo) + " to " + text(hi));
    } else if (e.truthy("on") && !e.get("s")) {   // the note finds its string: one of them must have it
      const double pitch = *e.num("pitch"), lo = strings->open.front(), hi = strings->open.back() + frets;
      if (!placeNote(def.id, int(pitch))) bad(on + "pitch is " + text(pitch) + ": the " + p.id + "'s notes go from " + text(lo) + " to " + text(hi));
    }
  }
}

}  // namespace

void checkSettings(const std::string &id, const Json &settings) {
  const InstrumentDef &def = *instrument(pieceOf(id).inst);
  if (!settings.isObject()) bad(id + ": its settings must be an object, not " + settings.dump());
  for (const auto &[k, v] : settings.object()) checkSetting(id, def, k, v);
}

void checkEvent(const Json &e) {
  if (!e.isObject()) bad("an event must be an object, not " + e.dump());
  if (const Json *t = e.get("t")) time(*t, "t (the event's time, s)");
  const Json *id = e.get("piece");
  if (!id || !id->isString()) bad("an event needs a piece: " + e.dump());
  const Piece &p = pieceOf(id->string());
  const InstrumentDef &def = *instrument(p.inst);
  const Json *set = e.get("set");
  if (!set) return checkGesture(e, p, def);
  for (const auto &[k, v] : e.object())
    if (k != "t" && k != "piece" && k != "set") bad("a set event has no field " + inQuotes(k) + ": it takes t, piece and set");
  if (!set->isObject()) bad(p.id + ": set must be an object, not " + set->dump());
  for (const auto &[k, v] : set->object()) {
    if (std::find(MASTER_SETTINGS.begin(), MASTER_SETTINGS.end(), k) != MASTER_SETTINGS.end()) number(v, "the master's " + k, 0, 1);
    else checkSetting(p.id, def, k, v);
  }
}

void checkScore(const Json &score) {
  if (!score.isObject()) bad("a score must be a JSON object, not " + score.dump());
  for (const auto &[k, v] : score.object()) {
    if (k == "rate") rate(v, k);
    else if (k == "seconds" || k == "tail") time(v, k);
    else if (k == "seed") whole(v, k, 0, 4294967295.0);
    else if (k == "backend") {
      if (!v.isString() || (v.string() != "cpu" && v.string() != "gpu")) bad("backend is 'cpu' or 'gpu', not " + v.dump());
    } else if (k == "master") {
      if (!v.isObject()) bad("master must be an object, not " + v.dump());
      for (const auto &[m, x] : v.object()) {
        if (m != "volume") bad("the master has no setting " + inQuotes(m) + ": it has volume");
        number(x, "the master's " + m, 0, 1);
      }
    } else if (k == "room") {
      roomOf(v);
    } else if (k == "kit") {
      if (!v.isObject()) bad("kit must be an object ({\"snare\": {}, ...}), not " + v.dump());
      for (const auto &[p, settings] : v.object()) checkSettings(p, settings);
    } else if (k == "patterns" || k == "tempo" || k == "feel") {
      bad("a score has no field " + inQuotes(k) + ": music in beats is written in the notation (docs/notation.md)");
    } else if (k == "events") {
      if (!v.isArray()) bad("events must be a list, not " + v.dump());
      for (std::size_t i = 0; i < v.array().size(); i++) {
        const Json &e = v.array()[i];
        try {
          checkEvent(e);
        } catch (const std::invalid_argument &why) {
          const auto t = e.num("t");
          bad("event " + std::to_string(i + 1) + (t ? " (at " + text(*t) + " s)" : "") + ": " + why.what());
        }
      }
    } else {
      bad("a score has no field " + inQuotes(k) + ": it takes rate, seconds, tail, backend, seed, master, room, kit and events");
    }
  }
}

}  // namespace resonant
