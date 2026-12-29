// Every instrument's controls and the kit's pieces (data from src/instruments and src/core/kit.js, through
// build/kit-data.js: dist/kit_instruments.inc), the settings a piece keeps, and the instruments' controls turned
// into their models where that is not in the instrument language: the kick's, toms' and snare's, and the
// strings'. The grid instruments' are Spec::control (spec.hpp).
#pragma once
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "resonant/dsp.hpp"
#include "resonant/drum.hpp"
#include "resonant/piano.hpp"
#include "resonant/spec.hpp"
#include "resonant/strings.hpp"

namespace resonant {

/** A setting's value: a number, or a word (a choice's: 'inside', 'pick', 'round'). */
using Value = std::variant<double, std::string>;
class Json;
/** A setting as a score gives it: a number, a word, or true/false (1, 0). */
Value valueOf(const Json &v);

/** A control (src/instruments/controls.js): slider, choice or hold; on: what a change does. */
struct ControlDef {
  std::string kind, id;
  std::optional<Value> def;
  std::string on;   // params, rebuild, next, rod, or a voice's method (setBeater, setStrings, ...)
  double min = 0, max = 1;
  std::vector<Value> options;   // a choice's values
  // for people and scripts (the page's own words, UTF-8): the label, what a slider's two ends sound like (a hold:
  // its button's text in hi), a choice's options' names, and what it does, with real units where there are any
  std::string label, lo, hi;
  std::vector<std::string> optionLabels;
  std::string about;
};
/** A grid instrument's hit (spec.hit): width (radii) w0 + w1 (1 - hard), duration (s) d0 + d1 (1 - hard), amp. */
struct HitShape {
  double w0, w1, d0, d1, amp;
};
/** How high a drum's bottom head goes, in kHz (the snare): live and offline by default, and what a piece may choose (its gridSize). */
struct KhzDetail {
  unsigned live, fine, min, max;
};
/**
 * An instrument as the session sees it: its kind (grid, kick, strings, piano), its controls, the gestures it takes, a grid
 * instrument's hit, the grid it is drawn on (the kick's and toms'), the hi-hat's rod (open, press: the rod's target
 * for a pedal p is open - p (open + press)).
 */
struct InstrumentDef {
  std::string id, name, kind;
  std::vector<ControlDef> controls;
  std::vector<std::string> gestures;
  std::optional<HitShape> hit;
  GridSize grid;
  std::optional<std::array<double, 2>> rod;
  bool cpuOnly = false;   // no GPU engine for it (all but the grid instruments): it plays on the CPU wherever the rest does
  std::optional<KhzDetail> detail;
};
const std::vector<InstrumentDef> &instruments();
const InstrumentDef *instrument(std::string_view id);

/**
 * A piece's settings: values by control id over shared ones (the session's: backend, simRate, vol, room), as the
 * JavaScript's settings sit on the shared ones' prototype.
 */
class Settings {
 public:
  explicit Settings(std::shared_ptr<Settings> parent = nullptr) : parent_(std::move(parent)) {}
  std::optional<Value> get(std::string_view id) const;
  /** A number (nothing if unset, or a word). */
  std::optional<double> num(std::string_view id) const;
  std::optional<std::string> word(std::string_view id) const;
  double num(std::string_view id, double def) const { return num(id).value_or(def); }
  std::string word(std::string_view id, std::string def) const { return word(id).value_or(std::move(def)); }
  void set(std::string_view id, Value v) { own_.insert_or_assign(std::string(id), std::move(v)); }
  /** As the control functions of inst's Spec read settings: a choice's word is its option's place in the list. */
  Setting setting(const InstrumentDef &inst) const {
    return [this, &inst](std::string_view id) -> std::optional<double> {
      const auto v = get(id);
      if (!v || std::holds_alternative<double>(*v)) return num(id);
      for (const ControlDef &c : inst.controls)
        if (c.id == id)
          for (std::size_t i = 0; i < c.options.size(); i++)
            if (c.options[i] == *v) return double(i);
      return std::nullopt;
    };
  }
  const std::map<std::string, Value, std::less<>> &own() const { return own_; }

 private:
  std::map<std::string, Value, std::less<>> own_;
  std::shared_ptr<Settings> parent_;
};
/** An instrument's control defaults (src/instruments/controls.js defaultsFor), shape round, written into s. */
void defaultsFor(const InstrumentDef &inst, Settings &s);

/** A piece of the kit (src/core/kit.js PIECES): the page's keys and MIDI notes are not here. */
struct Piece {
  std::string id, inst, name;
  std::vector<std::pair<std::string, Value>> preset;
  std::optional<std::array<double, 2>> mic, at;   // where its mic starts, where its strokes land (instrument units)
  double gain = 1, pan = 0;
  /** A General MIDI note that plays it (src/core/kit.js gm): where (none: its own spot), velocity scale, gesture. */
  struct GmNote {
    int note;
    std::optional<std::array<double, 2>> where;
    double scale;
    std::string gesture;
  };
  std::vector<GmNote> gm;
  std::vector<std::pair<int, std::string>> cc;   // MIDI controllers that move it: controller, gesture
  int melodic = -1;   // the MIDI channel (0-15) its notes come on; -1 none, -2 every channel no other piece takes but 10
  std::vector<std::pair<std::string, std::array<double, 2>>> spots;   // places on it with names (docs/notation.md)
};
const std::vector<Piece> &pieces();
const Piece *piece(std::string_view id);

/* ---- the two-head drums (inst "kick", "tom" or "snare") ---- */

/** The model's physical parameters from the controls. */
DrumParams drumParams(std::string_view inst, const Settings &ui);
/** The beater's (or stick's) contact law for its hardness. */
Beater drumBeater(std::string_view inst, double hard);
/** A stroke's speed (m/s) for a velocity. */
double drumSpeed(std::string_view inst, double vel);
/** The foot (or stick) pushing a buried stroke into the head, N. */
double drumHold(std::string_view inst);
/** Pa to output units for a mic: inside, front, top, over. */
double drumOutGain(std::string_view inst, std::string_view mic);
/** The mic when the settings name none. */
std::string drumMicDefault(std::string_view inst);

/* ---- the strings (inst "bass" or "guitar") ---- */

struct StringsDef {
  const StringParams *P;
  std::vector<int> open;   // each string's open pitch (MIDI note)
  AmpKind amp;
  double outGain, inGain;
  std::string hand;   // the plucking style when the settings name none
  double spot;        // the plucking spot control's default
  double pickup, action, tone, age;   // these controls' defaults
  std::array<double, 2> where, disp;   // where: the spot w plucks at where[0] - where[1] w (m from the bridge); disp: m
};
const StringsDef &stringsDef(std::string_view inst);
/** The string tables' options from the controls. */
TableOpts stringTablesFor(std::string_view inst, const Settings &ui);
/** The amp's knobs from the controls. */
AmpKnobs stringAmpFor(std::string_view inst, const Settings &ui);
/** A note's string and fret: nothing if no string can play it. */
struct Placed {
  unsigned s;
  int fret;
  double cost;
};
std::optional<Placed> placeNote(std::string_view inst, int pitch, double hand = 3, int last = -1,
                                const std::vector<bool> &busy = {}, int legato = -1);
/**
 * How the plucking hand holds a string, by its style and spot, and what the `physics` setting gives in their place: the
 * width of string it covers (m), its angle from the vertical, how long it pulls and how long the string takes to slip off
 * it (s), where (m from the bridge), and how far it pulls at velocity 1 (m).
 */
struct StringHand {
  double width, angle, time, slip, at, deep;
  double cap;     // the most it pulls (N)
  bool strikes;   // slap and pop: how far goes with the velocity, not its square
};
StringHand stringHand(std::string_view inst, const Settings &ui, unsigned s);
/** How the hand plucks string s at its fret, at velocity vel and a pull-off's, a little pull as the finger leaves the string. */
Pluck pluckHow(std::string_view inst, const Settings &ui, unsigned s, int fret, double vel);
Pluck pullHow(std::string_view inst, const Settings &ui, unsigned s, int fret);
/** Damping (1/s) on a string while a note rings (the palm, if muting); once let go: a lifted finger damps hard, an open string is muted by another. */
double holdDamp(std::string_view inst, const Settings &ui);
inline double releaseDamp(int fret) { return fret > 0 ? 35 : 18; }
/** Legato: hammer (hammer-on, pull-off) or slide. */
inline std::string legatoOf(const Settings &ui) { return ui.word("legato", "hammer"); }
/** The guitar's chord shapes, low E to high e (src/instruments/strings.js CHORDS); a string not played: nothing. */
using Chord = std::array<std::optional<int>, 6>;
const std::map<std::string, Chord, std::less<>> &chords();

/* ---- the piano ---- */

/** Pa at the microphones to output units. */
inline constexpr double PIANO_GAIN = 0.1;
/** The piano's values from the controls. */
PianoParams pianoParams(const Settings &ui);

/** The hi-hat's rod follows its pedal at these rates (rad/s): src/instruments/gestures.js PEDAL_RATES. */
struct PedalRates {
  double calm, follow, stamp, release;
};
const PedalRates &pedalRates();

}  // namespace resonant
