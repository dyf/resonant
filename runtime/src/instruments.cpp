#include "resonant/instruments.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "resonant/pmath.hpp"

namespace resonant {

namespace {
using V = Value;
#include "kit_instruments.inc"   // INSTRUMENT_DEFS, PIECE_DEFS (build/kit-data.js)
}  // namespace

const std::vector<InstrumentDef> &instruments() { return INSTRUMENT_DEFS; }
const InstrumentDef *instrument(std::string_view id) {
  for (const InstrumentDef &i : INSTRUMENT_DEFS)
    if (i.id == id) return &i;
  return nullptr;
}
const std::vector<Piece> &pieces() { return PIECE_DEFS; }
const Piece *piece(std::string_view id) {
  for (const Piece &p : PIECE_DEFS)
    if (p.id == id) return &p;
  return nullptr;
}

std::optional<Value> Settings::get(std::string_view id) const {
  if (auto it = own_.find(id); it != own_.end()) return it->second;
  return parent_ ? parent_->get(id) : std::nullopt;
}
std::optional<double> Settings::num(std::string_view id) const {
  const auto v = get(id);
  if (v && std::holds_alternative<double>(*v)) return std::get<double>(*v);
  return std::nullopt;
}
std::optional<std::string> Settings::word(std::string_view id) const {
  const auto v = get(id);
  if (v && std::holds_alternative<std::string>(*v)) return std::get<std::string>(*v);
  return std::nullopt;
}

void defaultsFor(const InstrumentDef &inst, Settings &s) {
  s.set("shape", std::string("round"));
  for (const ControlDef &c : inst.controls)
    if (c.def) s.set(c.id, *c.def);
}

/* ------------------------------ kick, toms ------------------------------ */

namespace {
bool isTom(std::string_view inst) {
  if (inst == "tom") return true;
  if (inst == "kick") return false;
  throw std::invalid_argument("not a kick or tom: " + std::string(inst));
}
/** The two fitted toms (src/instruments/tom.js HIGH and LOW). */
struct TomHeads {
  double sigB, sigR, HB, HR, hfDb, hfLevel, friction;
  std::array<double, 3> mount;
  double lugTurn;
};
constexpr TomHeads HIGH{0.6, 0.419, 0.000268, 0.000261, 191.0, 2223.0, 0.000182, {0.061, 1.86, 0.502}, 1.04};
constexpr TomHeads LOW{0.597, 0.374, 0.00026, 0.000167, 154.0, 1670.0, 0.0022, {0.0, 3.63, 3.15}, 0.913};
struct TomSize {
  double d, L, f0, f1;   // diameter, depth (inches); batter fundamental range in vacuo (Hz)
  TomHeads heads;
  std::array<double, 3> over;   // where the mic over the kit is to it: m from its axis, m up, angle
};
constexpr std::array<double, 3> OVER_HIGH{0.458, 0.417, 0.05}, OVER_LOW{0.281, 0.379, 0.737};
const TomSize &tomSize(double size) {
  static const std::map<double, TomSize> SIZES = {
      {10, {10, 8, 105, 260, HIGH, OVER_HIGH}}, {12, {12, 7.3, 84, 210, HIGH, OVER_HIGH}}, {14, {14, 12.3, 70, 170, LOW, OVER_LOW}}, {16, {16, 16, 52, 135, LOW, OVER_LOW}}};
  const auto it = SIZES.find(size);
  if (it == SIZES.end()) throw std::invalid_argument("no tom of size " + std::to_string(size));
  return it->second;
}
}  // namespace

constexpr double KICK_ECHO_GAIN = 14;    // the shell's echo's level (src/instruments/kick.js ECHO_GAIN)

KickParams kickModelParams(std::string_view inst, const Settings &ui) {
  KickParams P;
  const double tension = ui.num("tension", NAN), damp = ui.num("damp", NAN);
  if (!isTom(inst)) {
    // the port in the resonant head: its diameter (inches) to a radius (m)
    const double port = ui.num("port", 0);
    P.fB = 46 * pm::pow(2, tension);
    P.fR = P.fB * pm::pow(2, 0.5 * ui.num("reso", 0.2));
    P.t60 = 2.5 * pm::pow(0.05, damp);
    P.hfDb = 40 * pm::pow(10, damp);
    P.cavQ = 1000 * pm::pow(0.01, damp);
    P.topMic = std::array<double, 3>{0.18, 0.03, 0};
    P.mic = {0.05, 0, 0.03};
    P.beatRad = 0.02;
    P.fmaxB = 8000;
    P.portR = port == 4 ? 0.0508 : port == 6 ? 0.0762 : 0;
    P.strikeAt = {0.05, 0.35, 0.65};
    P.echoN = 384;                       // the shell's echo above 1.2 kHz, heard by the inside mic (src/instruments/kick.js)
    P.echoAlpha = 0.05 + 0.16 * damp;
    P.echoGain = KICK_ECHO_GAIN;
    return P;
  }
  constexpr double IN = 0.0254;
  const TomSize &s = tomSize(ui.num("size", 12));
  const double a = (s.d * IN) / 2;
  P.a = a;
  P.L = s.L * IN;
  const TomHeads &H = s.heads;
  P.sigB = H.sigB;
  P.sigR = H.sigR;
  P.HB = H.HB;
  P.HR = H.HR;
  P.hfLevel = H.hfLevel;
  P.friction = H.friction;
  P.mount = H.mount;
  P.lugTurn = H.lugTurn;
  P.whole = 1;
  P.lugSpread = 0.25;
  P.fB = s.f0 * pm::pow(s.f1 / s.f0, tension);
  P.fR = P.fB * pm::pow(2, 0.5 * ui.num("reso", 0));
  P.t60 = 6.0 * pm::pow(0.04, damp);
  P.hfDb = H.hfDb * pm::pow(10, damp);
  P.portR = 0;
  P.beatX = a * 0.239;
  P.beatRad = 0.013;
  P.beaterMass = 0.0146;
  P.strikeAt = {0.05, 0.3, 0.55, 0.8, 0.92};
  P.fmaxB = 8000;
  P.fmaxR = 2500;
  P.fmaxCav = 2000;
  P.maxModes = 1200;
  P.mic = {a / 3, 0, 0.1};
  P.frontDist = 1;
  if (ui.word("kmic", "over") == "top") P.topMic = std::array<double, 3>{0.75, 0.06, 2.2};
  else P.topMic = std::array<double, 3>{s.over[0] / a, s.over[1], s.over[2]};
  return P;
}

Beater kickBeater(std::string_view inst, double hard) {
  if (isTom(inst))
    return {pm::exp((1 - hard) * pm::log(2e7) + hard * pm::log(1740000000.0)), 2.352 - 0.43 * hard, 0.265 - 0.16 * hard};
  return {pm::exp((1 - hard) * pm::log(3e8) + hard * pm::log(1e9)), 2.3 - 0.8 * hard, 0.3 - 0.2 * hard};
}
double kickSpeed(std::string_view inst, double vel) { return (isTom(inst) ? 10.0 : 3.5) * vel; }
double kickHold(std::string_view inst) { return isTom(inst) ? 15 : 40; }
double kickOutGain(std::string_view inst, std::string_view mic) {
  const bool tom = isTom(inst);
  if (mic == "inside") return tom ? 1.0 / 400 : 1.0 / 700;
  if (mic == "front") return 1.0 / 24;
  if (mic == "top" && tom) return 1.0 / 440;
  if (mic == "over" && tom) return 1.0 / 100;
  throw std::invalid_argument("no " + std::string(mic) + " mic on the " + std::string(inst));
}
std::string kickMicDefault(std::string_view inst) { return isTom(inst) ? "over" : "inside"; }

/* -------------------------------- strings -------------------------------- */

namespace {
/** How each plucking style holds the string (src/instruments/strings.js HANDS). */
struct Hand {
  double width, angle, time, cap, slip;
  std::optional<double> palm, at, disp;
};
const Hand &handOf(std::string_view style) {
  static const std::map<std::string, Hand, std::less<>> HANDS = {
      {"finger", {0.0264, 0.48, 0.018, 14, 2.6e-3, {}, {}, {}}},
      {"pick", {0.0031, 1.39, 0.0085, 14, 2.65e-5, {}, {}, {}}},
      {"thumb", {0.02, 0.45, 0.02, 12, 2.6e-3, 7, {}, {}}},
      {"slap", {0.018, std::numbers::pi, 0.0012, 40, 0, {}, 0.27, 6e-3}},
      {"pop", {0.01, 0, 0.004, 30, 0, {}, 0.22, 5e-3}},
  };
  const auto it = HANDS.find(style);
  return it == HANDS.end() ? HANDS.at("finger") : it->second;
}
const Hand *handOrNull(std::string_view style) {
  static const std::array<std::string_view, 5> known = {"finger", "pick", "thumb", "slap", "pop"};
  return std::find(known.begin(), known.end(), style) == known.end() ? nullptr : &handOf(style);
}
}  // namespace

const StringsDef &stringsDef(std::string_view inst) {
  static const StringParams BASS = bassDefaults(), GUITAR = guitarDefaults();
  static const StringsDef bass{&BASS, {28, 33, 38, 43}, AmpKind::bass, 0.5, 4.4, "finger", 0.73, 0.67, 0.34, 0.3, 0.25, {0.2, 0.16}, {3e-4, 3e-3}};
  static const StringsDef guitar{&GUITAR, {40, 45, 50, 55, 59, 64}, AmpKind::guitar, 0.28, 0.05, "pick", 0.46, 0.69, 0.25, 0.55, 0.2, {0.16, 0.13},
                                 {2e-4, 4.5e-3}};
  if (inst == "bass") return bass;
  if (inst == "guitar") return guitar;
  throw std::invalid_argument("not a string instrument: " + std::string(inst));
}

TableOpts stringTablesFor(std::string_view inst, const Settings &ui) {
  const StringsDef &d = stringsDef(inst);
  TableOpts o;
  o.pickup = ui.num("pickup", d.pickup);
  o.age = pm::pow(8, ui.num("age", d.age) - d.age);   // 1 (the fitted strings') at its default
  o.action = (0.5 + 2.2 * ui.num("action", d.action)) * 1e-3;   // 0.5 mm (rattles) .. 2.7 mm (clean) at the 12th fret
  return o;
}

AmpKnobs stringAmpFor(std::string_view inst, const Settings &ui) {
  const StringsDef &d = stringsDef(inst);
  return {ui.num("tone", d.tone), ui.num("drive", 0.15), ui.num("mid", 0.5), d.inGain};
}

std::optional<Placed> placeNote(std::string_view inst, int pitch, double hand, int last, const std::vector<bool> &busy,
                                int legato) {
  const StringsDef &d = stringsDef(inst);
  std::optional<Placed> best;
  for (unsigned s = 0; s < d.open.size(); s++) {
    const int fret = pitch - d.open[s];
    if (fret < 0 || fret > d.P->frets || (s < busy.size() && busy[s] && int(s) != legato)) continue;
    // legato: the string already ringing, if the note is within reach on it
    const double cost = std::fabs(fret - hand) - (fret == 0 ? 1.5 : 0) + (int(s) == last ? 0.3 : 0) -
                        (int(s) == legato && std::fabs(fret - hand) <= 7 ? 20 : 0);
    if (!best || cost < best->cost) best = Placed{s, fret, cost};
  }
  return best;
}

Pluck pluckHow(std::string_view inst, const Settings &ui, unsigned s, int fret, double vel) {
  const StringsDef &d = stringsDef(inst);
  std::string style = ui.word("hand", d.hand);
  if (style == "slap") style = s < d.P->strings.size() / 2.0 ? "slap" : "pop";   // the thumb on the low strings, pop the high
  const Hand &H = handOf(style);
  const double L = fretLength(fret, d.P->scale);
  const double x = std::min(H.at ? *H.at : d.where[0] - d.where[1] * ui.num("where", d.spot), 0.8 * L);
  // the force for a displacement that grows with velocity (a ghost note .. dug in), whatever the string
  const double disp = H.disp ? *H.disp * (0.3 + 0.7 * vel) : d.disp[0] + (d.disp[1] - d.disp[0]) * vel * vel;
  const double k = pointStiffness(*d.P, s, L, x);
  Pluck p;
  p.x = x;
  p.width = H.width;
  p.angle = H.angle;
  p.time = H.time * (1.3 - 0.5 * vel);
  p.force = std::min(H.cap, k * disp);
  p.slip = H.slip;
  return p;
}

Pluck pullHow(std::string_view inst, const Settings &ui, unsigned s, int fret) {
  Pluck p = pluckHow(inst, ui, s, fret, 0.35);
  p.angle = 0.3;
  return p;
}

double holdDamp(std::string_view inst, const Settings &ui) {
  const Hand *H = handOrNull(ui.word("hand", stringsDef(inst).hand));
  return (H && H->palm ? *H->palm : 0) + 30 * pm::pow(ui.num("palm", 0), 1.5);
}

const std::map<std::string, Chord, std::less<>> &chords() {
  constexpr std::nullopt_t x = std::nullopt;
  static const std::map<std::string, Chord, std::less<>> C = {
      {"E5", {0, 2, 2, x, x, x}}, {"G5", {3, 5, 5, x, x, x}}, {"A5", {x, 0, 2, 2, x, x}}, {"C5", {x, 3, 5, 5, x, x}},
      {"D5", {x, 5, 7, 7, x, x}}, {"F5", {1, 3, 3, x, x, x}}, {"Em", {0, 2, 2, 0, 0, 0}}, {"G", {3, 2, 0, 0, 0, 3}},
      {"C", {x, 3, 2, 0, 1, 0}},  {"D", {x, x, 0, 2, 3, 2}},  {"Am", {x, 0, 2, 2, 1, 0}},
      {"A7", {x, x, 5, 6, 5, 5}}, {"Am7", {x, x, 5, 5, 5, 5}}, {"D9", {x, 5, 4, 5, 5, 5}}, {"E9", {x, 7, 6, 7, 7, 7}},
      {"A9", {x, 12, 11, 12, 12, 12}},
  };
  return C;
}

const PedalRates &pedalRates() {
  constexpr double TAU = 2 * std::numbers::pi;
  static const PedalRates r{TAU * 12, TAU * 40, TAU * 200, TAU * 25};
  return r;
}

}  // namespace resonant
