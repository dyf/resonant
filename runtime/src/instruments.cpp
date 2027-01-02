#include "resonant/instruments.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "resonant/physics.hpp"
#include "resonant/json.hpp"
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
  if (inst == "kick" || inst == "snare") return false;
  throw std::invalid_argument("not a kick, tom or snare: " + std::string(inst));
}
bool isSnare(std::string_view inst) { return inst == "snare"; }
/**
 * The snare drum: a tom's two heads, shell and air at a 14" snare's size, its thin bottom head with 20 steel wires lying
 * across it. Fitted to a recorded snare (Virtuosity Drums) struck hard and softly, with its wires on and thrown off: one
 * drum for all four; the stick, its speed, the mic and the floor too.
 */
DrumParams snareParams(const Settings &ui) {
  DrumParams P;
  const double damp = ui.num("damp", NAN);
  const bool on = ui.num("snares", 1) > 0;
  const double a = 0.1686;
  P.a = a;
  P.L = 0.09558;
  P.sigB = 0.5576;
  P.sigR = 0.07696;
  P.HB = 0.0002166;
  P.HR = 5.671e-05;
  P.whole = 1;
  P.lugSpread = 0.2666;
  P.lugTurn = 5.13;
  P.mount = {0.4917, 40, 0.797};
  P.airMass = 1;
  P.fB = 262.7 * pm::pow(1.889, ui.num("tension", NAN) - 0.55);
  P.fR = P.fB * 1.391 * pm::pow(1.5, ui.num("reso", 0.5) - 0.5);
  P.t60 = 6.835 * pm::pow(0.04, damp);
  P.hfDb = 345.4 * pm::pow(10, damp);
  P.hfLevel = 4269;
  P.friction = 7.878e-05;
  P.portR = 0;
  P.beatX = a * 0.264;
  P.beatRad = 0.008937;
  P.beaterMass = 0.01374;
  P.strikeAt = {0.05, 0.3, 0.55, 0.8, 0.92};
  P.fmaxB = 14000;
  P.fmaxR = on ? 17000 : 4000;
  P.fmaxCav = 2000;
  P.maxModes = 4000;
  P.mic = {a / 3, 0, 0.1};
  P.frontDist = 1;
  if (ui.word("kmic", "over") == "top") P.topMic = std::array<double, 3>{0.75, 0.06, 2.2};
  else P.topMic = std::array<double, 3>{2.777, 0.8429, 0};   // over the kit
  // the wires and the floor by fit snare-hiss, then a harder floor and tighter wires (0.70 and 28.6 Hz there) for the hiss of recorded rolls
  P.floor = {0.5622, 0.9};
  if (on) P.wires = {0.02895, 38 * pm::pow(4, ui.num("wires", 0.5) - 0.5), 2.476e-05, 3.521e+04, 9.552e-07, 1.624, 0.000605, 0.4947, 0.2778};
  // from the same drum's recorded buzzes: how loud a full one is, how they fade, and bounces 47 ms apart (theirs: about 50). The fit
  // alone took 38 N/m, bounces 56 ms apart, which a roll's strokes fall in with, so that it pulsed where the recorded rolls don't
  P.buzz = {0.58, 60, 0.003};
  return P;
}
/**
 * The toms' heads, fitted to recorded toms (Virtuosity Drums, a high and a low one, each struck hard and softly; the stick,
 * its speed and the mic too): the heads (kg/m2, m), the plastic's loss (dB/s, levelling off at Hz) and friction (s), what
 * the mount takes (1/s), how the drum is turned (rad) and
 * how unlike its lugs are, and how long the plastic alone would ring at the bottom (s), and how the
 * bottom head was tuned, against what its control says.
 */
struct TomHeads {
  double sigB, sigR, HB, HR, hfDb, hfLevel, friction;
  std::array<double, 3> mount;
  double lugTurn, lugSpread, t60, bottom;
};
constexpr TomHeads HIGH{0.5973, 0.3316, 0.0002488, 0.0002188, 393.7, 3787, 0.0001853, {0.1808, 3.453, 0.6793}, 0.8689, 0.245, 8.347, 0.9726};
constexpr TomHeads LOW{0.597, 0.374, 0.00026, 0.000167, 154.0, 1670.0, 0.0022, {0.0, 3.63, 3.15}, 0.913, 0.25, 6.0, 1.0};
struct TomSize {
  double d, L, f0, f1;   // diameter, depth (inches); batter fundamental range in vacuo (Hz)
  TomHeads heads;
  std::array<double, 3> over;   // where the mic over the kit is to it: m from its axis, m up, angle
};
constexpr std::array<double, 3> OVER_HIGH{0.458, 0.417, 0.05}, OVER_LOW{0.281, 0.379, 0.737};
const TomSize &tomSize(double size) {
  static const std::map<double, TomSize> SIZES = {
      {10, {10, 8, 108.3, 268.3, HIGH, OVER_HIGH}}, {12, {12, 7.417, 86.67, 216.7, HIGH, OVER_HIGH}}, {14, {14, 12.3, 70, 170, LOW, OVER_LOW}}, {16, {16, 16, 52, 135, LOW, OVER_LOW}}};
  const auto it = SIZES.find(size);
  if (it == SIZES.end()) throw std::invalid_argument("no tom of size " + std::to_string(size));
  return it->second;
}
}  // namespace

DrumParams drumParams(std::string_view inst, const Settings &ui) {
  if (isSnare(inst)) return snareParams(ui);
  DrumParams P;
  const double tension = ui.num("tension", NAN), damp = ui.num("damp", NAN);
  if (!isTom(inst)) {
    // the drum, its pillow and its pedal were fitted to a recorded kick heard from inside and out (Naked Drums, Wilkinson
    // Audio, CC-BY 4.0: two hard strokes), one set of values for both strokes and mics; its muffling was 0.45
    const double port = ui.num("port", 6.7), pillow = pm::pow(damp / 0.45, 2);   // how much the pillow takes, by the area it covers
    P.a = 0.2547;
    P.L = 0.3767;
    P.sigB = 0.3023;
    P.sigR = 0.3114;
    P.HB = 0.0004037;
    P.HR = 0.00035;
    P.whole = 1;
    P.lugSpread = 0.2846;
    P.lugTurn = 3.01;
    P.mount = {65.7, 0.8374, 0.2177};
    P.airMass = 1;
    P.fB = 95.166 * pm::pow(2, tension);   // batter in vacuo 95-190 Hz; the air on it lowers it
    P.fR = P.fB * pm::pow(2, 1.5 * ui.num("reso", 0.24));   // the front head up to an octave and a half either way
    // the pillow lies on the heads, so they lose more to it the more of it there is, and it stops the air moving
    P.t60 = 6.9 / (6 + 46.87 * pillow);
    P.t60R = 3.473;
    P.pillow = {26.35 * pillow, 4.924 * pillow, 176.5};
    P.airLoss = {10 + 1064 * pillow, 1747 * pillow};
    P.hfDb = 45.92;   // the plastic's own losses
    P.hfLevel = 817.6;
    P.friction = 0.0001494;
    P.portR = port == 4 ? 0.0508 : port == 6.7 ? 0.085 : 0;   // the hole's diameter in inches -> its radius in m
    P.portX = 0.137;
    P.portLoss = 89.1;
    P.beaterMass = 0.2345;
    P.beatX = 0.005093;
    P.beatRad = 0.02436;
    P.strikeAt = {0.02, 0.35, 0.65};   // the beater may be set anywhere from the centre out
    // the foot stays on the pedal: it catches the beater as it comes back, and leans it on the head
    P.foot = 39.87;
    P.leg = 1.311;
    P.back = 0.02599;
    P.direct = 1;   // the mic inside, 17 cm off the batter
    P.topMic = std::array<double, 3>{0.09701, 0.1725, 3.163};
    P.micCut = 42.12;
    P.fmaxB = 14000;
    P.fmaxR = 2500;
    P.fmaxCav = 1500;
    P.maxModes = 1200;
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
  P.lugSpread = H.lugSpread;
  P.fB = s.f0 * pm::pow(s.f1 / s.f0, tension);
  P.fR = P.fB * H.bottom * pm::pow(2, 0.5 * ui.num("reso", 0));
  P.t60 = H.t60 * pm::pow(0.04, damp);
  P.hfDb = H.hfDb * pm::pow(10, damp);
  P.portR = 0;
  P.beatX = a * 0.239;
  P.beatRad = 0.013;   // the stick's tip: what it covers, and as heavy as it acts
  P.beaterMass = 0.0146;
  P.strikeAt = {0.05, 0.3, 0.55, 0.8, 0.92};   // the stick may land anywhere: keep the modes any of these reach
  P.fmaxB = 8000;
  P.fmaxR = 2500;
  P.fmaxCav = 2000;
  P.maxModes = 1200;   // (a slack 16" head with 700 lost its ring at 4 kHz)
  P.mic = {a / 3, 0, 0.1};
  P.frontDist = 1;
  if (ui.word("kmic", "over") == "top") P.topMic = std::array<double, 3>{0.75, 0.06, 2.2};
  else P.topMic = std::array<double, 3>{s.over[0] / a, s.over[1], s.over[2]};
  return P;
}

// the toms' and the snare's stick, a felt mallet (soft) to a wooden tip (stiff, quick; the snare's recorded one was at 0.8);
// the kick's beater, felt (soft, gradual) to plastic (stiff)
Beater drumBeater(std::string_view inst, double hard) {
  if (isSnare(inst))
    return {pm::exp((1 - hard / 0.8) * pm::log(2e7) + (hard / 0.8) * pm::log(5.836e+09)), 2.3 - 0.9081 * std::min(hard, 0.8), 0.265 - 0.2669 * std::min(hard, 0.8)};
  if (isTom(inst))
    return {pm::exp((1 - hard) * pm::log(2e7) + hard * pm::log(1740000000.0)), 2.352 - 0.43 * hard, 0.265 - 0.16 * hard};
  return {pm::exp((1 - hard) * pm::log(1e8) + hard * pm::log(1.24e+10)), 2.3 - 0.8933 * hard, 0.1 * pm::pow(0.1216, hard)};
}
double drumSpeed(std::string_view inst, double vel) { return (isSnare(inst) ? 8.611 : isTom(inst) ? 10.0 : 8.577) * vel; }
double drumHold(std::string_view inst) { return isTom(inst) || isSnare(inst) ? 15 : 40; }
// Pa -> output units: about the drum's level for a full stroke
double drumOutGain(std::string_view inst, std::string_view mic) {
  const bool tom = isTom(inst) || isSnare(inst);
  if (mic == "inside") return tom ? 1.0 / 400 : 1.0 / 1000;
  if (mic == "front") return tom ? 1.0 / 24 : 1.0 / 30;
  if (mic == "top" && tom) return 1.0 / 440;
  if (mic == "over" && tom) return 1.0 / 100;
  throw std::invalid_argument("no " + std::string(mic) + " mic on the " + std::string(inst));
}
std::string drumMicDefault(std::string_view inst) { return isTom(inst) || isSnare(inst) ? "over" : "inside"; }

/* -------------------------------- strings -------------------------------- */

namespace {
/**
 * How each plucking style holds the string: width (m), angle from the vertical, how long it pulls (s), force cap (N), how
 * long the string takes to slip off it (s); the palm resting on the strings at the bridge (1/s); where (m from the bridge)
 * and how far (m), where the style says. The fingers' and the pick's fitted to recordings (docs/instruments.md).
 */
struct Hand {
  double width, angle, time, cap, slip;
  std::optional<double> palm, at, disp;
};
const Hand &handOf(std::string_view style) {
  static const std::map<std::string, Hand, std::less<>> HANDS = {
      {"finger", {0.0264, 0.48, 0.018, 14, 2.6e-3, {}, {}, {}}},
      {"pick", {0.0031, 1.39, 0.0085, 14, 2.65e-5, {}, {}, {}}},   // mostly along the body: pushed at the frets, every note rattles
      {"thumb", {0.02, 0.45, 0.02, 12, 2.6e-3, 7, {}, {}}},
      // slap: the thumb strikes the low strings down onto the frets over the end of the neck; pop: a finger hooks a high
      // string up and lets it snap back onto them. Both hard and short, so the string rattles on the frets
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
  o.pickup = ui.num("physics.blend", o.pickup);
  o.action = ui.num("physics.action", o.action);
  return o;
}

AmpKnobs stringAmpFor(std::string_view inst, const Settings &ui) {
  const StringsDef &d = stringsDef(inst);
  return {ui.num("tone", d.tone), ui.num("drive", 0.15), ui.num("mid", 0.5), d.inGain, ui.num("physics.direct"), ui.num("physics.coil.0"),
          ui.num("physics.coil.1")};
}

// the strings that can play it (fret 0 to the last), not one holding another note, the one nearest the hand's position (the
// last fret played), preferring open strings a little and the string just played less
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

StringHand stringHand(std::string_view inst, const Settings &ui, unsigned s) {
  const StringsDef &d = stringsDef(inst);
  std::string style = ui.word("hand", d.hand);
  if (style == "slap") style = s < d.P->strings.size() / 2.0 ? "slap" : "pop";   // the thumb on the low strings, pop the high
  const Hand &H = handOf(style);
  return {ui.num("physics.handWidth", H.width),
          ui.num("physics.handAngle", H.angle),
          ui.num("physics.handTime", H.time),
          ui.num("physics.handSlip", H.slip),
          ui.num("physics.handAt", H.at ? *H.at : d.where[0] - d.where[1] * ui.num("where", d.spot)),
          ui.num("physics.handDeep", H.disp ? *H.disp : d.disp[1]),
          H.cap,
          H.disp.has_value()};
}

Pluck pluckHow(std::string_view inst, const Settings &ui, unsigned s, int fret, double vel) {
  const StringsDef &d = stringsDef(inst);
  const StringHand H = stringHand(inst, ui, s);
  const StringParams P = stringPhysics(inst, ui).P;
  const double L = fretLength(fret, P.scale);
  const double x = std::min(H.at, 0.8 * L);
  // the force for a displacement that grows with velocity (a ghost note .. dug in), whatever the string
  const double disp = H.strikes ? H.deep * (0.3 + 0.7 * vel) : d.disp[0] + (H.deep - d.disp[0]) * vel * vel;
  const double k = pointStiffness(P, s, L, x);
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
  static const PedalRates r{TAU * 12, TAU * 40, TAU * 37.4, TAU * 25};
  return r;
}

/* ------------------------------ the piano ------------------------------ */

PianoParams pianoParams(const Settings &ui) {
  PianoParams P;
  const auto way = [&](const char *id, double def, double most) { return pm::pow(most, 2 * (ui.num(id, def) - def)); };   // 1 at its default
  // the hammers' felt, as a voicer leaves it: pricked soft, or lacquered and worn hard (which also stiffens faster)
  const double hard = ui.num("hammers", 0.5) - 0.5;
  for (unsigned i = 0; i < 3; i++) {
    P.felt[i] *= pm::pow(4, 2 * hard);
    P.feltP[i] += 0.6 * hard;
  }
  const double loose = ui.num("unisons", 0.25) / 0.25;
  P.spread *= loose * loose * loose;   // to ten cents: a bar-room piano
  const double old = way("age", 0.25, 4);
  P.eta *= old;
  P.Q /= old;
  P.steel *= way("stretch", 0.5, 4);
  for (double &d : P.damper) d *= way("dampers", 0.5, 8);
  const double size = way("size", 0.5, 1.25);
  for (double &d : P.board) d *= size;
  P.thick *= way("board", 0.5, 1.4);
  P.mic[2] *= way("height", 0.5, 4);
  return P;
}

Value valueOf(const Json &v) {
  if (v.isNumber()) return v.number();
  if (v.isString()) return v.string();
  if (v.isBool()) return v.boolean() ? 1.0 : 0.0;
  throw std::invalid_argument("a setting must be a number, a word or true/false");
}

}  // namespace resonant
