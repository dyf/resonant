#include "resonant/physics.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <span>
#include <string>

#include "resonant/json.hpp"
#include "resonant/pmath.hpp"
#include "resonant/spec.hpp"

namespace resonant {

namespace {
/* ---- the drums with two heads: the kick, the toms, the snare ---- */

using D = DrumPhysics;
using S = std::span<double>;
struct DrumField {
  std::string_view id, unit;
  double min, max;
  std::string_view about;
  S (*at)(D &);        // its number, or numbers (none: this drum hasn't it)
  std::size_t count;
};
constexpr double KG = 1e4;   // a loss or a stiffness with no natural most

// (resonant/drum.hpp DrumParams says more of each)
#define ONE(name) [](D &d) -> S { return {&d.P.name, 1}; }, 1
#define SOME(name) [](D &d) -> S { return d.P.name; }, std::tuple_size_v<decltype(DrumParams::name)>
const std::vector<DrumField> DRUM = {
    {"a", "m", 0.05, 0.6, "the heads' radius", ONE(a)},
    {"L", "m", 0.02, 1.5, "the shell's depth", ONE(L)},
    {"sigB", "kg/m2", 0.03, 5, "the struck head's weight", ONE(sigB)},
    {"sigR", "kg/m2", 0.03, 5, "the other head's weight", ONE(sigR)},
    {"HB", "m", 1e-5, 5e-3, "the struck head's thickness", ONE(HB)},
    {"HR", "m", 1e-5, 5e-3, "the other head's thickness", ONE(HR)},
    {"fB", "Hz", 10, 1000, "the struck head's own lowest note in a vacuum (its tension); the air on it brings that down", ONE(fB)},
    {"fR", "Hz", 10, 1500, "the other head's", ONE(fR)},
    {"lugSpread", "share", 0, 0.6, "how unequal the lugs' tensions are (standard deviation over mean)", ONE(lugSpread)},
    {"lugTurn", "rad", -10, 10, "how the drum is turned under the stick and the microphone", ONE(lugTurn)},
    {"t60", "s", 0.01, 60, "the lowest shapes' own decay, 60 dB down, without the air's and the mount's share", ONE(t60)},
    {"t60R", "s", 0, 60, "the other head's (0: the struck one's)", ONE(t60R)},
    {"hfDb", "dB/s", 0, 1e4, "the plastic's loss at 1 kHz: it rises as the square of the pitch", ONE(hfDb)},
    {"hfLevel", "Hz", 20, 2e4, "where that loss levels off", ONE(hfLevel)},
    {"friction", "s", 0, 0.1, "the plastic's friction as a head stretches", ONE(friction)},
    {"mount", "1/s", 0, KG, "what the shell takes, giving on its mount: bouncing, rocking one way and the other", SOME(mount)},
    {"airMass", "share", 0, 1, "how much of the air each shape carries weighs on it", ONE(airMass)},
    {"airLoss", "1/s", 0, 1e5, "what the shell's air loses: at every pitch, and at 1 kHz (rising as its square)", SOME(airLoss)},
    {"pillow", "1/s, 1/s, Hz", 0, KG, "what a pillow takes from the struck head and the other, below its own rate", SOME(pillow)},
    {"portLoss", "1/s", 0, KG, "what the air in the port loses", ONE(portLoss)},
    {"beatX", "m", 0, 0.6, "how far off the centre the beater's face is", ONE(beatX)},
    {"beatRad", "m", 5e-4, 0.1, "the beater's or stick's contact: its radius", ONE(beatRad)},
    {"beaterMass", "kg", 5e-4, 2, "the beater's or stick's weight, as it acts", ONE(beaterMass)},
    {"foot", "N", 0, 1000, "the foot left on the pedal after a stroke", ONE(foot)},
    {"leg", "N s/m", 0, KG, "how the leg gives", ONE(leg)},
    {"back", "m", 1e-4, 0.5, "how far off the head the beater is caught as it bounces back", ONE(back)},
    {"mic", "m", -5, 5, "the inside microphone: across, along, off the struck head", SOME(mic)},
    {"topMic", "radii, m, rad", -10, 10, "the microphone over the head (the kick's inside one): from the axis, up, angle",
     [](D &d) -> S { return d.P.topMic ? S(*d.P.topMic) : S(); }, 3},
    {"micCut", "Hz", 0, 1000, "what the inside microphone loses at the low end: 6 dB down twice over here", ONE(micCut)},
    {"floor", "m, share", 0, 10, "how far under the drum the floor is, and how much of the sound comes back off it", SOME(floor)},
    {"wires", "kg, Hz, m, N/m, s, 1/s, m2/s, share, m", 0, 1e8,
     "the snare wires: their weight, a wire's own note, how far they are pulled past the head, the touch's stiffness and "
     "loss, the wires' own loss and as they bend, how unlike each other they are, their length",
     [](D &d) -> S { return d.P.wires[0] > 0 ? S(d.P.wires) : S(); }, 9},   // (none on a drum without, or with them thrown off)
    {"buzz", "share, N/m, N s/m", 0, 2000, "a buzz: how fast a full one is thrown (of `speed`), how stiffly the fingers hold the stick to the head, how the hand gives",
     [](D &d) -> S { return d.P.buzz[0] > 0 ? S(d.P.buzz) : S(); }, 3},   // (only the snare's stick is pressed)
    {"hitK", "N/m^p", 1e4, 1e13, "how stiff the beater's or stick's touch is", [](D &d) -> S { return {&d.beater.K, 1}; }, 1},
    {"hitP", "", 1, 4, "how that stiffens as it is pressed: force = K x^p", [](D &d) -> S { return {&d.beater.p, 1}; }, 1},
    {"hitLoss", "s/m", 0, 2, "what the touch loses", [](D &d) -> S { return {&d.beater.lam, 1}; }, 1},
    {"speed", "m/s", 0.05, 60, "a full stroke's speed (velocity 1)", [](D &d) -> S { return {&d.speed, 1}; }, 1},
};
#undef ONE
#undef SOME

/* ---- the strings: the bass and the guitar ---- */

using P = StringParams;
struct StringField {
  std::string_view id, unit;
  double min, max;
  std::string_view about;
  std::function<double *(P &, std::size_t)> at;   // its number, or a string's or a resonance's (none: the hands', below)
  enum { one, string, neck, pair } each = one;
};
#define VALUE(x) [](P &p, std::size_t) { return &p.x; }
#define STRING(x) [](P &p, std::size_t i) { return &p.strings[i].x; }, StringField::string
#define NECK(x) [](P &p, std::size_t i) { return &p.necks[i].x; }, StringField::neck
// (resonant/strings.hpp StringParams says more of each)
const std::vector<StringField> STRINGS = {
    {"openHz", "Hz", 20, 1000, "each string's pitch, open", STRING(f)},
    {"tension", "N", 10, 600, "each string's tension", STRING(T)},
    {"stiffness", "", 1e-6, 0.01, "how much each string's own stiffness stretches its overtones (its inharmonicity B)", STRING(B)},
    {"core", "m", 5e-5, 3e-3, "each string's steel core, which is what stretches as it swings", STRING(core)},
    {"pole", "m", 5e-4, 0.02, "how high each string is over the pickups' poles", STRING(pole)},
    {"loss", "1/s", 0, 100, "what a string loses at every pitch", VALUE(s0)},
    {"lossHz", "1/s per Hz", 0, 0.1, "what it loses more, the higher the pitch", VALUE(s1)},
    {"lossOvertone", "1/s per overtone", 0, 20, "the same, by the overtone's number: alike on every string", VALUE(sn)},
    {"lossHz2", "1/s per Hz2", 0, 1e-3, "the same, by the pitch squared", VALUE(s2)},
    {"vertical", "", 0.1, 30, "the losses up and down over those along the body", VALUE(vertical)},
    {"split", "share", 0, 0.05, "how much higher the string swings along the body than up and down", VALUE(split)},
    {"give", "m/N", 1e-9, 1e-5, "how far the bridge gives: the strings ring each other through it", VALUE(give)},
    {"neckHz", "Hz", 5, 5000, "the neck's own resonances, which take from the strings", NECK(f)},
    {"neckQ", "", 0.5, 500, "how sharp they are", NECK(Q)},
    {"neckKg", "kg", 0.01, 1000, "how much of the neck moves with each", NECK(kg)},
    {"pickupNeck", "m", 0.01, 0.4, "the neck pickup, from the bridge", VALUE(pickups.neck)},
    {"pickupBridge", "m", 0.005, 0.4, "the bridge pickup, from the bridge", VALUE(pickups.bridge)},
    {"aperture", "m", 0, 0.1, "how much of a string a pickup hears", VALUE(pickups.aperture)},
    {"offCentre", "m", 0, 0.02, "how far beside the poles' middle the strings are", VALUE(pickups.offCentre)},
    {"blend", "share", 0, 1, "the two pickups: 0 the neck's, 1 the bridge's", nullptr},
    {"coil", "Hz, Q", 0.1, 3e4, "the pickups' coils with the cable: where they ring, and how sharply", nullptr, StringField::pair},
    {"direct", "", 0, 1, "1: no amp, the pickups straight into the recorder", nullptr},
    {"action", "m", 1e-4, 0.01, "how high the strings are over the 12th fret", nullptr},
    {"relief", "m", 0, 5e-3, "the neck's bow", VALUE(relief)},
    {"touch", "1/s", 0, 1e4, "how fast a finger holding a string stills it", VALUE(touch)},
    {"handAt", "m", 0.005, 0.8, "where the string is plucked, from the bridge", nullptr},
    {"handWidth", "m", 0, 0.1, "how much of the string the finger or pick covers", nullptr},
    {"handAngle", "rad", -4, 4, "which way it pulls: 0 up from the body, pi/2 along it", nullptr},
    {"handTime", "s", 1e-4, 0.5, "how long it pulls (a hard stroke 0.8 of it, a soft one 1.3)", nullptr},
    {"handSlip", "s", 0, 0.05, "how long the string takes to slip off it", nullptr},
    {"handDeep", "m", 1e-5, 0.03, "how far a stroke at velocity 1 pulls the string", nullptr},
};
#undef VALUE
#undef STRING
#undef NECK
std::size_t countOf(const StringField &f, const P &p) {
  return f.each == StringField::string ? p.strings.size() : f.each == StringField::neck ? p.necks.size() : f.each == StringField::pair ? 2 : 1;
}

/* ---- the piano ---- */

struct PianoField {
  std::string_view id, unit;
  double min, max;
  std::string_view about;
  S (*at)(PianoParams &);
  std::size_t count;
};
#define ONE(name) [](PianoParams &p) -> S { return {&p.name, 1}; }, 1
#define SOME(name) [](PianoParams &p) -> S { return p.name; }, std::tuple_size_v<decltype(PianoParams::name)>
// (resonant/piano.hpp PianoParams says more of each; three numbers: the lowest key's, middle C's, the highest key's)
const std::vector<PianoField> PIANO = {
    {"spread", "cents", 0, 50, "how unalike a key's two or three strings are tuned (standard deviation)", ONE(spread)},
    {"loss", "1/s", 0, 100, "what a string loses at every pitch", ONE(s0)},
    {"bendLoss", "", 0, 0.1, "the steel's loss where the string bends", ONE(eta)},
    {"stringQ", "", 50, 1e6, "the steel's loss everywhere, as a Q", ONE(Q)},
    {"ends", "", 0, 1, "a string's loss factor in the last millimetres at each end, where it bends most", ONE(ends)},
    {"copper", "", 0.1, 30, "the wound strings' loss over a plain one's", ONE(copper)},
    {"steel", "", 0.01, 30, "how stiffly the strings bend over real piano wire: it stretches their overtones", ONE(steel)},
    {"split", "share", 0, 0.05, "how much higher a string is sideways than up and down", ONE(split)},
    {"lean", "share", 0, 1, "how much of its sideways swing the bridge follows", ONE(lean)},
    {"lever", "share", 0, 1, "how much of the strings' lengthwise pull rocks the bridge", ONE(lever)},
    {"longQ", "", 5, 1e5, "how long the strings ring lengthwise", ONE(longQ)},
    {"behind", "share", 0, 5, "how much the bridge feels the lengths of string behind it", ONE(behind)},
    {"behindLoss", "1/s", 0, 1e3, "what those lose at 2 kHz", ONE(behindLoss)},
    {"hammerKg", "kg", 1e-3, 0.1, "the hammers' weight", SOME(hammerKg)},
    {"felt", "N", 0.01, 1e4, "the felt's push, squeezed by 0.3 mm", SOME(felt)},
    {"feltP", "", 1.2, 6, "how that stiffens as it is squeezed: force = K x^p", SOME(feltP)},
    {"strikeAt", "share", 0.01, 0.5, "where the hammer strikes, of the string's length", SOME(at)},
    {"feltLoss", "s/m", 0, 2, "what the felt loses", ONE(feltLoss)},
    {"width", "m", 0, 0.05, "how much of the string the felt covers at middle C", ONE(width)},
    {"tilt", "share", 0, 1, "how much of the blow goes sideways", ONE(tilt)},
    {"speed", "m/s", 0.05, 20, "a hammer's speed at velocity 1", ONE(speed)},
    {"knock", "N s", 0, 5, "the key's and the action's knock on the frame, at 5 m/s", ONE(knock)},
    {"knockTime", "s", 1e-4, 0.05, "how long that lasts", ONE(knockTime)},
    {"knockAt", "s", 0, 0.1, "how long after the hammer sets off it comes", ONE(knockAt)},
    {"frame", "share", 0, 5, "how much of a hammer's push the frame passes on to the board", ONE(frame)},
    {"damper", "N s/m", 1e-4, 100, "how hard the dampers hold the strings", SOME(damper)},
    {"land", "s", 1e-3, 2, "how long a damper takes to settle on its strings", ONE(land)},
    {"damperAt", "share", 0.01, 0.5, "where the dampers lie, of the strings' length", ONE(damperAt)},
    {"damperLong", "m", 1e-3, 0.2, "how long a damper is", ONE(damperLong)},
    {"board", "m", 0.4, 3, "the soundboard's size: across its bridges' way, and along", SOME(board)},
    {"thick", "m", 3e-3, 0.03, "its thickness", ONE(thick)},
    {"boardStiff", "Pa", 1e9, 1e11, "how stiff it is along the grain, and across with its ribs", SOME(stiff)},
    {"boardKg", "kg/m3", 200, 3000, "its density, with the ribs' and bridges' weight on it", ONE(rho)},
    {"crown", "m", 2, 1e6, "the radius of its crown", ONE(crown)},
    {"rim", "m", 0, 3, "how far round the rim the sound of its underside goes", ONE(rim)},
    {"boardLoss", "", 1e-4, 0.5, "its loss factor", ONE(boardLoss)},
    {"boardLossHz", "1/kHz", 0, 0.1, "what that gains a kHz", ONE(boardLossHz)},
    {"bridgeKg", "kg", 0, 10, "the bridges' own weight, at each of nine places", ONE(bridgeKg)},
    {"bassBridge", "share", 0.02, 0.98, "where the bass bridge lies on the board: under key 1 (across, along), under key 26", SOME(bass)},
    {"longBridge", "share", 0.02, 0.98, "where the long bridge lies: under keys 27, 40 and 88", SOME(tenor)},
    {"mic", "m", -10, 10, "the left microphone: across, along, over the board", SOME(mic)},
    {"micGap", "m", 0, 10, "how far beside it the right one is", ONE(gap)},
};
#undef ONE
#undef SOME

std::vector<PhysicsField> fieldsOf(const InstrumentDef &def) {
  std::vector<PhysicsField> out;
  if (def.kind == "kick")
    for (const DrumField &f : DRUM) out.push_back({f.id, f.unit, f.min, f.max, f.about, f.count});
  else if (def.kind == "piano")
    for (const PianoField &f : PIANO) out.push_back({f.id, f.unit, f.min, f.max, f.about, f.count});
  else if (def.kind == "strings") {
    const P &p = *stringsDef(def.id).P;
    for (const StringField &f : STRINGS)
      if (f.id != "give" || p.give > 0) out.push_back({f.id, f.unit, f.min, f.max, f.about, countOf(f, p)});
  } else if (const Spec *s = spec(def.id))
    for (const PhysicsValue &f : s->physics) out.push_back({f.id, f.unit, f.min, f.max, f.about, 1});
  return out;
}
}  // namespace

const std::vector<PhysicsField> &physicsFields(const InstrumentDef &def) {
  static const std::map<std::string, std::vector<PhysicsField>, std::less<>> all = [] {
    std::map<std::string, std::vector<PhysicsField>, std::less<>> m;
    for (const InstrumentDef &d : instruments()) m[d.id] = fieldsOf(d);
    return m;
  }();
  return all.at(def.id);
}
const PhysicsField *physicsField(const InstrumentDef &def, std::string_view id) {
  for (const PhysicsField &f : physicsFields(def))
    if (f.id == id) return &f;
  return nullptr;
}

std::string physicsKey(const PhysicsField &f, std::size_t i) {
  std::string k = "physics." + std::string(f.id);
  return f.count > 1 ? k + "." + std::to_string(i) : k;
}

DrumPhysics drumPhysics(std::string_view inst, const Settings &ui) {
  DrumPhysics d{drumParams(inst, ui), drumBeater(inst, ui.num("hard", 0.8)), drumSpeed(inst, 1)};
  // the microphone placed is the one over the kit: close by the head is another
  const bool close = ui.word("kmic", drumMicDefault(inst)) == "top";
  for (const DrumField &f : DRUM) {
    if (close && f.id == "topMic") continue;
    const S at = f.at(d);
    for (std::size_t i = 0; i < at.size(); i++)
      if (const auto v = ui.num(physicsKey({f.id, {}, 0, 0, {}, f.count}, i))) at[i] = *v;
  }
  // the kick's one microphone, inside, hears the air where it hears the head: wherever `topMic` puts it, unless `mic` says otherwise
  if (DrumParams &P = d.P; P.direct != 0 && P.topMic && !ui.num("physics.mic.0") && !ui.num("physics.mic.1") && !ui.num("physics.mic.2")) {
    const auto [r, up, angle] = *P.topMic;
    P.mic = {P.a * r * pm::cos(angle), P.a * r * pm::sin(angle), up};
  }
  return d;
}

StringPhysics stringPhysics(std::string_view inst, const Settings &ui) {
  StringPhysics x{*stringsDef(inst).P};
  bool own = false;
  for (const PhysicsField &f : physicsFields(*instrument(inst))) {
    const auto def = std::find_if(STRINGS.begin(), STRINGS.end(), [&](const StringField &s) { return s.id == f.id; });
    if (!def->at) continue;
    for (std::size_t i = 0; i < f.count; i++)
      if (const auto v = ui.num(physicsKey(f, i))) {
        *def->at(x.P, i) = *v;
        own = true;
      }
  }
  // no more modes than play in good time (low, limp strings have the most): the highest go first
  constexpr unsigned most = 1024, row = 256;
  while (own) {
    unsigned all = 0, longest = 0;
    for (unsigned n : modeCounts(x.P)) {
      all += 2 * n;
      longest = std::max(longest, n);
    }
    if (all <= most && longest <= row) break;
    x.P.fmax *= 0.97;
  }
  return x;
}

PianoParams pianoPhysics(std::string_view inst, const Settings &ui) {
  PianoParams p = pianoParams(ui);
  for (const PhysicsField &f : physicsFields(*instrument(inst))) {
    const S at = std::find_if(PIANO.begin(), PIANO.end(), [&](const PianoField &x) { return x.id == f.id; })->at(p);
    for (std::size_t i = 0; i < f.count; i++)
      if (const auto v = ui.num(physicsKey(f, i))) at[i] = *v;
  }
  return p;
}

std::vector<std::vector<double>> physicsNow(const InstrumentDef &def, const Settings &ui) {
  std::vector<std::vector<double>> out;
  if (def.kind == "kick") {
    DrumPhysics d = drumPhysics(def.id, ui);
    for (const DrumField &f : DRUM) {
      const S at = f.at(d);
      out.emplace_back(at.begin(), at.end());
    }
  } else if (def.kind == "strings") {
    P p = stringPhysics(def.id, ui).P;
    const TableOpts t = stringTablesFor(def.id, ui);
    const AmpKnobs amp = stringAmpFor(def.id, ui);
    const std::array<double, 2> coil = coilOf(stringsDef(def.id).amp, amp);
    const StringHand h = stringHand(def.id, ui, 0);
    const std::map<std::string_view, std::vector<double>> rest = {
        {"blend", {t.pickup}},     {"coil", {coil[0], coil[1]}}, {"direct", {amp.direct.value_or(0)}}, {"action", {t.action}},
        {"handAt", {h.at}},        {"handWidth", {h.width}},     {"handAngle", {h.angle}},             {"handTime", {h.time}},
        {"handSlip", {h.slip}},    {"handDeep", {h.deep}}};
    for (const PhysicsField &f : physicsFields(def)) {
      const auto s = std::find_if(STRINGS.begin(), STRINGS.end(), [&](const StringField &x) { return x.id == f.id; });
      if (!s->at) {
        out.push_back(rest.at(f.id));
        continue;
      }
      out.emplace_back();
      for (std::size_t i = 0; i < f.count; i++) out.back().push_back(*s->at(p, i));
    }
  } else if (def.kind == "piano") {
    PianoParams p = pianoPhysics(def.id, ui);
    for (const PianoField &f : PIANO) {
      const S at = f.at(p);
      out.emplace_back(at.begin(), at.end());
    }
  } else if (const Spec *s = spec(def.id))
    for (double v : ownValues(*s, ui.setting(def))) out.push_back({v});
  return out;
}

void putPhysics(const InstrumentDef &def, Settings &s, const Json &values) {
  for (const auto &[k, v] : values.object()) {
    const PhysicsField &f = *physicsField(def, k);
    if (f.count == 1) s.set(physicsKey(f, 0), v.number());
    else
      for (std::size_t i = 0; i < f.count; i++) s.set(physicsKey(f, i), v.array().at(i).number());
  }
}

}  // namespace resonant
