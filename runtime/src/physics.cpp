#include "resonant/physics.hpp"

#include <string>

namespace resonant {

namespace {
using D = DrumPhysics;
using S = std::span<double>;
constexpr double KG = 1e4;   // a loss or a stiffness with no natural most

// (src/kick/model.js KICK_DEFAULTS says more of each)
#define ONE(name) [](D &d) -> S { return {&d.P.name, 1}; }, 1
#define SOME(name) [](D &d) -> S { return d.P.name; }, std::tuple_size_v<decltype(KickParams::name)>
const std::vector<PhysicsField> FIELDS = {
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
    {"hitK", "N/m^p", 1e4, 1e13, "how stiff the beater's or stick's touch is", [](D &d) -> S { return {&d.beater.K, 1}; }, 1},
    {"hitP", "", 1, 4, "how that stiffens as it is pressed: force = K x^p", [](D &d) -> S { return {&d.beater.p, 1}; }, 1},
    {"hitLoss", "s/m", 0, 2, "what the touch loses", [](D &d) -> S { return {&d.beater.lam, 1}; }, 1},
    {"speed", "m/s", 0.05, 60, "a full stroke's speed (velocity 1)", [](D &d) -> S { return {&d.speed, 1}; }, 1},
};
#undef ONE
#undef SOME
}  // namespace

const std::vector<PhysicsField> &physicsFields() { return FIELDS; }
const PhysicsField *physicsField(std::string_view id) {
  for (const PhysicsField &f : FIELDS)
    if (f.id == id) return &f;
  return nullptr;
}

std::string physicsKey(const PhysicsField &f, std::size_t i) {
  std::string k = "physics." + std::string(f.id);
  return f.count > 1 ? k + "." + std::to_string(i) : k;
}

DrumPhysics drumPhysics(std::string_view inst, const Settings &ui) {
  DrumPhysics d{kickModelParams(inst, ui), kickBeater(inst, ui.num("hard", 0.8)), kickSpeed(inst, 1)};
  // the microphone placed is the one over the kit: close by the head is another
  const bool close = ui.word("kmic", kickMicDefault(inst)) == "top";
  for (const PhysicsField &f : FIELDS) {
    if (close && f.id == "topMic") continue;
    const std::span<double> at = f.at(d);
    for (std::size_t i = 0; i < at.size(); i++)
      if (const auto v = ui.num(physicsKey(f, i))) at[i] = *v;
  }
  return d;
}

}  // namespace resonant
