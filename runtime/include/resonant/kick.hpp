// The two-head drum, kick and toms (docs/native.md, step 3, module 6; src/kick, src/parts/drum2.js): the model
// (head modes from Bessel zeros, the air in the shell, the port, the room, the beater, the mics) and the engine
// that plays it on the drum2 assembly.
//
// Arithmetic is in double in the JavaScript's order (and its Math.hypot's and Math.round's), so the model comes
// out the same (test/runtime/kick.test.js).
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "resonant/assembly.hpp"
#include "resonant/grid.hpp"

namespace resonant {

/* ------------------------------ Bessel ------------------------------ */

/** J_0..J_M at x (Miller's backward recurrence; src/kick/bessel.js). */
std::vector<double> besselJAll(double x, unsigned M);
inline double besselJ(unsigned m, double x) { return besselJAll(x, m + 1)[m]; }

/* ------------------------------ model ------------------------------ */

inline constexpr double RHO = 1.21, C_AIR = 343;

/** The drum's physical parameters, SI (src/kick/model.js KICK_DEFAULTS: a 22 x 16 inch kick with Mylar heads). */
struct KickParams {
  double a = 0.2794, L = 0.4064;
  double sigB = 0.53, sigR = 0.35;
  double HB = 0.38e-3, HR = 0.254e-3, E = 4.5e9, nu = 0.3;
  double fB = 55, fR = 60;
  double portR = 0, portX = 0.14;
  double fmaxB = 5000, fmaxR = 1500, fmaxCav = 1200;
  double beatX = 0.03, beatRad = 0.03;
  double t60 = 0.8, hfDb = 120;
  double cavQ = 1000, portQ = 4;
  std::vector<double> strikeAt;   // where strokes may land (fractions of the radius); empty: none
  double keep = 3e-3;
  double maxModes = 1200;
  double beaterMass = 0.06;
  std::array<double, 3> mic = {0.05, 0, 0.12};
  double radOff = 9;    // 1/s: the modes off the axis radiate at most this (src/kick/model.js)
  std::optional<std::array<double, 3>> topMic;   // [distance from the axis / a, height, angle]
  double frontDist = 1.0;
  // the fuller physics the kick and toms are played with (src/kick/model.js KICK_DEFAULTS whole): uneven lugs, every shape both ways, radiation
  // shape by shape, the travel time to the mic; what the mount takes; the plastic's loss and friction
  double whole = 0, lugSpread = 0, lugTurn = 0;
  std::array<double, 3> mount = {0, 0, 0};
  double hfLevel = 1000, friction = 0;
  // the kick's own share of it: the air's weight on each shape, the bottom head's own T60, the port's and the air's
  // losses, and topMic as the mic inside the shell (src/kick/model.js)
  double airMass = 0, t60R = 0, portLoss = 0, direct = 0, foot = 0, leg = 0, back = 0.01, micCut = 0;
  std::array<double, 2> airLoss = {0, 0};
  std::array<double, 3> pillow = {0, 0, 100};
  // the snare's own: the floor under it (m down, what share comes back off it) and its wires (kg, Hz, m, N/m, s, 1/s, m2/s, share, m)
  std::array<double, 2> floor = {0, 0};
  std::array<double, 9> wires = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  bool operator==(const KickParams &) const = default;
};
/** The snare wires: how many, and the points along each (src/kick/model.js). */
inline constexpr unsigned WIRES = 20, POINTS = 28;

/** A head mode: J_m(j r/a) cos(m theta) (sg 1: sin) on head 0 (batter) or 1 (resonant). */
struct HeadMode {
  int head;
  unsigned m;
  double j, w, norm, Jm1, kin, reach, lam, vol;
  int sg = 0;
};
/** An air mode of the shell: J_m(s r/a) cos(m theta) (sg 1: sin) cos(p pi z/L). */
struct AirMode {
  unsigned m;
  double s;
  unsigned p;
  double w, Js, sk;
  int sg = 0;
};
/** The low shapes of a head whose lugs are not equally tight (src/kick/model.js lugShapes). */
struct LugShapes {
  struct Shape {
    unsigned m;
    double j;
    int sg;
  };
  std::vector<Shape> shapes;                 // the even head's
  std::vector<double> V;                     // rows: the uneven head's shapes in them
  std::vector<double> lam, jj;               // (w a / c)^2, and j^2 as the stretch sees it
  std::array<std::vector<double>, 3> axi;    // how much of each is m = 0, m = 1 along x, m = 1 along y
};

/** The snare wires on the bottom head (src/kick/model.js wireModel). */
struct WireModel {
  unsigned QP = 0, NV = 0;           // the points of a quarter, and the combinations of its rows that say them all
  std::array<unsigned, 4> ends{};    // where each class of the bottom head's shapes ends, among all the modes
  std::vector<float> WV, FQ, GG, GS, wc, wp;
  double im = 0, kc = 0, dck = 0, wloss = 0, wbend = 0;
};

struct KickModel {
  KickParams P;
  double fs, h;
  unsigned M, Mb, Mr;
  bool port;
  unsigned NC;
  std::vector<float> A1, A2, K1, K2, UD, UDH, LAM, KIN, VOL, W, TOP0, TOS0, TOP, TOS;   // M each
  std::vector<float> CW, B1, B2, CUDH, OUT;                                  // NC each
  std::vector<std::int32_t> rowPtr, col;                                     // the air coupling, by air mode
  std::vector<float> val;
  double betaB, betaR, stretch;
  struct { double Mm, Rm, Mf, Rf, Cf; } room;
  double beaterMass;
  struct { double delay, gain; } front;
  double floorDelay = 0;
  std::optional<WireModel> wires;
  std::vector<std::string> ids;   // each mode's identity, to carry motion over a retuning
  std::vector<HeadMode> kept;
  std::vector<AirMode> cav;
  std::shared_ptr<const LugShapes> lugs;   // the first of kept are its even shapes, the first modes its uneven ones

  // caches (strikeWeights, micWeights)
  mutable std::mutex cacheLock;
  mutable std::map<double, std::shared_ptr<const std::vector<float>>> strikeCache;
  mutable std::map<int, std::shared_ptr<const std::vector<float>>> micCache;
  // the snare's assembly once its wires lie still (KickEngine::settle), and the settings it was stilled with
  struct Settled {
    std::array<double, 5> with;
    std::vector<std::uint32_t> block;
  };
  mutable std::shared_ptr<const Settled> settled;
};

/** The model the engine runs, at simulation rate fs. */
std::shared_ptr<const KickModel> kickModel(const KickParams &p, double fs = 48000);

/** The batter modes' weights for a stroke at fraction f of the radius, at angle phi (cached per 1/40 and 1/64 turn). */
std::shared_ptr<const std::vector<float>> strikeWeights(const KickModel &model, double f, double phi = 0);
/** The close mic's weights (TOP then TOS, 2 M) after a stroke at angle phi (nullptr without a close mic; cached per 1/64 turn). */
std::shared_ptr<const std::vector<float>> micWeights(const KickModel &model, double phi);

/** The batter's low modes on a display grid: model mode indices, and count x NI shapes. */
struct KickDisplay {
  std::vector<std::int32_t> idx;
  std::vector<float> basis;
};
KickDisplay kickDisplay(const KickModel &model, const Grid &grid, double fmax = 500);

/** A drum's model and its display. Natively the last few made are kept (as many as a kit has drums, and one more): the
 *  same drum again, as in each render of a fit's strokes, is not worked out again. From any thread. */
struct DrumMade {
  std::shared_ptr<const KickModel> model;
  std::shared_ptr<const KickDisplay> display;
};
DrumMade drumMade(const KickParams &p, double fs, const Grid &grid, double fmax);

/* ------------------------------ engine ------------------------------ */

/** The model as its assembly's model: drum2's, or with a floor or wires snare2's (src/parts/drum2.js). */
AsmModel drum2Model(const KickModel &m);

/** Contact law F = K delta^p (1 + lam delta'). */
struct Beater {
  double K, p, lam;
};
/** The outside channel: the front mic's gain (1: as the model says) and the close mic's. */
struct Outside {
  double front = 1, top = 0;
};

class KickEngine {
 public:
  KickEngine() = default;
  /** A copy that runs on by itself (its own assembly), for looking ahead without touching this one. */
  KickEngine(const KickEngine &o);
  KickEngine &operator=(const KickEngine &) = delete;
  bool ready() const { return bool(model_); }
  unsigned count() const { return model_ ? model_->M : 0; }

  /** Load (or replace, keeping the motion of the modes both share). */
  void setModel(std::shared_ptr<const KickModel> m);
  /** The same drum built again, at another rate say: all of its motion goes on, the mics' too. */
  void rebuild(std::shared_ptr<const KickModel> m);
  void setBeater(const Beater &b);
  void setKin(std::span<const float> w);
  void setTop(std::span<const float> w);   // TOP then TOS (micWeights)
  void setOutside(const Outside &o);

  /** The beater leaves the pedal at v m/s; hold > 0 keeps pushing it (N). Takes effect at the next run. */
  void stroke(double v, double hold = 0);
  void release();
  bool holding() const;
  void reset();

  /** n samples at the inside and front mics (Pa), valid until the next run. */
  std::pair<std::span<const float>, std::span<const float>> run(unsigned n);
  /** Batter displacement on the display grid's inside cells (out: NI). */
  void field(const KickDisplay &display, std::span<float> out) const;
  /** Contact force (N) and the beater's position (m, positive into the head). */
  std::pair<double, double> beaterState() const;

  /** N: a beater pressed no harder than this only rests on the head under the foot; the drum may fall silent. */
  double leaning() const { return model_ ? 2 * model_->P.foot : 0; }

  Assembly &assembly() { return *c_; }

 private:
  std::vector<float> mic() const;   // the close mic's weights as they stand
  bool snare() const { return model_ && (model_->wires || model_->floorDelay > 0); }
  void settle();                     // the wires laid on the head, and still
  std::vector<std::uint32_t> still_;   // the assembly's block once they are
  std::shared_ptr<const KickModel> model_;
  std::unique_ptr<Assembly> c_;
  std::vector<AsmEventAt> events_;
  Outside outside_;
  std::optional<Beater> beater_;
  std::vector<float> inside_, front_;
};

}  // namespace resonant
