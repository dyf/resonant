// The two-head drum: the kick, the toms and the snare. Its model (the physics as modes, their couplings, the mics) and
// the engine that plays it. In runtime/src: drum_head.cpp, drum_wires.cpp, drum_model.cpp and drum_engine.cpp; and what runs
// every sample, drum_step.cpp and drum_wires_step.cpp.
//
// Two circular membranes (the batter and the resonant head) at the ends of a rigid cylindrical shell, coupled through the
// air inside, with an optional port in the resonant head, radiation into the room, tension modulation (the pitch glides)
// and a beater on a pedal. Everything is modal, in mass-normalised coordinates:
//   heads   in-vacuo modes of a fixed-rim membrane, J_m(j_mn r/a) cos(m theta). For the simpler drum (whole 0) only
//           cos(m theta): the beater and the port lie on the x axis, and nothing there (air, tension, radiation)
//           couples cos to sin.
//   air     pressure modes of the rigid cylinder J_m(s r/a) cos(m theta) cos(p pi z/L), including the uniform mode (the
//           air spring between the heads). With Q_k = (N_k / rho c^2) P_k - B_k a (a the head coordinates, B_k their
//           overlaps with the air mode) the coupled system is symmetric:
//             a'' + w^2 a + sum_k c_k (w_k q_k + c_k . a) = f
//             q_k'' + w_k^2 q_k + w_k (c_k . a) = 0,     c_k = sqrt(rho c^2 / N_k) B_k
//           (q_k mass-normalised Q_k); pressure P_k = sqrt(rho c^2/N_k) (w_k q_k + c_k . a).
//   port    the air plug in the hole: a piston with no stiffness, inertance of the plug.
//   room    passive networks on each face's outward volume velocity (see the kernel).
// Overlap integrals are closed forms. Units SI; times in seconds.
//
// Arithmetic is in double and in this order, with its own hypot and rounding (jsHypot, jsRound), so a model comes out the
// same to the bit wherever the engine is built (test/runtime/kick.test.js).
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

#include "resonant/grid.hpp"

namespace resonant {

/* ------------------------------ Bessel ------------------------------ */

/** J_0..J_M at x (Miller's backward recurrence, normalised with J_0 + 2 J_2 + 2 J_4 + ... = 1): to ~1e-14 for x up to several hundred. */
std::vector<double> besselJAll(double x, unsigned M);
inline double besselJ(unsigned m, double x) { return besselJAll(x, m + 1)[m]; }

/* ------------------------------ model ------------------------------ */

inline constexpr double RHO = 1.21, C_AIR = 343;

/** The drum's physical parameters, SI: by default a 22 x 16 inch kick with Mylar heads. */
struct DrumParams {
  double a = 0.2794, L = 0.4064;
  double sigB = 0.53, sigR = 0.35;                      // areal density: 2-ply 7.5 mil batter, 10 mil resonant head
  double HB = 0.38e-3, HR = 0.254e-3, E = 4.5e9, nu = 0.3;
  double fB = 55, fR = 60;                              // in-vacuo fundamentals of the heads (set their tensions)
  double portR = 0, portX = 0.14;                       // port radius (0: no port) and its distance from the axis
  double fmaxB = 5000, fmaxR = 1500, fmaxCav = 1200;
  double beatX = 0.03, beatRad = 0.03;                  // beater offset from the axis and face radius
  double t60 = 0.8, hfDb = 120;                         // decay of the lowest modes; extra dB/s at 1 kHz (~f^2)
  double cavQ = 1000, portQ = 4;                        // the air in the shell: friction and heat at the walls (a / the 0.1 mm boundary layer); a pillow, far less
  std::vector<double> strikeAt;                         // where strokes may land (fractions of the radius): modes are kept if any excites them (empty: none)
  double keep = 3e-3;                                   // batter modes the beater excites less than this (relative) are left out
  double maxModes = 1200;                               // and at most this many modes in all (the CPU budget)
  double beaterMass = 0.06;                             // kg: the beater (a drumstick's tip acts like ~0.025)
  std::array<double, 3> mic = {0.05, 0, 0.12};          // inside mic: x, y, distance from the batter
  double radOff = 9;                                    // 1/s: what the modes off the axis lose to the room at most (from recorded toms)
  std::optional<std::array<double, 3>> topMic;          // close mic over the batter: [distance from the axis (fraction of a), height (m), angle (rad)]
  double frontDist = 1.0;                               // front mic: distance in front of the resonant head
  // the fuller physics the drums are played with (off here: the NumPy prototype's simpler drum): lugs not quite equally
  // tight, so a head's shapes mix and each sideways one splits in two; the air and the bottom head turned both ways; each
  // shape radiating as it does; the time sound takes from each point of the head to the mic
  double whole = 0;
  double lugSpread = 0, lugTurn = 0;                    // the lugs' tensions: their spread (standard deviation / mean); how the drum is turned (rad)
  std::array<double, 3> mount = {0, 0, 0};              // 1/s: what the shell takes, giving on its mount: bouncing, rocking one way and the other
  double hfLevel = 1000;                                // Hz: the plastic's loss (hfDb, dB/s) rises as f^2 and levels off round here
  double friction = 0;                                  // s: the plastic's friction as the head stretches: tension = stretch + friction d(stretch)/dt
  // the kick's own share of it
  double airMass = 0;                                   // 1: the air each shape carries on its two sides weighs on it (what the coupled air modes leave out)
  double t60R = 0;                                      // s: the bottom head's T60 where it is not the batter's (0: it is)
  double portLoss = 0;                                  // 1/s: the port's air plug (0: from portQ)
  double direct = 0;                                    // 1: topMic is the mic inside the shell: it hears the air's modes up to fmaxCav, the head itself above
  double foot = 0, leg = 0;                             // N, N s/m: the foot left on the pedal after a stroke, and how the leg gives
  double back = 0.01;                                   // m: how far off the head the beater is caught as it bounces back
  double micCut = 0;                                    // Hz: what the inside mic itself loses at the low end, 6 dB down twice over here (0: nothing)
  std::array<double, 2> airLoss = {0, 0};               // 1/s: the shell's air modes: at all pitches, and at 1 kHz (~f^2: the pillow) (0: from cavQ)
  // 1/s, 1/s, Hz: what a pillow against the batter and the bottom head takes. It is soft (a dashpot behind a spring): it
  // drags on motion slower than its own rate, and above it only gives, so the highs ring on
  std::array<double, 3> pillow = {0, 0, 100};
  // the snare's own share of it
  std::array<double, 2> floor = {0, 0};                 // m, share: how far under the bottom head the floor is, and how much of its sound comes back off it to topMic (0: not heard)
  // the snare wires on the bottom head (no weight: none, or thrown off): what they weigh (kg), a wire's own note (Hz), how
  // far the strainer pulls their ends past the head (m), the touch's stiffness (N/m a point) and loss (s), the wires' own
  // losses (1/s; and as they bend, m2/s), how unlike each other they are (share), their length (m)
  std::array<double, 9> wires = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  // a buzz: the stick pressed into the head and left to bounce, on while the other hand's stick strikes. How fast a full one is thrown (of a full stroke's speed), how
  // stiffly the fingers hold it to the head (N/m), how the hand gives (N s/m)
  std::array<double, 3> buzz = {0, 0, 0};
  bool operator==(const DrumParams &) const = default;
};
/** The snare wires: how many, and the points along each that can touch the head. */
inline constexpr unsigned WIRES = 20, POINTS = 28;
inline constexpr unsigned WIRED_MOST = 4096;   // the bottom head's shapes there is room for with wires on it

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
/** The low shapes of a head whose lugs are not equally tight (drum_head.cpp lugShapes). */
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

/** The snare wires on the bottom head (drum_wires.cpp wireModel). */
struct WireModel {
  unsigned QP = 0, NV = 0;           // the points of a quarter, and the combinations of its rows that say them all
  std::array<unsigned, 4> ends{};    // where each class of the bottom head's shapes ends, among all the modes
  std::vector<float> WV, FQ, GG, GS, wc, wp;
  double im = 0, kc = 0, dck = 0, wloss = 0, wbend = 0;
};

struct DrumState;   // runtime/src/drum_state.hpp
struct DrumModel {
  DrumParams P;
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
  // the snare once its wires lie still (DrumEngine::settle), and the settings it was stilled with
  struct Settled {
    std::array<double, 5> with;
    std::shared_ptr<const DrumState> state;
  };
  mutable std::shared_ptr<const Settled> settled;
};

/** The model the engine runs, at simulation rate fs. */
std::shared_ptr<const DrumModel> drumModel(const DrumParams &p, double fs = 48000);

/**
 * Where a stroke lands: the batter modes' weights for a stroke at fraction f of the radius from the centre, at angle phi.
 * With even lugs the heads, the shell and the air are symmetric about the axis, so only the distance matters to the sound
 * (the angle turns the picture, and the kick's inside mic and port a little: left out); the shapes uneven lugs make stay
 * where they are, so there the angle matters. Cached per 1/40 of the radius and 1/64 turn.
 */
std::shared_ptr<const std::vector<float>> strikeWeights(const DrumModel &model, double f, double phi = 0);
/** The close mic's weights (TOP then TOS, 2 M) after a stroke at angle phi (nullptr without a close mic; cached per 1/64 turn). */
std::shared_ptr<const std::vector<float>> micWeights(const DrumModel &model, double phi);

/** The batter's low modes on a display grid: model mode indices, and count x NI shapes. */
struct DrumDisplay {
  std::vector<std::int32_t> idx;
  std::vector<float> basis;
};
DrumDisplay drumDisplay(const DrumModel &model, const Grid &grid, double fmax = 500);

/** A drum's model and its display. Natively the last few made are kept (as many as a kit has drums, and one more): the
 *  same drum again, as in each render of a fit's strokes, is not worked out again. From any thread. */
struct DrumMade {
  std::shared_ptr<const DrumModel> model;
  std::shared_ptr<const DrumDisplay> display;
};
DrumMade drumMade(const DrumParams &p, double fs, const Grid &grid, double fmax);

/* ------------------------------ engine ------------------------------ */

/** Contact law F = K delta^p (1 + lam delta'). */
struct Beater {
  double K, p, lam;
};
/** The outside channel: the front mic's gain (1: as the model says) and the close mic's. */
struct Outside {
  double front = 1, top = 0;
};

class DrumEngine {
 public:
  DrumEngine();
  ~DrumEngine();
  /** A copy that runs on by itself, for looking ahead without touching this one. */
  DrumEngine(const DrumEngine &o);
  DrumEngine &operator=(const DrumEngine &) = delete;
  bool ready() const { return bool(model_); }
  unsigned count() const { return model_ ? model_->M : 0; }

  /** Load (or replace, keeping the motion of the modes both share). */
  void setModel(std::shared_ptr<const DrumModel> m);
  /** The same drum built again, at another rate say: all of its motion goes on, the mics' too. */
  void rebuild(std::shared_ptr<const DrumModel> m);
  void setBeater(const Beater &b);
  void setKin(std::span<const float> w);
  void setTop(std::span<const float> w);   // TOP then TOS (micWeights)
  void setOutside(const Outside &o);

  /** The beater leaves the pedal at v m/s; hold > 0 keeps pushing it (N); buzz: pressed, and left to bounce (DrumParams::buzz).
   *  Takes effect at the next run. */
  void stroke(double v, double hold = 0, bool buzz = false);
  void release();
  bool holding() const;
  void reset();

  /** n samples at the inside and front mics (Pa), valid until the next run. */
  std::pair<std::span<const float>, std::span<const float>> run(unsigned n);
  /** Batter displacement on the display grid's inside cells (out: NI). */
  void field(const DrumDisplay &display, std::span<float> out) const;
  /** Contact force (N) and the beater's position (m, positive into the head). */
  std::pair<double, double> beaterState() const;

  /** N: a beater pressed no harder than this only rests on the head under the foot; the drum may fall silent. */
  double leaning() const { return model_ ? 2 * model_->P.foot : 0; }

  /** Its state's arrays and numbers by name, for a picture of it (resonant/sim.hpp Inspection). */
  void show(std::map<std::string, std::vector<float>> &arrays, std::map<std::string, double> &values) const;

 private:
  std::vector<float> mic() const;   // the close mic's weights as they stand
  bool snare() const { return model_ && (model_->wires || model_->floorDelay > 0); }
  void settle();                     // the wires laid on the head, and still
  std::shared_ptr<const DrumState> still_;   // as it was once they were
  std::shared_ptr<const DrumModel> model_;
  std::unique_ptr<DrumState> s_;
  struct Touch {   // of the beater, at the next run's start
    bool stroke;
    double v = 0, hold = 0;
    bool buzz = false;
  };
  std::vector<Touch> touches_;
  Outside outside_;
  std::optional<Beater> beater_;
  std::vector<float> inside_, front_;
};

}  // namespace resonant
