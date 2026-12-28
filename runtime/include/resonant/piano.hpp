// The grand piano: its physical values, its soundboard as the microphones hear it, and the engine that plays it.
//
//   hammers   a felt-covered weight flies at its strings; the felt's push grows as a power of its squeeze (and loses on
//             the way), found within the step, so it is stable at any rate
//   strings   one to three stiff strings a key, each as its modes in two directions (up and down, sideways). All 88 keys'
//             strings are on the bridges all the time: the ones not struck ring along. A key that is not being played has its
//             strings lumped as one, going up and down; a stroke takes them apart, and once silent they are lumped again
//   bridges   two rows of nodes on the soundboard, straight between: a key's strings pull on the two nodes beside them, and
//             the lengths behind the bridge ring too. Strings and board are joined by one small linear system a step
//   board     an orthotropic spruce plate, its edge clamped to the rim, crowned (Warburton's modes)
//   sound     each mode as two microphones over the strings hear it at its own pitch (Rayleigh), less what comes round the rim
//             from the underside
//   dampers   felt lying across the strings of keys 1 to 68, by how much of each overtone moves under it; the pedals
// Units SI; times in seconds. Its values were fitted to recordings (fit/piano.py), its strings measured on them (fit/piano_wires.py).
#pragma once
#include <array>
#include <memory>
#include <span>
#include <vector>

namespace resonant {

inline constexpr unsigned PIANO_KEYS = 88, PIANO_LOW = 21;   // PIANO_LOW: the lowest key's MIDI note (A0)

/** Three values along the keyboard: the lowest key's, middle C's, the highest key's (a smooth line through their logarithms). */
using AlongKeys = std::array<double, 3>;

/** A piano's physical values: by default a Yamaha C5 as fitted to its recordings (Salamander Grand Piano). */
struct PianoParams {
  // the strings (their pitches, lengths and weights: src/piano_wires.inc)
  double spread = 0.15262;                       // cents: how unalike a key's two or three strings are tuned (standard deviation)
  double s0 = 0.035762;                          // 1/s: what a string loses at every pitch
  double eta = 3.6177e-4, Q = 5523.6;            // the steel's loss where the string bends; everywhere
  double steel = 1;                              // how stiffly the strings bend over real piano wire: it stretches their overtones
  double copper = 1.0835;                        // the wound strings' loss over a plain one's
  double split = 3.4586e-4, lean = 0.47481;      // sideways: how much higher it is, and how much of it the bridge follows
  double lever = 0.062544, longQ = 549.66;       // the strings' lengthwise pull: how much of it rocks the bridge, and its Q
  double behind = 1.4746, behindLoss = 2.4011;   // the lengths behind the bridge: how much the bridge feels them; 1/s at 2 kHz
  // the hammers
  AlongKeys hammerKg = {0.010347, 0.0077966, 0.0053766};
  AlongKeys felt = {5.9826, 2.8089, 73.503};     // N: its push when squeezed by 0.3 mm
  AlongKeys feltP = {2.6064, 2.8236, 2.5189};    // how that stiffens as it is squeezed
  AlongKeys at = {0.12064, 0.11997, 0.050373};   // where it strikes, as a share of the string
  double feltLoss = 0.23204;                     // s/m
  double width = 0.0039749, tilt = 0.067163;     // m: the felt's touch; how much of the blow goes sideways
  double speed = 2.72;                           // m/s: a stroke at velocity 1
  // the action's knock on the frame: N s at 5 m/s, its length and delay; how much of a hammer's push the frame passes on
  double knock = 0.024694, knockTime = 0.0027134, knockAt = 0.0096372, frame = 0.39708;
  // the dampers
  AlongKeys damper = {2.9235, 0.59136, 0.2};     // N s/m
  double land = 0.15;                            // s: how long one takes to settle on its strings
  double damperAt = 0.07, damperLong = 0.02;     // where it lies, as a share of the string; m: how long it is
  // the soundboard
  std::array<double, 2> board = {1.297, 1.4091}; // m: across the grain's ribs, along them
  double thick = 0.0105;
  std::array<double, 2> stiff = {1.5445e10, 1.2903e10};   // Pa: the spruce's one way, the ribs' the other
  double rho = 868.77;                           // kg/m3: with the ribs' and bridges' weight on it
  double crown = 12.3, rim = 0.36081;            // m: its crown's radius; how far round the rim the underside's sound goes
  double boardLoss = 0.01789, boardLossHz = 4.7779e-4;   // its loss factor, and what that gains a kHz
  double bridgeKg = 0.067694;                    // the bridge's own weight at each node
  std::array<double, 4> bass = {0.60088, 0.92, 0.64254, 0.90};   // where the bass bridge lies (shares of the board): key 1, key 26
  std::array<double, 6> tenor = {0.67925, 0.64015, 0.59019, 0.55017, 0.3377, 0.082606};   // the long one: keys 27, 40, 88
  // the microphones: the left one across, along and over the board; the right one further across
  std::array<double, 3> mic = {0.39965, 1.162, 0.46594};
  double gap = 0.59053;
  bool operator==(const PianoParams &) const = default;
};

/** A key's strings (src/piano_wires.inc). */
struct PianoWire {
  unsigned count;
  double hz, L, core, mu;
  std::array<double, 2> off;     // how the tuner left the second and third against the first (standard deviations)
  double back;                   // m: behind the bridge (0: none)
  std::array<double, 3> backOff;
};
const std::array<PianoWire, PIANO_KEYS> &pianoWires();
/** A value at a key, 1 to 88. */
double alongKeys(const AlongKeys &v, double key);

/** The soundboard's modes and what the two microphones hear of each: worked out where the settings are, not where the sound is. */
struct PianoBoard {
  std::vector<float> kx, ky, w;               // each mode's shape and pitch (rad/s)
  std::vector<float> La, Lb, Ra, Rb;          // the left and right mic's share of its acceleration and (times w) its speed
};
/** From any thread; the last few made are kept. */
std::shared_ptr<const PianoBoard> pianoBoard(const PianoParams &P);

struct PianoState;   // src/piano_state.hpp

class PianoEngine {
 public:
  PianoEngine();
  PianoEngine(const PianoEngine &o);
  PianoEngine(PianoEngine &&) noexcept;
  PianoEngine &operator=(PianoEngine &&) noexcept;
  ~PianoEngine();
  bool ready() const { return bool(s_); }
  /** Load it, or build it again with other values or at another rate: what rings goes on. */
  void setModel(const PianoParams &P, std::shared_ptr<const PianoBoard> board, double fs);
  /** Its keys as MIDI has them, 21 to 108 (others: nothing). They take effect at the next sample made. */
  void strike(int pitch, double speed);
  void release(int pitch);
  /** The pedals: the dampers off the strings (0 down on them, 1 clear); the ones that are up now kept up; the hammers shifted
   * to miss one of three strings. */
  void sustain(double up);
  void sostenuto(bool on);
  void soft(bool on);
  /** The next n samples: (left + right) / 2 and (left - right) / 2, in Pa at the microphones. Valid until the next call. */
  std::pair<std::span<const float>, std::span<const float>> run(unsigned n);
  /** A hammer is on its way or on its strings. */
  bool pushing() const;
  void reset();
  /** The modes stepped now. */
  unsigned modes() const;
  /** For a picture: how hard each key's strings pull on the bridge (N, about), and whether it is down. */
  void keys(std::span<float> pull, std::span<float> down) const;

 private:
  void take(int key, bool apart);
  void join();
  void steps(unsigned n, float *mid, float *side);
  PianoParams P_;
  std::shared_ptr<const PianoBoard> board_;
  std::unique_ptr<PianoState> s_;
  std::vector<float> mid_, side_;
  struct Tables {   // what a run of steps goes by (PianoEngine::steps), kept for their room
    std::vector<unsigned> at, len, lines, act, node, hAt, hLen, hStr, hNode, hAge, hFrame, lAt, lM, lNode;
    std::vector<double> share, hShare, hKg, hK, hP, gs, cs, head, hv, force, lShare, lEA, lNorm, lK0, along, gl, gv;
    std::vector<float> hSpeed, on, slope;
    void clear();
  } tables_;
};

}  // namespace resonant
