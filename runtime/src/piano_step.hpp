// The piano as it is stepped (resonant/piano.hpp): private to piano.cpp, which sets it up, and piano_step.cpp, which is
// compiled as the kernels are. Eight modes side by side, a block's motion and values together.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace resonant {

inline constexpr unsigned PIANO_NODES = 9, PIANO_LONG = 8;   // where the bridges are joined to the board; lengthwise modes a string
inline constexpr unsigned PIANO_EVERY = 64;                  // samples between looks at the dampers

typedef float v8 __attribute__((vector_size(32)));   // (in WebAssembly, two halves)
inline v8 all(float x) { return v8{x, x, x, x, x, x, x, x}; }

struct Tone {   // eight overtones of one string, or of a key's strings lumped as one: displacement, its change a step, values
  v8 u, v, k1, k2, c;
};
struct Blow {   // the same eight as the hammer and the string's stretch see them; and what sets k1 and k2, a step
  v8 hit, sh, kn, w, dec, felt, pull;
};
struct PianoForm {   // a key's strings, lumped (one line) or apart (two a string: up and down, sideways)
  unsigned at = 0, lines = 0, n = 0, blocks = 0, act = 0;   // first tone; modes a line, blocks a line, blocks still sounding
  double slack = 0;    // kg: what of the strings' weight follows the bridge, but for the modes'
};
struct PianoKey {
  std::array<PianoForm, 2> form;   // lumped, apart
  unsigned now = 0;                // which it is
  unsigned strings = 0, struck = 0;
  unsigned node = 0;
  double share = 1;                // of the first of its two nodes
  double level = 1;                // how far the damper is down
  bool damped = false, held = false, kept = false, loud = false;   // kept: by the sostenuto pedal; loud: its lengthwise pull still counts
  std::int64_t hit = -(std::int64_t(1) << 40);
  double kg = 0, K = 0, p = 1;     // its hammer
  double EA = 0, norm2 = 0, k0 = 0;   // k0: pi / its length
  std::array<double, 6> cs{};      // a push on a string against what the bridge gets of it at once
  std::array<double, 3> gs{};
  std::array<std::array<double, 3>, PIANO_LONG> along{};
  std::array<std::array<double, PIANO_LONG>, 3> gl{}, vl{};
  std::vector<v8> frame;           // what the board gets of its hammer's push through the frame (made at its first stroke)
  PianoForm &f() { return form[now]; }
  const PianoForm &f() const { return form[now]; }
};
struct Plate {   // eight of the board's modes; what the mics' middle and side hear
  v8 q, r, k1, k2, Ma, Mb, Sa, Sb;
};
struct PianoHammer {
  unsigned key;
  bool on;
  std::int64_t t0;
  double head, vh, speed;
  std::array<double, 3> f{};
};
struct PianoState {
  double fs = 0, h = 0, feltLoss = 0, lever = 0, land = 0.1, up = 0;   // up: the sustain pedal
  bool sostenuto = false, soft = false;
  std::int64_t t = 0, last = -(std::int64_t(1) << 40);   // the last stroke
  std::vector<PianoKey> keys;   // the 88, then the lengths behind the bridge
  std::vector<Tone> tones;
  std::vector<Blow> blows;
  std::vector<Plate> plate;
  std::vector<v8> ph, pg, knockOn, push;   // the nodes on the board (a block's side by side), and pushes on them; the knock's place
  std::vector<double> knock;               // N at 1 m/s, from the stroke on
  std::vector<PianoHammer> hammers;
  std::array<double, PIANO_NODES * PIANO_NODES> Phi{}, S{}, inv{};
  double wasM = 0, wasS = 0;
};

/** pm::pow, compiled as it must be (piano.cpp). */
double pianoPow(double x, double p);
/** k1 and k2 of a form's modes at the key's damper level. */
void pianoDamp(PianoState &s, const PianoKey &k, const PianoForm &f);
/** The dampers move (once every PIANO_EVERY samples), what no longer sounds is left out, silent keys' strings are lumped again.
 * True: some were. */
bool pianoLook(PianoState &s);
/** n samples, nothing played within them. */
void pianoSteps(PianoState &s, unsigned n, float *mid, float *side);
/** What one mic hears of each of n modes: sums over the board's 40 x 40 points (resonant/piano.hpp pianoBoard). */
void pianoHeard(unsigned n, const float *w, const float *sx, const float *sy, const float *dist, const float *round, float *re, float *im);

}  // namespace resonant
