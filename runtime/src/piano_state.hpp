// The piano's state (resonant/piano.hpp): private to piano.cpp, which sets it up and plays it, and piano_look.cpp, which is
// compiled as the kernels are. The step itself is written in the language (src/piano/step.js; dist/kit_programs.h).
#pragma once
#include <array>
#include <cstdint>
#include <new>
#include <vector>

namespace resonant {

inline constexpr unsigned PIANO_NODES = 9, PIANO_LONG = 8;   // where the bridges are joined to the board; lengthwise modes a string
inline constexpr unsigned PIANO_STRETCH = 96;                // the overtones that stretch a string
inline constexpr unsigned PIANO_EVERY = 64;                  // samples between looks at the dampers

/** Floats that start on a cache line, so that no eight of them lie across two. */
template <class T> struct OnLine {
  using value_type = T;
  static constexpr std::align_val_t LINE{64};
  OnLine() = default;
  template <class U> OnLine(const OnLine<U> &) {}
  T *allocate(std::size_t n) { return static_cast<T *>(::operator new(n * sizeof(T), LINE)); }
  void deallocate(T *p, std::size_t) { ::operator delete(p, LINE); }
  bool operator==(const OnLine &) const = default;
};
using Floats = std::vector<float, OnLine<float>>;

/** The overtones of every form of every key, a value each. Their lines are padded to eights, with ones that never move. */
struct PianoTones {
  Floats u, v, k1, k2, c;                   // displacement, its change a step; what the step takes; the bridge's share
  Floats hit, sh, kn, w, dec, felt, pull;   // as the hammer and the string's stretch see them; and what sets k1 and k2, a step
};
struct PianoForm {   // a key's strings, lumped (one line) or apart (two a string: up and down, sideways)
  unsigned at = 0, lines = 0, n = 0, len = 0, act = 0;   // first tone; tones a line, places a line, places still sounding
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
  unsigned frame = 0;              // where in PianoState::frames is what the board gets of its hammer's push, from 1 (made at its first stroke)
  PianoForm &f() { return form[now]; }
  const PianoForm &f() const { return form[now]; }
};
struct PianoPlate {   // the board's modes; what the mics' middle and side hear
  Floats q, r, k1, k2, Ma, Mb, Sa, Sb;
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
  PianoTones tones;
  PianoPlate plate;
  Floats ph, pg, knockOn, push, frames;   // the nodes on the board, one after another, and pushes on them; the knock's place
  std::vector<float> knock;                           // N at 1 m/s, from the stroke on
  std::vector<PianoHammer> hammers;
  std::array<double, PIANO_NODES * PIANO_NODES> Phi{}, S{}, inv{};
  double wasM = 0, wasS = 0;
};

/** k1 and k2 of a form's modes at the key's damper level. */
void pianoDamp(PianoState &s, const PianoKey &k, const PianoForm &f);
/** The dampers move (once every PIANO_EVERY samples), what no longer sounds is left out, silent keys' strings are lumped again.
 * True: some were. */
bool pianoLook(PianoState &s);
/** What one mic hears of each of n modes: sums over the board's 40 x 40 points (resonant/piano.hpp pianoBoard). */
void pianoHeard(unsigned n, const float *w, const float *sx, const float *sy, const float *dist, const float *round, float *re, float *im);

}  // namespace resonant
