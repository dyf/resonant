// The room the band plays in: a box set by its size, what its surfaces are and how far off the listener is. Nothing
// in it is set by how it should sound: how long its echoes last follows from those.
//
// The listener hears each instrument straight (its place in the mix, as without a room), then
//   the first reflections  one off each of the six surfaces, by the mirror image of the instrument in it: where it
//                          stands, how far that is to each ear, and what the surface gives back
//   the later ones         waves that go on between the six surfaces, each along the distance between two of them.
//                          What meets at a surface is scattered to the other five without loss (a wall takes in sound
//                          by its area), less what the surface and the air on the way take. (A scattering delay
//                          network: De Sena, Hacihabiboglu, Cvetkovic and Smith, 2015.)
// It is a room as sound in the large has it: a small room's own low resonances are only roughly in it.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "resonant/json.hpp"

namespace resonant {

struct RoomSpec {
  double length = 6, width = 5, height = 2.7;   // m: the band and the listener are apart along its length
  double distance = 1;                          // m: the band to the listener (kept a metre short of the length)
  std::string walls = "plaster", floor = "wood", ceiling = "acoustic";
};
/** A surface: the share of a sound's energy it takes at 125, 250, ... 8000 Hz. */
struct Surface {
  const char *name;
  std::array<double, 7> takes;
};
const std::vector<Surface> &surfaces();
/** A score's room ({ length, width, height, distance, walls, floor, ceiling }, each as above if not given). Throws what is wrong. */
RoomSpec roomOf(const Json &room);
/** How long its echoes take to fall 60 dB (s) at 125 * 2^octave Hz, by Eyring's formula. */
double echoTime(const RoomSpec &room, unsigned octave);

class Room {
 public:
  Room(const RoomSpec &room, double rate);
  /** An instrument's next L (at most 1024) samples, as loud as the mix has it: gains g0 to g1 over them. pan: where it stands. */
  void hear(const float *x, double g0, double g1, double pan, unsigned L);
  /** What the room adds to the next L samples of the mix, of what was heard since the last run. */
  void run(float *l, float *r, unsigned L);

 private:
  static constexpr unsigned WALLS = 6, LINES = 30, POLES = 6, PLACES = 41;
  /** What a surface (and the air on the way) gives back: one-poles between the octaves. */
  struct Tone {
    std::array<double, POLES + 1> c;   // the poles' shares, then the sound's own
  };
  Tone tone(const std::array<double, 7> &keeps) const;
  /** What each one-pole lets through at a frequency (its real and imaginary parts). */
  struct Heard { double re[POLES], im[POLES]; };
  std::array<Heard, 7> octaves_;                 // at the octaves' middles
  std::array<Heard, 97> between_;                // and from 20 Hz up, eight an octave
  template <unsigned N>
  struct Tones {   // N of them side by side
    double c[POLES + 1][N] = {}, s[POLES][N] = {};
    void set(unsigned i, const Tone &t) { for (unsigned k = 0; k <= POLES; k++) c[k][i] = t.c[k]; }
    void run(const double *g, const double *x, double *y) {
      for (unsigned i = 0; i < N; i++) y[i] = c[POLES][i] * x[i];
      for (unsigned k = 0; k < POLES; k++)
        for (unsigned i = 0; i < N; i++) {
          s[k][i] += g[k] * (x[i] - s[k][i]);
          y[i] += c[k][i] * s[k][i];
        }
    }
  };
  struct Point { double x, y, z; };
  /** Somewhere an instrument stands: what it plays, and its ways to the surfaces and by each to both ears. */
  struct Place {
    std::vector<float> ring;
    std::array<unsigned, WALLS> to{};
    std::array<double, WALLS> in{};
    std::array<unsigned, 2 * WALLS> by{};
    std::array<double, 2 * WALLS> first{};
    bool on = false;
  };
  Point stands(unsigned place) const;
  void open(Place &p, unsigned place);
  void clear();

  RoomSpec room_;
  double rate_, apart_, area_[WALLS];
  Point ear_[2];
  double g_[POLES];                              // the one-poles' steps
  std::array<Place, PLACES> places_;
  unsigned early_ = 0;                           // samples: how much sooner the walls hear it, for the straight sound's own way
  unsigned from_[LINES], at_[LINES], back_[LINES], way_[LINES];   // a line: from a wall at another; the one back; its samples
  double share_[LINES];                          // its part in the wall it comes to
  std::vector<float> line_[LINES];
  unsigned heard_at_[2 * LINES];                 // samples: from where it set out, by where it lands, to each ear
  double late_[LINES];                           // and how loud
  Tones<LINES> walls_;
  Tones<2 * WALLS> ears_;                         // what each surface gives back to each ear
  unsigned placeMask_, lineMask_;
  std::uint32_t t_ = 0;
  unsigned longest_ = 0, quiet_ = 0;
  bool awake_ = false, heard_ = false;
};

}  // namespace resonant