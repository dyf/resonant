// What the grid instruments' simulations keep: a drumhead (membrane_step.cpp), a cymbal (cymbal_step.cpp), a hi-hat's two
// (hihat_step.cpp). Each is one block of memory with no pointers in it, room for the biggest grid, so a voice's state copies
// byte for byte.
#pragma once
#include <cstddef>
#include <cstdint>

#include "resonant/ears.hpp"
#include "resonant/shell.hpp"

namespace resonant {

/** A cell's place in its grid: as wide as a pointer, so that no compiler has to show that its sums never wrap. */
using Cell = std::size_t;
inline constexpr Cell GRID_MOST = 128;                       // cells across, at most
inline constexpr Cell CELLS_MOST = GRID_MOST * GRID_MOST;
inline constexpr unsigned TAPE_MOST = 8192;                  // samples a batch may give
/** A grid's rows go to the threads in this many bands. Every sum over the cells is taken band by band and the bands' added in
 * order, so that it comes out the same to the bit on any number of threads. */
inline constexpr unsigned BANDS = 12;

/** An array that starts on a cache line. */
template <class T, Cell N> struct alignas(64) Lined {
  T at[N];
  operator T *() { return at; }
  operator const T *() const { return at; }
};
/** A step reads the same cell of some twenty arrays at once, and were they all a round 64 KB they would crowd each other out of the
 * cache: each is 13 of its lines longer than that (5 to 53 measured: this was the fastest, by up to 4%). */
inline constexpr Cell APART = 13 * 16;
/** One number a cell. */
using Field = Lined<float, CELLS_MOST + APART>;

/**
 * What the engine tells a batch: the hits, the finger, the pedal's rod. The same words, in the same order, as the GPU's kernels
 * read (runtime/gpu); params.cpp writes them. An instrument's own parameters come after these, in Spec::params' order.
 */
struct BatchIn {
  struct Hit { float x, y, width, force; } hit[4];             // in cells; how hard it presses (a stick: how hard it is played, 0 to 1)
  struct Time { float start, last, pad[2]; } time[4];          // the step it starts at, from the batch's first, and how many it lasts
  std::uint32_t steps, K, mic, seed;                           // steps to take, steps a sample, the microphone's cell
  float fx, fy, fdamp, frad;                                   // the finger: where, how much it damps, how wide it is
  float press0, press1, rub0, rub1;                            // how hard it presses and rubs, as the batch starts and ends
  float glowKept;                                              // what the picture's glow keeps of itself each step
  float rod, rodSpeed, rodTo, rodRate, dt;                     // the rod: where it is, how fast, where it goes, how fast it gets there; a step (s)
};
static_assert(sizeof(BatchIn) == 50 * 4);

/** What every grid instrument keeps. */
struct GridState {
  std::uint32_t G, now;                          // cells across; which half of `moved` is now (the other: a step ago)
  Lined<float, 2 * CELLS_MOST + APART> moved;       // each cell's displacement, now and a step ago
  Field glow, mask, finger;                      // recent peaks, for the picture; 1 inside the outline; the finger's weight
  Lined<float, TAPE_MOST> tape;                  // the batch's samples
  Lined<std::uint32_t, GRID_MOST> lo, hi;        // row j's inside cells: [lo[j], hi[j])
  Lined<std::uint32_t, BANDS + 1> band;          // band b's rows: [band[b], band[b + 1])
};

/** The shaped drum's own parameters, and its state. */
struct alignas(16) MembraneIn : BatchIn { float c2, s0, s1, c2_step; };
struct MembraneState : GridState {
  alignas(64) MembraneIn in;
  Field lp;                                      // the Laplacian a step ago
};

/** A drumstick: its tip's place and speed, and how far each of its shapes is bent and how fast (plate_step.hpp). */
struct Stick { float place, speed, bend[STICK_SHAPES], swing[STICK_SHAPES]; };
/** The four hits' sticks and the microphone, from batch to batch. */
struct Sticks {
  Stick stick[4];
  float left[STICK_SHAPES];                      // the speeds its shapes had when a stick was picked up to strike again
  float at;                                      // the microphone's place in its rings
  float filter[4];                               // its high-pass
  float heard;                                   // 1: it has heard a sample
};

/** The parameters a cymbal and a hi-hat share, first in both (src/instruments/cymbal.js says how they come about). */
struct PlateIn : BatchIn {
  float mu2, s0, s1, s2;                         // stiffness; losses: all tones alike, by pitch, by its square
  float vk;                                      // the metal's stretching
  float rk;                                      // the felts' spring
  float hd, hr;                                  // the heat that flows across the metal: how much, how fast
  float stm, stk, stv;                           // the stick: its tip's weight, the spring at it, its speed in a full stroke
  float eh, er, es;                              // the microphone: how high, how many samples across a radius, where the stick is
  float sh;                                      // the curve's spring
};

/** How much a plate's metal stretches (plate_step.hpp, Stretch). */
struct StretchState { float r, square, strength; };
/** A band's share of the sums over the cells, for each of two plates: the coupling's, and the squares of this step and the last. */
struct BandSums { float along[2], give[2], touch[2], square[2][2]; };

/** The curve's shapes in the top plate, those alike left and right first, then in the bottom one. */
inline constexpr unsigned SHELL_PLACES = 2 * 2 * SHELL_SIDE;

/** How far off the corrected bending of a cell looks: 0 to 4 rows and columns. */
inline constexpr Cell REACHES = 5;

/** What a cymbal and a hi-hat keep alike. */
struct PlateState : GridState {
  Field dk;                                      // each cell's stiffness over the bell's; 0: the ring outside the metal
  Field corner;                                  // 1.4 times its mean over the four cells round each one's lower right corner
  // the bending's correction (plate_step.hpp, Corrected): each cell's two weights, the mu2 they are for, and the cells of each row
  // that those up to 0, 1.. rows and columns away need
  Field byEdge, byCorner;
  float correctFor;   // (0: the plain bending, without; -1: none yet)
  Lined<std::uint32_t, REACHES * GRID_MOST> reachLo, reachHi;
  Field lp, bp, hb;                              // a step ago: the Laplacian, the bending; the bending whose heat has flowed
  Field wh, dw;                                  // the smooth part of the bending, and what it grows by a step
  // the stretching: the metal's strain times its slope, its push on a cell, how far a push moves a cell
  Field qx, qy, pull, give;
  Lined<StretchState, 2> stretch;
  Lined<BandSums, BANDS> sums;
  // the curve
  Lined<float, SHELL_POWERS * GRID_MOST / 2> shellPowers;   // (shell.hpp, ShellRows)
  Lined<float, GRID_MOST * SHELL_POWERS * SHELL_SIDE> shellHas;
  Lined<float, BANDS * SHELL_PLACES> shapeSums;
  Lined<float, SHELL_PLACES + 1> shapesWere;       // how much of each a sample ago; then, 1: there was one
  // the sticks, and what the microphone hears (ears.hpp's tables)
  Lined<Sticks, 1> sticks;
  Lined<float, CELLS_MOST * 5 / 4 + APART> speed;   // each cell's and block's; of two plates: their mean's, half their difference's, the air's at the rim
  Lined<std::uint32_t, EAR_RING + 1> earStart, earPair;
  Lined<std::uint32_t, CELLS_MOST * 5 + APART> earSource;
  Lined<float, CELLS_MOST * 5 + APART> earWeight;
  Lined<float, EAR_SHAPES * CELLS_MOST / 4 + APART> earShape;
  Lined<float, EAR_LATE * EAR_SHAPES> earLate;
  Lined<float, STICK_TAPS * STICK_SHAPES> stickSound;
  std::uint32_t earTaps, stickTaps;
  Lined<float, EAR_RING> onWay, lowOnWay;        // the sound on its way, by sample: above the crossing, below it
};

struct alignas(16) CymbalIn : PlateIn { float sf, kr, mu2_step; };   // what its felts take; what of the curve's spring holds it from rocking
struct CymbalState : PlateState {
  static constexpr int PLATES = 1;
  alignas(64) CymbalIn in;
  Field clamp, felt;                             // 1 where the felts hold it; where they rub
};

struct alignas(16) HihatIn : PlateIn {
  float fk, fr;                                  // the clutch's felts that give late: how stiff, what they keep of it
  float sc;                                      // what the pair loses, shut
  float ck, cv, cf;                              // touching: the spring, what it loses, what rubbing takes
  float ax, al, af, ab;                          // the air: a cell's side and the rim's slit (m), a pascal's push, what leaves at the rim
  float mu2_step;
};
struct HihatState : PlateState {
  static constexpr int PLATES = 2;
  alignas(64) HihatIn in;
  Field top, clamp, gap;                         // 1: the top cymbal's; 1 where each is held; how far apart they are at rest
  Field fe;                                      // what the felts still push back with
  // the air between them, at the top cymbal's cells: its pressure, its speed through each cell's right and lower face, the same times
  // the gap there, how fast the gap closes, what leaves at the rim; how stiff the air is in the gap
  Field press, right, down, flowRight, flowDown, shuts, blown, spring;
  Field lateRight, lateDown;                     // the air's speed as the walls' layers follow it, late
  // where the air takes several steps to one of the cymbals': through each face, what of the speed is kept in one, what the walls'
  // layers give it, what a pascal adds; and how wide it is
  Field keepRight, keepDown, lagRight, lagDown, driveRight, driveDown, wideRight, wideDown;
  Lined<std::uint32_t, GRID_MOST> faceLo, faceHi;   // a row's cells that have a face
  Lined<std::uint32_t, GRID_MOST> innerLo, innerHi;   // those of them whose faces both have the cymbal on either side
  // the top cymbal's cells at its rim, and each band's
  Lined<std::uint32_t, 4 * GRID_MOST> rims;
  Lined<std::uint32_t, BANDS + 1> rimBand;
  // the top cymbal's cells that can touch the bottom one, and each band's: [pairBand[b], pairBand[b + 1])
  Lined<std::uint32_t, CELLS_MOST / 2 + APART> pairs;
  Lined<std::uint32_t, BANDS + 1> pairBand;
};

}  // namespace resonant
