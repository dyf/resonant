// What reaches a microphone in the air from a vibrating plate, and when (src/engine/stick.js).
#pragma once
#include <cstdint>
#include <vector>

#include "resonant/grid.hpp"

namespace resonant {

constexpr unsigned EAR_RING = 1024;       // samples of delay the kernels hold
constexpr int EAR_DIRECTIONS = 12;        // ways the sound of the far face comes round the rim
constexpr unsigned EAR_BLOCK = 2;         // cells a side it is taken from
constexpr double EAR_REACH = 5;           // the microphone is this many times as far out as the page's dot

constexpr int EAR_TOP = 6;                // the smooth shapes that carry the lows: r^n P_m(r^2) cos n(angle), n + 2 m up to this
constexpr unsigned EAR_SHAPES = 16;       // how many that is
constexpr unsigned EAR_LATE = 512;        // samples of their sound, at most
constexpr unsigned EAR_WAIT = 3;          // samples all of the sound comes later than it could, so that four can be taken together
constexpr double EAR_CROSS = 5;           // wavenumber times radius where the paths take over from the shapes (1 kHz for the ride)

// the filter that shares the sound out (Linkwitz and Riley's): Butterworth's second order twice, whose high and low halves
// are in phase with each other at every frequency, so that where both sound, what is a little off in one is never made
// more of. (src/engine/stick.js has it too)
constexpr double EAR_Q = 1.4142135623730951;

/**
 * What the microphone hears of the plate, in two halves that add up to all of it (the kernels' high-pass and the gains
 * `late` share the sound out between them, so that together they are as loud as one at every frequency).
 *
 * Above EAR_CROSS, paths: for each delay (samples after the first sound), the sources [start[g], start[g+1]) that arrive
 * then, a cell k, or a block of cells (NN + its place on the half-size grid), and how strongly. Right where the waves
 * are shorter than the plate (within 1 dB, for a microphone 30 degrees or more above it; 3 to 8 dB too loud where it is
 * nearly level with the plate); 5 to 15 dB too loud where they are longer.
 *
 * Below it, the exact sound of a bare disc: how much each of a few smooth shapes is in the plate's motion (shape:
 * EAR_SHAPES x the blocks), and what each then sounds like, sample by sample (late: taps x EAR_SHAPES).
 */
struct EarTable {
  std::vector<std::uint32_t> start, source;
  std::vector<float> weight;
  unsigned taps = 0;
  double first = 0;   // when the first sound is heard, in radii of its way (less EAR_WAIT)
  std::vector<float> shape, late;
  std::vector<float> late4;   // the same for the sum of four samples, from the last of them on (the GPU)
};

/** The gain at the microphone of each smooth shape in a plate's motion, for waves of k radians a radius: 2 / d is that of
 * a cell in an endless wall. The microphone is `out` from the middle and `height` up, both in radii. (re, im) pairs, time as
 * exp(-i w t). */
std::vector<double> discGains(double k, double out, double height);
/** Shape i (of EAR_SHAPES) at (x, y), in radii, x towards the microphone. */
double discShape(unsigned i, double x, double y);

constexpr unsigned STICK_SHAPES = 11, STICK_TAPS = 256;   // a stick's bending shapes, and samples of their sound at most (src/engine/stick.js)
/** What a unit of each of the stick's shapes' speed sends to the microphone: sound, shape by shape (STICK_TAPS each), `taps` of them used. */
struct StickSound { unsigned taps = 0; std::vector<float> sound; };
/** The stick's tip lands `strike` radii left of the middle, the stick pointing on outward;
 * the rest as earTable's, `first` from its table, for `fs` samples a second. */
StickSound stickSound(const Grid &grid, std::uint32_t mk, double height, double travel, double strike, double fs, double first);

/** mk: the page's microphone cell; height above the plate in its radii; travel: samples sound takes to cross a radius. */
EarTable earTable(const Grid &grid, std::uint32_t mk, double height, double travel);

/**
 * Two plates face to face (Spec::plate), `grid` that of one of them: what half their difference sends (each cell as in an
 * endless wall), and the air blown out between them at the rim. By delay as EarTable's, `first` from it; the sources are the
 * kernels' (stick.js speeds): the difference's cells begin 5/4 NN in, the rim's air 9/4 NN.
 */
struct PairTable { std::vector<std::uint32_t> start, source; std::vector<float> weight; };
PairTable pairTable(const Grid &grid, std::uint32_t mk, double height, double travel, double first);

}  // namespace resonant
