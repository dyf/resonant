// What the steps of the instruments on a grid share (membrane_step.cpp, cymbal_step.cpp, hihat_step.cpp): how a batch is cut among
// threads, the loops over a grid's rows, the finger, the picture's glow.
#pragma once
#include <bit>
#include <cstdint>

#include "grid_state.hpp"
#include "resonant/part.hpp"
#include "step.hpp"

/** A cell loop's body, a lambda: always inlined, so that the loop can run in whole vectors. */
#define CELL(...) [&](__VA_ARGS__) __attribute__((always_inline))

namespace resonant {

struct Span { Cell from, to; };

#if defined(__wasm__)
inline constexpr Cell LANES = 4;   // floats a vector
#else
inline constexpr Cell LANES = 8;
#endif
/** One vector a turn: a grid's rows are too short to do four at once, as clang would. */
#define ALONG_ROW _Pragma("clang loop vectorize(assume_safety) interleave_count(1)")

/** Cells [from, to) of a row of `most`, grown to whole vectors if they fit: short rows spent most of their time on what was left over.
 * The cells added are outside the instrument, where everything is 0 and stays 0 (the steps multiply by the mask). */
inline Span wholeVectors(Cell from, Cell to, Cell most) {
  if (to <= from) return {0, 0};
  const Cell n = (to - from + LANES - 1) / LANES * LANES;
  if (n > most) return {from, to};
  return from + n <= most ? Span{from, from + n} : Span{most - n, most};
}

/** f(k) for each cell k of rows [from, to), and those the vectors take in beside them. */
template <class F> [[gnu::always_inline]] inline void eachCell(const GridState &S, Cell from, Cell to, F &&f) {
  const Cell G = S.G;
  for (Cell j = from; j < to; j++) {
    const Span row = wholeVectors(S.lo[j], S.hi[j], G);
    const Cell a = j * G + row.from, z = j * G + row.to;
    ALONG_ROW
    for (Cell k = a; k < z; k++) f(k);
  }
}

/** e^x, to 2e-7 of it: 2 to a whole power by the bits, a polynomial for the rest. */
inline float expo(float x) {
  const float t = least(most(x, -80.0f), 80.0f) * 1.44269504f, whole = __builtin_floorf(t), f = t - whole;
  const float p = 1.0f + f * (0.6931472f + f * (0.2402265f + f * (0.0555041f + f * (0.0096181f + f * 0.0013334f))));
  return x < -80.0f ? 0.0f : p * std::bit_cast<float>((int(whole) + 127) << 23);
}
/** sin x, within 1e-6. */
inline float sine(float x) {
  x -= __builtin_rintf(x * 0.159154943f) * 6.28318531f;
  if (x > 1.57079633f) x = 3.14159265f - x;
  else if (x < -1.57079633f) x = -3.14159265f - x;
  const float x2 = x * x;
  return x * (1.0f - x2 * (0.16666667f - x2 * (0.0083333310f - x2 * (0.00019840874f - x2 * 2.7525562e-6f))));
}
inline float cosine(float x) { return sine(x + 1.57079633f); }
/** Noise, -1 to 1: a number of its own for each n. */
inline float noise(std::uint32_t n) {
  std::uint32_t h = n * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  return float(h) / 4294967295.0f * 2.0f - 1.0f;
}
/** How much of a push at (x, y), `width` wide, is on the cell in column i of row j. */
inline float spread(Cell i, Cell j, float x, float y, float width) {
  const float dx = float(int(i)) + 0.5f - x, dy = float(int(j)) + 0.5f - y;
  return expo(-(dx * dx + dy * dy) / (2.0f * width * width));
}

inline bool fingerTouches(const BatchIn &in) {
  return in.fdamp > 0 || in.press0 != 0 || in.press1 != 0 || in.rub0 != 0 || in.rub1 != 0;
}
/** The finger's weight on each cell of rows [from, to): it rests in one place for the batch. */
inline void placeFinger(GridState &S, const BatchIn &in, Cell from, Cell to) {
  const float x = in.fx, y = in.fy, width = in.frad;
  const Cell G = S.G;
  for (Cell j = from; j < to; j++) {
    const Span row = wholeVectors(S.lo[j], S.hi[j], G);
    float *weight = S.finger + j * G;
    ALONG_ROW
    for (Cell i = row.from; i < row.to; i++) weight[i] = spread(i, j, x, y, width);
  }
}
/** How hard it pushes at step s: what it presses, and the noise of its rubbing. */
inline float fingerForce(const BatchIn &in, unsigned s) {
  const float done = float(s) / float(in.steps);
  return in.press0 + (in.press1 - in.press0) * done + (in.rub0 + (in.rub1 - in.rub0) * done) * noise(in.seed + s);
}

/** What touches the instrument in a step: nothing, a finger, or hits (and perhaps a finger too). The sweep is compiled for each. */
enum class Touch { none, finger, hits };
/** The hits' forces in a step (0: that one does not touch), where they are, and the finger's. */
struct Pushes {
  float force[4] = {0, 0, 0, 0};
  bool struck = false;
  float finger = 0;
};
/** The hits' push on the cell in column i of row j. */
[[gnu::always_inline]] inline float struckBy(const BatchIn &in, const Pushes &p, Cell i, Cell j) {
  float f = 0;
  for (int h = 0; h < 4; h++)
    if (p.force[h] != 0) f += p.force[h] * spread(i, j, in.hit[h].x, in.hit[h].y, in.hit[h].width);
  return f;
}

/** The picture's glow, each cell's recent peak: every eighth step will do (each step, it took a third of a drum's time). */
inline constexpr unsigned GLOW_STEPS = 8;
inline void glowOn(GridState &S, const float *next, float kept, Cell from, Cell to) {
  float keep = 1;
  for (unsigned n = 0; n < GLOW_STEPS; n++) keep *= kept;
  float *glow = S.glow;
  eachCell(S, from, to, CELL(Cell k) { glow[k] = most(size(next[k]), glow[k] * keep); });
}

/** Numbers of u that have all but died away, let go: they are slow to compute with. This part's share of n. */
inline void letGo(float *u, Cell n, const Part &part, float least) {
  const Cell a = part.from(n), z = part.to(n);
  SIDE_BY_SIDE
  for (Cell i = a; i < z; i++) u[i] = size(u[i]) < least ? 0.0f : u[i];
}

/** The rows with inside cells, cut into bands of about as many of them each. (S.lo and S.hi are set.) */
inline void cutBands(GridState &S) {
  const Cell G = S.G, end = G > 4 ? G - 2 : 2;
  const auto cells = [&](Cell j) { return S.hi[j] > S.lo[j] ? Cell(S.hi[j] - S.lo[j]) : Cell(0); };
  Cell total = 0, sofar = 0, j = 2;
  for (Cell r = 2; r < end; r++) total += cells(r);
  S.band[0] = 2;
  for (unsigned b = 1; b < BANDS; b++) {
    while (j < end && sofar + cells(j) <= total * b / BANDS) sofar += cells(j++);
    S.band[b] = std::uint32_t(j);
  }
  S.band[BANDS] = std::uint32_t(end);
}

/** The grid at rest. */
inline void rest(GridState &S) {
  const Cell NN = Cell(S.G) * S.G;
  for (Cell i = 0; i < 2 * NN; i++) S.moved[i] = 0;
  for (Cell i = 0; i < NN; i++) S.glow[i] = 0;
  S.now = 0;
  cutBands(S);
}

}  // namespace resonant
