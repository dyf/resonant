// What a cymbal's step (cymbal_step.cpp) and a hi-hat's (hihat_step.cpp) share: a dished bronze plate with a free rim, the
// drumstick that strikes it, and the microphone in the air that hears both. A hi-hat is two such plates side by side on the grid,
// the top one left, the bottom one right, each cell of one facing the cell half a grid across.
#pragma once
#include <type_traits>

#include "grid_step.hpp"
#include "plate_steps.hpp"

namespace resonant {

/** Which plate: 0 the top one (or the only one), 1 the bottom one. (A type each, so that a loop is compiled for each.) */
template <int P> using Plate = std::integral_constant<int, P>;
/** f(plate) for each plate. */
template <class State, class F> [[gnu::always_inline]] inline void eachPlate(const State &, F &&f) {
  f(Plate<0>());
  if constexpr (State::PLATES == 2) f(Plate<1>());
}
/** The columns [from, to) of row j the vectors take in for plate p. */
template <class State> [[gnu::always_inline]] inline Span columnsOf(const State &S, int p, Cell j) {
  if (S.hi[j] <= S.lo[j]) return {0, 0};
  const Cell G = S.G, width = G / State::PLATES, left = Cell(p) * width;
  const Span top = wholeVectors(S.lo[j], S.hi[j] - (G - width), width);
  return {left + top.from, left + top.to};
}
/** eachCell, but of plate p's cells alone. */
template <class State, class F> [[gnu::always_inline]] inline void eachCellOf(const State &S, int p, Cell from, Cell to, F &&f) {
  const Cell G = S.G;
  for (Cell j = from; j < to; j++) {
    const Span row = columnsOf(S, p, j);
    const Cell a = j * G + row.from, z = j * G + row.to;
    ALONG_ROW
    for (Cell k = a; k < z; k++) f(k);
  }
}

// ---- bending ----

struct Bent { float lap, bend; };
/**
 * The Laplacian at each cell, and the force of the plate's bending there: d2x(D (xx + nu yy)) + d2y(D (yy + nu xx)) + 2 (1 - nu) dxy(D xy),
 * with xx, yy and xy how the plate curves each way, D how stiff each cell is, nu 0.3. The first two are the moments that bend it, at
 * the cells; the last the one that twists it, at the cells' corners (D averaged over the four cells round each). Without the twisting it
 * would be a plate where any shape whose Laplacian is 0 bends for nothing: a free rim would flap in those. It holds the rim where D
 * falls to 0.
 *
 * Each moment is worked out once, a row at a time, just ahead of the cells that it pushes on.
 */
class Moments {
 public:
  /** Those of row j, and of the corners between it and row j + 1, for the cells [from, to): columns counted from LANES before the row. */
  [[gnu::always_inline]] inline void work(const PlateState &S, const float *u, Cell j, Cell from, Cell to) {
    const Cell G = S.G, row = j * G;
    float *lap = lap_[j % 3], *across = across_[j % 3], *down = down_[j % 3], *twist = twist_[j % 3];
    const float *D = S.dk, *corner = S.corner;
    ALONG_ROW
    for (Cell i = from; i < to; i++) {
      const Cell k = row + i - LANES;
      const float c = u[k], r = u[k + 1], t = u[k + G], xx = (u[k - 1] - c) + (r - c), yy = (u[k - G] - c) + (t - c);
      lap[i] = xx + yy;
      across[i] = D[k] * (xx + 0.3f * yy);
      down[i] = D[k] * (yy + 0.3f * xx);
      twist[i] = corner[k] * ((u[k + G + 1] - t) - (r - c));
    }
  }
  /** Row j's, once rows j - 1 to j + 1 are worked out: at(i). */
  struct Row {
    const float *lap, *across, *above, *down, *below, *twist, *twistAbove;
    [[gnu::always_inline]] inline Bent at(Cell i) const {
      return {lap[i], (across[i - 1] - across[i]) + (across[i + 1] - across[i]) + (above[i] - down[i]) + (below[i] - down[i]) +
                          (twist[i] - twist[i - 1]) - (twistAbove[i] - twistAbove[i - 1])};
    }
  };
  Row row(Cell j) const {
    const Cell a = (j - 1) % 3, b = j % 3, c = (j + 1) % 3;
    constexpr Cell M = LANES;
    return {lap_[b] + M, across_[b] + M, down_[a] + M, down_[b] + M, down_[c] + M, twist_[b] + M, twist_[a] + M};
  }

 private:
  static constexpr Cell WIDE = GRID_MOST + 4 * LANES;
  alignas(64) float lap_[3][WIDE], across_[3][WIDE], down_[3][WIDE], twist_[3][WIDE];
};

// The bending above is a little off, by the grid and by the step. A wave a few cells long bends too little for its length: thin metal,
// whose highest tones are such waves, loses them. And a wave too quick for the step makes the scheme blow up: stiff metal, a few cells
// of the bell, would set the step for the whole plate. Both can be put right at once. The displacement goes through a small stencil S
// before the bending, and what comes out through the same stencil after it: S = 1 - e lap + d cross, cross being the Laplacian's two
// halves one after the other. That leaves the long waves alone, and the bending symmetric, so nothing is won or lost by it. e and d are
// each cell's own, by how far a wave gets there in a step, mu sqrt(D): the pair that puts its tones nearest the true plate's, the
// longest waves first, with none past 1.8 (the scheme's end is 2: the rest is for the felts, the air and the stick). So the thin rim
// gets back what the grid takes, and the bell's shortest waves are held to what the step can follow.

/** e, then d, by mu sqrt(D) = 0, WEIGHT_STEP.. (test/reference/bending_weights.py). */
inline constexpr float WEIGHT_STEP = 0.025f;
inline constexpr float WEIGHTS[2][33] = {
    {0.1251f, 0.1252f, 0.1256f, 0.1262f, 0.1268f, 0.1279f, 0.1300f, 0.1369f, 0.1403f, 0.1371f, 0.1311f,
     0.1155f, 0.0920f, 0.0692f, 0.0478f, 0.0308f, 0.0139f, -0.0007f, -0.0152f, -0.0274f, -0.0379f, -0.0479f,
     -0.0566f, -0.0646f, -0.0723f, -0.0794f, -0.0861f, -0.0923f, -0.0972f, -0.1007f, -0.1048f, -0.1096f, -0.1182f},
    {-0.0128f, -0.0133f, -0.0154f, -0.0186f, -0.0230f, -0.0288f, -0.0366f, -0.0506f, -0.0623f, -0.0687f, -0.0745f,
     -0.0753f, -0.0694f, -0.0622f, -0.0547f, -0.0496f, -0.0432f, -0.0379f, -0.0317f, -0.0269f, -0.0231f, -0.0191f,
     -0.0159f, -0.0129f, -0.0098f, -0.0069f, -0.0041f, -0.0015f, 0.0000f, 0.0000f, 0.0006f, 0.0017f, 0.0062f},
};
/** p, but the compiler cannot tell from where: or it carries a row's cells from one turn of a loop to the next, two deep, and then
 * cannot take the loop in vectors. */
[[gnu::always_inline]] inline const float *apart(const float *p) { __asm__("" : "+r"(p)); return p; }
/** mu2 at its most in the batch: it glides as the plate is made thicker or thinner. */
template <class In> float stiffest(const In &in) { return in.mu2 + most(0.0f, in.mu2_step * float(in.steps)); }
/** Whether the step is too long for the plain bending (the steps a sample are chosen by plate_spec.hpp). */
template <class In> bool isCorrected(const In &in) { return stiffest(in) > float(PLAIN_MOST * PLAIN_MOST); }
/** The mu2 that a batch's weights are for: 0, the plain bending's (none). */
template <class In> float correctedFor(const In &in) { return isCorrected(in) ? stiffest(in) : 0.0f; }
/** Each cell's weights: by the stiffest of the cells round it. */
template <class State> void weigh(State &S, float mu2) {
  const Cell G = S.G, NN = G * G;
  if (!(mu2 > 0)) {
    for (Cell k = 0; k < NN; k++) S.byEdge[k] = S.byCorner[k] = 0;
    return;
  }
  for (Cell k = 0; k < NN; k++) {
    float D = 0;
    if (k > G && k + G + 1 < NN)
      for (Cell r = k - G; r <= k + G; r += G) D = most(D, most(S.dk[r], most(S.dk[r - 1], S.dk[r + 1])));
    const float at = least(__builtin_sqrtf(mu2 * D) / WEIGHT_STEP, 31.999f);
    const Cell i = Cell(at);
    const float part = at - float(int(i));
    // (not the ring outside the metal: what lies beyond it is not there, and a cell would bend for the plate only moving)
    const float metal = S.dk[k] > 0.0f ? 1.0f : 0.0f;
    S.byEdge[k] = metal * (WEIGHTS[0][i] + part * (WEIGHTS[0][i + 1] - WEIGHTS[0][i]));
    S.byCorner[k] = metal * (WEIGHTS[1][i] + part * (WEIGHTS[1][i + 1] - WEIGHTS[1][i]));
  }
}
/** u through the stencil. */
template <class State> void through(const State &S, const float *u, float *out) {
  const Cell G = S.G;
  const float *e = S.byEdge, *d = S.byCorner;
  SIDE_BY_SIDE
  for (Cell k = 2 * G; k < (G - 2) * G; k++) {   // (the metal is all in here)
    const float c = u[k], x = u[k - 1] + u[k + 1] - 2.0f * c, t = u[k - G], b = u[k + G];
    const float up = u[k - G - 1] + u[k - G + 1] - 2.0f * t, down = u[k + G - 1] + u[k + G + 1] - 2.0f * b;
    out[k] = c - e[k] * (x + t + b - 2.0f * c) + d[k] * (up + down - 2.0f * x);
  }
}
/**
 * New weights. A plate that is moving keeps its bend, which is of what comes out of the stencil: with the old displacements and the
 * new weights it would all at once be bent more, or less, and its shortest waves would ring with what nobody put in. So the metal is
 * moved to where the new weights see the bend that the old ones saw (Jacobi's steps: the stencil is near 1).
 */
template <class State> void correct(State &S) {
  const Cell G = S.G, NN = G * G;
  const float was = S.correctFor, mu2 = S.correctFor = correctedFor(S.in);
  if (was < 0) return weigh(S, mu2);   // (at rest, or put where it is as these weights see it)
  float *bent[2] = {S.qx, S.qy}, *is = S.speed;   // (not in use between batches)
  for (int n = 0; n < 2; n++) through(S, S.moved + n * NN, bent[n]);
  weigh(S, mu2);
  for (int n = 0; n < 2; n++) {
    float *u = S.moved + n * NN;
    const float *to = bent[n], *D = S.dk;
    for (int turn = 0; turn < 24; turn++) {
      through(S, u, is);
      SIDE_BY_SIDE
      for (Cell k = 2 * G; k < (G - 2) * G; k++) u[k] += D[k] > 0.0f ? to[k] - is[k] : 0.0f;
    }
  }
  for (Cell k = 0; k < NN; k++) S.qx[k] = S.qy[k] = S.speed[k] = 0;
}
/** Before a batch: the weights, if they were another's. */
template <class State> void correctAgain(State &S, const Part &part) {
  if (S.correctFor == correctedFor(S.in)) return;
  part.wait();
  if (part.first()) correct(S);
  part.wait();
}
/** The smooth part of the bending is worked out again every so many samples: it changes slowly, and with one long step to a sample
 * once in four keeps up. */
template <class In> unsigned curveEvery(const In &in) { return isCorrected(in) ? 4 : 1; }
/** Which cells of each row the corrected bending needs, by how far it has got. */
template <class State> void reaches(State &S) {
  const Cell G = S.G;
  for (Cell more = 0; more < REACHES; more++)
    for (Cell j = 0; j < G; j++) {
      Cell a = G, z = 0;
      for (Cell r = j >= more ? j - more : 0; r <= j + more && r < G; r++)
        if (S.hi[r] > S.lo[r])   // (with the cells the vectors take in beside them)
          eachPlate(S, CELL(auto plate) {
            const Span row = columnsOf(S, plate, r);
            a = least(a, row.from);
            z = most(z, row.to);
          });
      S.reachLo[more * GRID_MOST + j] = std::uint32_t(z > a ? a - least(a, more) : 0);
      S.reachHi[more * GRID_MOST + j] = std::uint32_t(z > a ? z + more : 0);
    }
}
/** Moments, corrected: rows go in one at a time, both plates' cells at once, and the bending of the row three back comes out. (One
 * for a batch: its rows are clear at first, since a vector takes in cells beside the plates', and those must be numbers too.) */
class Corrected {
 public:
  /** Takes in row j (and the curve of the next); then row j - 3's are ready. */
  [[gnu::noinline]] void work(const PlateState &S, const float *u, Cell j) {
    const Cell G = S.G;
    curve(S, u, j + 1);
    if (!inGrid(S, j)) clear(j, v_, lap_);
    else {   // through the stencil
      const Cell row = j * G;
      const float *up = xx_[(j - 1) % 4], *is = xx_[j % 4], *down = xx_[(j + 1) % 4], *c = u + row, *above = c - G, *below = c + G;
      const float *e = S.byEdge + row, *d = S.byCorner + row;
      float *v = v_[j % 4], *lap = lap_[j % 4];
      const Span at = span(S, j, 3);
      ALONG_ROW
      for (Cell i = at.from; i < at.to; i++) {
        const float x = is[i], l = x + ((above[i] - c[i]) + (below[i] - c[i]));
        lap[i] = l;
        v[i] = c[i] - e[i] * l + d[i] * ((up[i] - x) + (down[i] - x));
      }
    }
    if (!inGrid(S, j - 1)) clear(j - 1, across_, down_, twist_);
    else {   // the moments of the row before
      const Cell row = (j - 1) * G;
      const float *up = v_[(j - 2) % 4], *is = v_[(j - 1) % 4], *down = v_[j % 4], *left = apart(is - 1), *right = apart(is + 1), *next = apart(down + 1);
      const float *D = S.dk + row, *twisty = S.corner + row;
      float *across = across_[(j - 1) % 4], *along = down_[(j - 1) % 4], *twist = twist_[(j - 1) % 4];
      const Span at = span(S, j - 1, 2);
      ALONG_ROW
      for (Cell i = at.from; i < at.to; i++) {
        const float c = is[i], r = right[i] - c, t = down[i], xx = (left[i] - c) + r, yy = (up[i] - c) + (t - c);
        across[i] = D[i] * (xx + 0.3f * yy);
        along[i] = D[i] * (yy + 0.3f * xx);
        twist[i] = twisty[i] * ((next[i] - t) - r);
      }
    }
    if (!inGrid(S, j - 2)) clear(j - 2, bend_, edge_, corner_);
    else {   // the bending of the one before that, by the weights
      const Cell row = (j - 2) * G, a = (j - 3) % 4, b = (j - 2) % 4, c = (j - 1) % 4;
      const float *across = across_[b], *left = apart(across - 1), *right = apart(across + 1);
      const float *above = down_[a], *is = down_[b], *below = down_[c], *twist = twist_[b], *twistLeft = apart(twist - 1);
      const float *twistUp = twist_[a], *twistUpLeft = apart(twistUp - 1), *e = S.byEdge + row, *d = S.byCorner + row;
      float *bend = bend_[b], *edge = edge_[b], *corner = corner_[b];
      const Span at = span(S, j - 2, 1);
      ALONG_ROW
      for (Cell i = at.from; i < at.to; i++) {
        const float f = (left[i] + right[i] - 2.0f * across[i]) + (above[i] + below[i] - 2.0f * is[i]) + ((twist[i] - twistLeft[i]) - (twistUp[i] - twistUpLeft[i]));
        const float by = d[i] * f, to = e[i] * f + 2.0f * by;
        bend[i] = f + 4.0f * (to - by);
        corner[i] = by;
        edge[i] = to;
      }
    }
  }
  /** Before the first row, `first`, comes out. */
  void begin(const PlateState &S, const float *u, Cell first) {
    curve(S, u, first - 4);
    curve(S, u, first - 3);
    for (Cell n = 0; n < 6; n++) work(S, u, first - 3 + n);   // (first - 3 may be before 0)
  }
  /** Row j's, once row j + 3 is in: back through the stencil. */
  struct Row {
    const float *lap, *bend, *left, *right, *up, *down, *upLeft, *upRight, *downLeft, *downRight;
    [[gnu::always_inline]] inline Bent at(Cell i) const {
      return {lap[i], bend[i] - ((left[i] + right[i]) + (up[i] + down[i])) + ((upLeft[i] + upRight[i]) + (downLeft[i] + downRight[i]))};
    }
  };
  Row row(Cell j) const {
    const Cell a = (j - 1) % 4, b = j % 4, c = (j + 1) % 4;
    return {lap_[b], bend_[b], apart(edge_[b] - 1), apart(edge_[b] + 1), edge_[a], edge_[c],
            apart(corner_[a] - 1), apart(corner_[a] + 1), apart(corner_[c] - 1), apart(corner_[c] + 1)};
  }

 private:
  /** A plate's first and last rows ask for some that are beside the grid, or its outermost: nothing is there. */
  static bool inGrid(const PlateState &S, Cell j) { return j - 1 < Cell(S.G) - 2; }
  struct Rows;
  template <class... R> static void clear(Cell j, R &...rows) { (__builtin_memset(rows.at[j % 4], 0, sizeof rows.at[0]), ...); }
  static Span span(const PlateState &S, Cell j, Cell more) {
    const Cell a = S.reachLo[more * GRID_MOST + j], z = S.reachHi[more * GRID_MOST + j];
    return {a, a + (z - a + LANES - 1) / LANES * LANES};
  }
  [[gnu::noinline]] void curve(const PlateState &S, const float *u, Cell j) {
    if (!inGrid(S, j)) return clear(j, xx_);
    const float *c = u + j * S.G, *left = apart(c - 1), *right = apart(c + 1);
    float *xx = xx_[j % 4];
    const Span at = span(S, j, 4);
    ALONG_ROW
    for (Cell i = at.from; i < at.to; i++) xx[i] = (left[i] - c[i]) + (right[i] - c[i]);
  }
  /** Rows of cells, room before the first and after the last. */
  struct Rows {
    alignas(64) float at[4][GRID_MOST + 32] = {};
    float *operator[](Cell r) { return at[r] + 16; }
    const float *operator[](Cell r) const { return at[r] + 16; }
  };
  Rows xx_, lap_, v_, across_, down_, twist_, bend_, edge_, corner_;
};

/**
 * What the metal itself does to a cell in a step (its bending, what it loses, its curve's spring), and what it remembers of it.
 * The heat a bend drives across the plate follows it only so fast, and what it lags by is lost.
 */
[[gnu::always_inline]] inline float metal(PlateState &S, const PlateIn &in, float mu2, const float *u, Cell k, const Bent &b) {
  const bool plate = S.dk[k] > 0.0f;   // (the ring outside the rim loses nothing by pitch: its Laplacian reaches past the metal)
  const float s1 = plate ? in.s1 : 0.0f, s2 = plate ? in.s2 : 0.0f;
  const float force = -mu2 * b.bend - in.hd * (b.bend - S.hb[k]) + s1 * (b.lap - S.lp[k]) - s2 * (b.bend - S.bp[k]) - in.sh * (u[k] - S.wh[k]);
  S.wh[k] += S.dw[k];
  S.hb[k] += in.hr * (b.bend - S.hb[k]);
  S.lp[k] = b.lap;
  S.bp[k] = b.bend;
  return force;
}

template <class State> void restSums(State &S, unsigned from, unsigned to) {
  for (unsigned b = from; b < to; b++)
    for (int p = 0; p < 2; p++) S.sums[b].along[p] = S.sums[b].give[p] = 0;
}

/** A step of the cells in bands [from, to): cell(plate, i, j, k, bent, give) says where each goes, and how far a push would have moved it
 * (give). `next` holds where it was. (Not the two as one struct: clang packs a pair of floats into an integer, and that costs a tenth here.) */
template <class State, class F>
[[gnu::always_inline]] inline void sweepCells(State &S, Corrected &bends, const float *u, float *next, unsigned from, unsigned to, F &&cell) {
  const Cell G = S.G;
  if (S.band[from] == S.band[to]) return restSums(S, from, to);
  if (isCorrected(S.in)) {
    bends.begin(S, u, S.band[from]);
    for (unsigned b = from; b < to; b++) {
      float along[2] = {0, 0}, give[2] = {0, 0};
      for (Cell j = S.band[b]; j < S.band[b + 1]; j++) {
        bends.work(S, u, j + 3);
        const Corrected::Row bent = bends.row(j);
        eachPlate(S, CELL(auto plate) {
          const Span row = columnsOf(S, plate, j);
          float moved = 0, given = 0;
          ALONG_ROW
          for (Cell i = row.from; i < row.to; i++) {
            const Cell k = j * G + i;
            float gives;
            const float at = cell(plate, i, j, k, bent.at(i), gives) * S.mask[k], pull = S.pull[k];
            moved += pull * (at - next[k]);
            given += gives * pull * pull;
            S.give[k] = gives;
            next[k] = at;
          }
          along[plate] += moved;
          give[plate] += given;
        });
      }
      for (int p = 0; p < 2; p++) { S.sums[b].along[p] = along[p]; S.sums[b].give[p] = give[p]; }
    }
    return;
  }
  eachPlate(S, CELL(auto plate) {
    Moments moments;
    // what the cells of rows j - 1 to j + 1 need of row j
    const auto work = [&](Cell j) {
      Cell a = G, z = 0;
      for (Cell r = j - 1; r <= j + 1; r++) {
        const Span row = columnsOf(S, plate, r);
        if (row.to > row.from) { a = least(a, row.from); z = most(z, row.to); }
      }
      if (z <= a) return;
      a += LANES - 1;   // (one more on either side; a row's vectors may begin at its first column)
      moments.work(S, u, j, a, a + (z + LANES + 1 - a + LANES - 1) / LANES * LANES);
    };
    work(S.band[from] - 1);
    work(S.band[from]);
    for (unsigned b = from; b < to; b++) {
      float along = 0, give = 0;
      for (Cell j = S.band[b]; j < S.band[b + 1]; j++) {
        work(j + 1);
        const Span row = columnsOf(S, plate, j);
        const Moments::Row bent = moments.row(j);
        ALONG_ROW
        for (Cell i = row.from; i < row.to; i++) {
          const Cell k = j * G + i;
          float gives;
          const float at = cell(plate, i, j, k, bent.at(i), gives) * S.mask[k], pull = S.pull[k];
          along += pull * (at - next[k]);
          give += gives * pull * pull;
          S.give[k] = gives;
          next[k] = at;
        }
      }
      S.sums[b].along[plate] = along;
      S.sums[b].give[plate] = give;
    }
  });
}

// ---- stretching ----
//
// Bending a plate stretches it, which stores an energy V, a sum over its cells of q^2, q half the square of the slope. It throws a
// crash's energy from its low tones up to its high ones: the wash. Each step solves it exactly (a scalar auxiliary variable): with
// r = sqrt(2 V) and g = (dV/du) / r, the step x of the plate is what it would have been, less what g (r + g.x / 4) pushes, which a
// sum of g.x and one of g.g give in closed form (Sherman and Morrison), and r grows by g.x / 2. The energy r^2 / 2 with the
// plate's own can only fall, so however hard it is struck it cannot run away. r is never let below 0, nor above twice what V says
// (it drifts, and too much of it would stiffen a fading ring): both only take energy away.

/** What r should be for a plate whose q^2 add up to `square`. */
inline float stretchOf(float square, float strength) { return __builtin_sqrtf(2.0f * (0.5f * strength * square + 1e-12f)); }

struct Slope { float q, x, y; };
[[gnu::always_inline]] inline Slope slopeAt(const float *u, const float *dk, Cell k, Cell G) {
  const float x = 0.5f * (u[k + 1] - u[k - 1]), y = 0.5f * (u[k + G] - u[k - G]);
  return {dk[k] > 0.0f ? 0.5f * (x * x + y * y) : 0.0f, x, y};
}

/** Band b's slopes, and its share of each plate's sum of q^2. */
template <class State> void strain(State &S, const float *u, unsigned b, float square[2]) {
  const Cell G = S.G;
  eachPlate(S, CELL(auto plate) {
    float sum = 0;
    eachCellOf(S, plate, S.band[b], S.band[b + 1], CELL(Cell k) {
      const Slope s = slopeAt(u, S.dk, k, G);
      sum += s.q * s.q;
      S.qx[k] = s.q * s.x;
      S.qy[k] = s.q * s.y;
    });
    square[plate] = sum;
  });
}

/** The stretching from the displacements alone: at the start, and when its strength changes. */
template <class State> void restretch(State &S) {
  const float *u = S.moved + S.now * Cell(S.G) * S.G;
  float square[2] = {0, 0};
  for (unsigned b = 0; b < BANDS; b++) {
    float q[2];
    strain(S, u, b, q);
    square[0] += q[0];
    square[1] += q[1];
  }
  for (int p = 0; p < State::PLATES; p++) S.stretch[p] = {stretchOf(square[p], S.in.vk), square[p], S.in.vk};
}

/** Each plate's sum of q^2 as step s found it. */
template <class State> void addSquares(const State &S, unsigned s, StretchState *stretch) {
  for (int p = 0; p < State::PLATES; p++) {
    stretch[p].square = 0;
    for (unsigned b = 0; b < BANDS; b++) stretch[p].square += S.sums[b].square[s % 2][p];
  }
}

/** Before step s moves the cells: how the stretched metal pulls on each (S.pull, the g above). */
template <class State> void stretchPull(State &S, const float *u, unsigned s, StretchState *stretch, const Part &part) {
  if (s > 0) addSquares(S, s - 1, stretch);
  float pull[2] = {0, 0};
  for (int p = 0; p < State::PLATES; p++) {   // (by the last step's sum: this one's is not there yet)
    const float goal = stretchOf(stretch[p].square, stretch[p].strength);
    pull[p] = -stretch[p].strength / goal;
    stretch[p].r = least(stretch[p].r, 2.0f * goal);
  }
  const unsigned bandFrom = part.from(BANDS), bandTo = part.to(BANDS);
  for (unsigned b = bandFrom; b < bandTo; b++) strain(S, u, b, S.sums[b].square[s % 2]);
  const Cell G = S.G, from = S.band[bandFrom], to = S.band[bandTo];
  if (from == to) return;
  // the rows just outside are other parts', perhaps not done: this one works out what it needs of them itself
  float above[GRID_MOST], below[GRID_MOST];
  const auto beyond = [&](Cell j, Cell beside, float *qy) {
    eachPlate(S, CELL(auto plate) {   // (the very columns read below: any other would not be set)
      const Span row = columnsOf(S, plate, beside);
      ALONG_ROW
      for (Cell i = row.from; i < row.to; i++) {
        const Slope at = slopeAt(u, S.dk, j * G + i, G);
        qy[i] = at.q * at.y;
      }
    });
  };
  const bool othersAbove = bandFrom > 0, othersBelow = bandTo < BANDS;
  if (othersAbove) beyond(from - 1, from, above);
  if (othersBelow) beyond(to, to - 1, below);
  for (Cell j = from; j < to; j++) {
    const float *up = othersAbove && j == from ? above : S.qy + (j - 1) * G;
    const float *down = othersBelow && j + 1 == to ? below : S.qy + (j + 1) * G;
    eachPlate(S, CELL(auto plate) {
      const Span row = columnsOf(S, plate, j);
      const float of = pull[plate];
      ALONG_ROW
      for (Cell i = row.from; i < row.to; i++) {
        const Cell k = j * G + i;
        S.pull[k] = S.mask[k] * of * (0.5f * (S.qx[k + 1] - S.qx[k - 1]) + 0.5f * (down[i] - up[i]));
      }
    });
  }
}

/** After the cells have moved: what the stretching takes back of it. */
template <class State> void stretchStep(State &S, float *next, StretchState *stretch, const Part &part) {
  float back[2] = {0, 0};
  for (int p = 0; p < State::PLATES; p++) {
    float along = 0, square = 0;
    for (unsigned b = 0; b < BANDS; b++) { along += S.sums[b].along[p]; square += S.sums[b].give[p]; }
    if (State::PLATES == 2) for (unsigned b = 0; b < BANDS; b++) along += S.sums[b].touch[p];
    const float r = stretch[p].r, gy = along - r * square, beta = gy / (4.0f + square);
    back[p] = r + beta;
    stretch[p].r = most(0.0f, r + 0.5f * (gy - beta * square));
  }
  eachPlate(S, CELL(auto plate) {
    const float by = back[plate];
    eachCellOf(S, plate, S.band[part.from(BANDS)], S.band[part.to(BANDS)], CELL(Cell k) { next[k] -= S.give[k] * S.pull[k] * by; });
  });
}

// ---- the curve ----
//
// A cymbal is a shallow cap, and most ways of bending a cap stretch it, which is far stiffer. The curve is a spring that pulls every
// point back to the smooth part of the bending: its share of the shapes r^n cos n(angle) and r^n sin n(angle), which a cap with a
// free rim takes without stretching. So the ring shapes, which on a flat plate would boom at 90 Hz, sound at a few hundred, and the
// shapes with straight nodal lines keep their low tones, which hardly reach the air. The smooth part changes slowly: it is worked
// out once a sample (S.wh), and carried on in a straight line through the sample's steps (S.dw).

/** How much of each shape was in each plate a sample ago; then, 1: there was one. */
struct Smooth { float were[SHELL_PLACES + 1]; };

// (these loops in vectors by hand: clang would not take a row from both its ends at once)
template <Cell N> struct Lanes {
  typedef float Of __attribute__((vector_size(4 * N)));
  static Of from(const float *p) { Of v; __builtin_memcpy(&v, p, sizeof v); return v; }
  static void to(float *p, Of v) { __builtin_memcpy(p, &v, sizeof v); }
  static Of turned(Of v) {
    if constexpr (N == 8) return __builtin_shufflevector(v, v, 7, 6, 5, 4, 3, 2, 1, 0);
    else if constexpr (N == 4) return __builtin_shufflevector(v, v, 3, 2, 1, 0);
    else return v;
  }
  static float sum(Of v) { float x = 0; for (Cell n = 0; n < N; n++) x += v[n]; return x; }
};
/** f(lanes, i) for i from 0 to n, by whole vectors and then one at a time. */
template <class F> [[gnu::always_inline]] inline void byLanes(Cell n, F &&f) {
  Cell i = 0;
  for (; i + LANES <= n; i += LANES) f(Lanes<LANES>(), i);
  for (; i < n; i++) f(Lanes<1>(), i);
}
/** Columns of row j to go out from the middle, either way: whole vectors, if they fit. */
template <class State> [[gnu::always_inline]] inline Cell outwards(const State &S, Cell j) {
  const Cell half = S.G / State::PLATES / 2, n = half - least<Cell>(S.lo[j], S.G - S.hi[j]), whole = (n + LANES - 1) / LANES * LANES;
  return whole <= half ? whole : n;
}

/** What the shapes have of row j of a plate, `row` its middle: added to `sums`. */
template <class State> [[gnu::always_inline]] inline void shapesIn(const State &S, Cell j, const float *row, float *sums) {
  using Four = Lanes<4>;
  const Cell half = S.G / State::PLATES / 2;
  const float *P = S.shellPowers, *has = S.shellHas + j * SHELL_POWERS * SHELL_SIDE;
  float in[SHELL_POWERS];
  Lanes<LANES>::Of sum[SHELL_POWERS] = {};
  float rest[SHELL_POWERS] = {};
  byLanes(outwards(S, j), CELL(auto lanes, Cell i) {
    using L = decltype(lanes);
    const auto right = L::from(row + i), left = L::turned(L::from(row - i - sizeof(typename L::Of) / 4));
    const auto even = right + left, odd = right - left;
#pragma clang loop unroll(full)
    for (unsigned p = 0; p < SHELL_POWERS; p++) {
      const auto part = (p < SHELL_EVEN ? even : odd) * L::from(P + p * half + i);
      if constexpr (sizeof(part) == sizeof(sum[0])) sum[p] += part;
      else rest[p] += part[0];
    }
  });
  for (unsigned p = 0; p < SHELL_POWERS; p++) in[p] = Lanes<LANES>::sum(sum[p]) + rest[p];
  for (unsigned side = 0; side < 2; side++) {
    const unsigned first = side ? SHELL_EVEN : 0, end = side ? SHELL_POWERS : SHELL_EVEN;
    for (unsigned n = 0; n < SHELL_SIDE; n += 4) {
      Four::Of to = Four::from(sums + side * SHELL_SIDE + n);
      for (unsigned p = first; p < end; p++) to += in[p] * Four::from(has + p * SHELL_SIDE + n);
      Four::to(sums + side * SHELL_SIDE + n, to);
    }
  }
}
/** Row j of so much of each shape; `mask` and `row` are its middle. */
template <class State> [[gnu::always_inline]] inline void shapesOut(const State &S, Cell j, const float *much, const float *mask, float *row) {
  using Four = Lanes<4>;
  const Cell half = S.G / State::PLATES / 2;
  const float *P = S.shellPowers, *has = S.shellHas + j * SHELL_POWERS * SHELL_SIDE;
  float c[SHELL_POWERS];
  for (unsigned p = 0; p < SHELL_POWERS; p++) {
    const float *of = p < SHELL_EVEN ? much : much + SHELL_SIDE;
    Four::Of sum = {};
    for (unsigned n = 0; n < SHELL_SIDE; n += 4) sum += Four::from(of + n) * Four::from(has + p * SHELL_SIDE + n);
    c[p] = Four::sum(sum);
  }
  byLanes(outwards(S, j), CELL(auto lanes, Cell i) {
    using L = decltype(lanes);
    typename L::Of even = {}, odd = {};
#pragma clang loop unroll(full)
    for (unsigned p = 0; p < SHELL_POWERS; p++) (p < SHELL_EVEN ? even : odd) += c[p] * L::from(P + p * half + i);
    const Cell left = i + sizeof(typename L::Of) / 4;
    L::to(row + i, L::from(mask + i) * (even + odd));
    L::to(row - left, L::from(mask - left) * L::turned(even - odd));
  });
}

/** steady: how much of the curve's spring still holds a plate's bobbing and rocking, which bend nothing (its stand's felts). */
template <class State> void followCurve(State &S, const float *u, float K, float steady, Smooth &smooth, const Part &part) {
  constexpr unsigned EACH = 2 * SHELL_SIDE;   // a plate's
  const Cell G = S.G, H = G / 2, middle = G / State::PLATES / 2;
  for (unsigned b = part.from(BANDS); b < part.to(BANDS); b++) {
    float sums[SHELL_PLACES] = {};
    for (Cell j = S.band[b]; j < S.band[b + 1]; j++)
      if (S.hi[j] > S.lo[j]) eachPlate(S, CELL(auto plate) { shapesIn(S, j, u + j * G + plate * H + middle, sums + plate * EACH); });
    for (unsigned n = 0; n < SHELL_PLACES; n++) S.shapeSums[b * SHELL_PLACES + n] = sums[n];
  }
  part.wait();
  float is[SHELL_PLACES] = {}, grows[SHELL_PLACES] = {};
  float &known = smooth.were[SHELL_PLACES];
  for (unsigned n = 0; n < EACH * unsigned(State::PLATES); n++) {
    for (unsigned b = 0; b < BANDS; b++) is[n] += S.shapeSums[b * SHELL_PLACES + n];
    const unsigned shape = n % EACH;
    if (shape < 2 || shape == SHELL_SIDE) is[n] *= 1.0f - steady;   // (up and down, and rocking either way)
    grows[n] = known > 0 ? (is[n] - smooth.were[n]) / K : 0.0f;
    smooth.were[n] = is[n];
  }
  known = 1;
  for (Cell j = S.band[part.from(BANDS)]; j < S.band[part.to(BANDS)]; j++)
    if (S.hi[j] > S.lo[j]) eachPlate(S, CELL(auto plate) {
      const Cell k = j * G + plate * H + middle;
      shapesOut(S, j, is + plate * EACH, S.mask + k, S.wh + k);
      shapesOut(S, j, grows + plate * EACH, S.mask + k, S.dw + k);
    });
}

// ---- the stick ----
//
// A hickory 5A held loosely: a tip of some mass that lands at a speed and presses the plate through a spring that stiffens as it
// squashes (two rounded bodies touching: k d^1.5), and the stick's own bending shapes, which take most of its weight off the tip and
// ring on after it. A harder stroke touches for less time, and the plate may throw the stick off or meet it again.

/** Its shapes, free at both ends (406 mm of hickory, 14.4 mm thick, tapering to a 6.5 mm neck and a 9.5 mm bead; thin-beam elements,
 * test/reference/stick.py): their frequencies, and each one's share of the tip's motion for a push there. */
inline constexpr float STICK_HZ[STICK_SHAPES] = {364.3f, 943.7f, 1705.0f, 2653.0f, 3895.8f, 5423.1f, 7178.5f, 9173.4f, 11453.2f, 14008.0f, 16800.4f};
inline constexpr float STICK_TIP[STICK_SHAPES] = {8.337f, 14.066f, 20.994f, 19.834f, 15.432f, 13.896f, 13.584f, 12.577f, 11.428f, 11.041f, 11.043f};
inline constexpr float STICK_RIGID = 5.2078f;     // its weight over what the tip feels of it when it moves as a whole
inline constexpr float STICK_WOOD = 0.0513964558f;   // what the wood itself loses: 0.01636 of each cycle, times pi
inline constexpr float STICK_CONTACT = 0.02f;     // s after landing that it may touch
inline constexpr float HEARD_RATE = 48000.0f;     // speeds go to the microphone per 48 kHz sample, however long a step is

/** What a batch's strokes need: the shapes' springs, a step at a time, and each tip's weight on the cells round it. */
class Strokes {
 public:
  /** hand: how soon the hand that holds it stops its bending (s, 60 dB down). */
  Strokes(const GridState &S, const PlateIn &in, float hand)
      : steps_(STICK_CONTACT / in.dt), perSample_(1.0f / (HEARD_RATE * in.dt)), finer_(in.dt > 1.0f / 60000.0f ? 4 : 1) {
    const float dt = in.dt / float(finer_);
    for (unsigned m = 0; m < STICK_SHAPES; m++) {
      const float w = sine(3.14159265f * STICK_HZ[m] * dt), x = 2.0f * dt * (6.9f / hand + STICK_WOOD * STICK_HZ[m]);
      stiff_[m] = 4.0f * w * w;
      keep_[m] = 1.0f - x * (1.0f - x * (0.5f - x * 0.16666667f));   // e^-x: x is small, and expo's 2e-7 every step would add up
      give_[m] = STICK_TIP[m] / (in.stm * STICK_RIGID);
    }
    for (int h = 0; h < 4; h++) {
      const BatchIn::Hit &hit = in.hit[h];
      Foot &foot = foot_[h];
      const Cell reach = Cell(least(4.0f * hit.width + 1.0f, float(REACH)));   // four widths, all of it on the grid
      const float edge = float(int(reach)) + 1.0f, end = float(int(S.G)) - edge - 1.0f;
      foot.n = 2 * reach + 1;
      foot.i = Cell(least(most(hit.x, edge), end)) - reach;
      foot.j = Cell(least(most(hit.y, edge), end)) - reach;
      if (in.time[h].start + in.time[h].last <= 0) continue;   // (it is over)
      float square = 0;
      for (Cell j = 0; j < foot.n; j++)
        for (Cell i = 0; i < foot.n; i++) {
          const float w = S.mask[(foot.j + j) * S.G + foot.i + i] * spread(foot.i + i, foot.j + j, hit.x, hit.y, hit.width);
          foot.weight[j * foot.n + i] = w;
          foot.sum += w;
          square += w * w;
        }
      if (foot.sum > 0) foot.gives = square / (foot.sum * foot.sum);
    }
  }

  /** The sticks through step s, and how hard each presses the plate, u (before: where that was a step ago). A hard stroke's contact is
   * so stiff that at one step a sample the few cells under the tip would run away with it. So there the stick takes shorter steps than
   * the plate, which meanwhile moves on under it as it was going, and gives way to the push. */
  void step(const PlateIn &in, const float *u, const float *before, Cell G, unsigned s, Sticks &sticks, Pushes &pushes) const {
    for (int h = 0; h < 4; h++) {
      const float since = float(s) - in.time[h].start;
      if (!(since >= 0 && since < in.time[h].last) || foot_[h].sum <= 0) continue;
      Stick &stick = sticks.stick[h];
      if (since < 1) {   // it lands: one that still rang here stops, and is heard as if it kept its speed, or it would click
        for (unsigned m = 0; m < STICK_SHAPES; m++) sticks.left[m] += stick.swing[m] * perSample_;
        stick = {};
        stick.speed = in.hit[h].force * in.stv;
      }
      const bool touches = since < steps_;
      const float each = 1.0f / float(finer_);   // (speeds: by the shorter step, and back)
      float plate = 0, moving = 0, force = 0;
      if (touches) {
        plate = under(foot_[h], u, G);
        if (finer_ > 1) moving = (plate - under(foot_[h], before, G)) * each;
        if (since < 1) stick.place = -plate;   // it meets the plate however far that has swung
      }
      stick.speed *= each;
      for (float &swing : stick.swing) swing *= each;
      for (unsigned n = 0; n < finer_; n++) {
        float push = 0;
        if (touches) {
          float into = plate + stick.place;
          for (unsigned m = 0; m < STICK_SHAPES; m++) into += stick.bend[m];
          if (into > 0) push = in.stk * each * each * into * __builtin_sqrtf(into);
          stick.speed -= push / in.stm;
          stick.place += stick.speed;
          moving -= push * foot_[h].gives;
          plate += moving;
        }
        for (unsigned m = 0; m < STICK_SHAPES; m++) {
          stick.swing[m] = (stick.swing[m] - stiff_[m] * stick.bend[m] - push * give_[m]) * keep_[m];
          stick.bend[m] += stick.swing[m];
        }
        force += push * float(finer_);
      }
      stick.speed *= float(finer_);
      for (float &swing : stick.swing) swing *= float(finer_);
      if (force > 0) {
        pushes.force[h] = force / foot_[h].sum;
        pushes.struck = true;
      }
    }
  }

 private:
  static constexpr Cell REACH = 8;   // the most cells a tip reaches either way
  struct Foot { Cell i, j, n; float weight[(2 * REACH + 1) * (2 * REACH + 1)], sum = 0, gives = 0; };   // gives: how far a push on it moves it, over a cell's
  /** Where the plate is under a tip. */
  static float under(const Foot &foot, const float *u, Cell G) {
    float d = 0;
    for (Cell j = 0; j < foot.n; j++)
      for (Cell i = 0; i < foot.n; i++) d += foot.weight[j * foot.n + i] * u[(foot.j + j) * G + foot.i + i];
    return d / foot.sum;
  }
  float steps_, perSample_;
  unsigned finer_;                   // the stick's steps to one of the plate's
  float stiff_[STICK_SHAPES], keep_[STICK_SHAPES], give_[STICK_SHAPES];
  Foot foot_[4];
};

// ---- the microphone ----
//
// It hears what a bare disc sends through the air. Where the waves are shorter than the plate, every cell after its sound's travel
// time, and the same sound again, upside down, from round the rim; where they are longer, and the two faces' sounds all but cancel,
// the exact solution from how much of a few smooth shapes is in the plate's motion. ears.cpp makes the tables for both. What leaves
// the plate now is laid into a ring at the samples when it arrives.

/** Delays [from, to), with about this part's share of a table's entries. */
struct Delays { unsigned from, to; };
inline Delays shareOf(const std::uint32_t *start, const Part &part) {
  const Cell first = start[0], n = start[EAR_RING] - first;
  Delays d{0, 0};
  while (d.from < EAR_RING && start[d.from] < first + part.from(n)) d.from++;
  d.to = d.from;
  while (d.to < EAR_RING && start[d.to] < first + part.to(n)) d.to++;
  return d;
}

/** The speeds of blocks of four cells, after those of the E x E cells themselves: rows [from, to) of them. */
inline void blockSpeeds(float *speed, Cell E, Cell from, Cell to) {
  const Cell half = E / 2;
  for (Cell j = from; j < to; j++) {
    const float *a = speed + 2 * j * E, *b = a + E;
    float *block = speed + E * E + j * half;
    ALONG_ROW
    for (Cell i = 0; i < half; i++) block[i] = a[2 * i] + a[2 * i + 1] + b[2 * i] + b[2 * i + 1];
  }
}

/** What the speeds now send, by a table: into the ring, whose sample now is `at`. */
inline void sendOff(const PlateState &S, const std::uint32_t *start, Delays delays, float *ring, unsigned at) {
  const float *speed = S.speed, *weight = S.earWeight;
  const std::uint32_t *source = S.earSource;
  for (unsigned g = delays.from; g < delays.to; g++) {
    float a = 0, b = 0, c = 0, d = 0;   // four sums side by side: one alone would wait for each addition before the next
    std::uint32_t e = start[g];
    const std::uint32_t end = start[g + 1];
    for (; e + 4 <= end; e += 4) {
      a += weight[e] * speed[source[e]];
      b += weight[e + 1] * speed[source[e + 1]];
      c += weight[e + 2] * speed[source[e + 2]];
      d += weight[e + 3] * speed[source[e + 3]];
    }
    for (; e < end; e++) a += weight[e] * speed[source[e]];
    ring[(at + g) % EAR_RING] += a + (b + c + d);
  }
}

/** The sample at the microphone now, once every part has sent off its share: from E x E cells' speeds. (The first part alone.) */
inline float hear(PlateState &S, const PlateIn &in, Cell E, unsigned at, Sticks &sticks) {
  // the lows: how much of each smooth shape is moving, its sound laid out over the samples to come
  const Cell blocks = (E / 2) * (E / 2);
  const float *block = S.speed + E * E;
  float moving[EAR_SHAPES];
  static_assert(EAR_SHAPES % 4 == 0);
  for (unsigned a = 0; a < EAR_SHAPES; a += 4) {
    const float *q0 = S.earShape + a * blocks, *q1 = q0 + blocks, *q2 = q1 + blocks, *q3 = q2 + blocks;
    float z0 = 0, z1 = 0, z2 = 0, z3 = 0;
    ALONG_ROW
    for (Cell i = 0; i < blocks; i++) {
      z0 += q0[i] * block[i];
      z1 += q1[i] * block[i];
      z2 += q2[i] * block[i];
      z3 += q3[i] * block[i];
    }
    moving[a] = z0; moving[a + 1] = z1; moving[a + 2] = z2; moving[a + 3] = z3;
  }
  for (unsigned t = 0; t < S.earTaps; t++) {
    const float *late = S.earLate + t * EAR_SHAPES;
    float z = 0;
    for (unsigned a = 0; a < EAR_SHAPES; a++) z += late[a] * moving[a];
    S.lowOnWay[(at + t) % EAR_RING] += z;
  }
  // the paths' share, above them: Butterworth's second order twice (ears.hpp)
  const float half = float(EAR_CROSS / 2) / in.er, g = sine(half) / cosine(half), q = float(EAR_Q);
  float x = S.onWay[at];
  for (int i = 0; i < 4; i += 2) {
    float &a = sticks.filter[i], &b = sticks.filter[i + 1];
    const float high = (x - (q + g) * a - b) / (1.0f + g * (g + q)), band = g * high + a, low = g * band + b;
    a = g * high + band;
    b = g * band + low;
    x = high;
  }
  for (float &w : sticks.filter) if (size(w) < 1e-25f) w = 0;
  // the stick's own: its shapes' speeds, laid out like the lows. (It hears a change: from silence, none yet.)
  float swing[STICK_SHAPES];
  for (unsigned m = 0; m < STICK_SHAPES; m++) {
    swing[m] = 0;
    for (const Stick &stick : sticks.stick) swing[m] += stick.swing[m];
    swing[m] /= HEARD_RATE * in.dt;
  }
  if (sticks.heard == 0) for (unsigned m = 0; m < STICK_SHAPES; m++) sticks.left[m] = -swing[m];
  sticks.heard = 1;
  for (unsigned m = 0; m < STICK_SHAPES; m++) {
    const float z = swing[m] + sticks.left[m];
    if (z == 0) continue;
    const float *sound = S.stickSound + m * STICK_TAPS;
    const unsigned n = S.stickTaps, straight = least(EAR_RING - at, n);   // (then round the ring's end)
    float *ring = S.lowOnWay + at;
    SIDE_BY_SIDE
    for (unsigned t = 0; t < straight; t++) ring[t] += sound[t] * z;
    ring = S.lowOnWay;
    sound += straight;
    SIDE_BY_SIDE
    for (unsigned t = 0; t < n - straight; t++) ring[t] += sound[t] * z;
  }
  const float sample = x + S.lowOnWay[at];
  S.onWay[at] = S.lowOnWay[at] = 0;
  sticks.at = float((at + 1) % EAR_RING);
  return sample;
}

/** The plates at rest and unheard. */
inline void restPlates(PlateState &S) {
  rest(S);
  const Cell NN = Cell(S.G) * S.G;
  for (Cell i = 0; i < NN; i++) {
    S.lp[i] = S.bp[i] = S.hb[i] = S.wh[i] = S.dw[i] = S.qx[i] = S.qy[i] = S.pull[i] = 0;
    S.give[i] = 1;
  }
  const Cell G = S.G;
  for (Cell i = 0; i < NN; i++) S.corner[i] = i + G + 1 < NN ? 1.4f * 0.25f * (S.dk[i] + S.dk[i + 1] + S.dk[i + G] + S.dk[i + G + 1]) : 0.0f;
  for (StretchState &p : S.stretch.at) { p.r = stretchOf(0, 0); p.square = 0; }
  for (float &w : S.shapesWere.at) w = 0;
  S.correctFor = -1;
  S.sticks[0] = {};
  for (unsigned i = 0; i < EAR_RING; i++) S.onWay[i] = S.lowOnWay[i] = 0;
}

}  // namespace resonant
