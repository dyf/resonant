// The shaped drum's step: a stretched skin (the wave equation) held at its rim, whose high tones die sooner than its low ones.
#include "grid_step.hpp"
#include "grid_kernels.hpp"

namespace resonant {
namespace {

/** Rows [from, to) a step on: u is the skin now, up a step ago, where the next step goes. */
template <Touch TOUCH>
void sweep(MembraneState &S, const Pushes &pushes, float c2, const float *u, float *up, Cell from, Cell to) {
  const Cell G = S.G;
  const MembraneIn in = S.in;   // (copied: the cell loop need not read it again)
  const float press = pushes.finger;
  for (Cell j = from; j < to; j++) {
    const Span row = wholeVectors(S.lo[j], S.hi[j], G);
    ALONG_ROW
    for (Cell i = row.from; i < row.to; i++) {
      const Cell k = j * G + i;
      const float c = u[k], lap = u[k - 1] + u[k + 1] + u[k - G] + u[k + G] - 4.0f * c;
      const float finger = TOUCH == Touch::none ? 0.0f : S.finger[k];
      const float loss = in.s0 + in.fdamp * finger;
      float next = (2.0f * c - (1.0f - loss) * up[k] + c2 * lap + in.s1 * (lap - S.lp[k])) / (1.0f + loss) - press * finger;
      if constexpr (TOUCH == Touch::hits) next -= struckBy(in, pushes, i, j);
      S.lp[k] = lap;
      up[k] = next * S.mask[k];
    }
  }
}

}  // namespace

void membraneReset(MembraneState &S) {
  rest(S);
  for (Cell i = 0; i < Cell(S.G) * S.G; i++) S.lp[i] = 0;
}

unsigned membraneRun(MembraneState &S, const Part &part) {
  const MembraneIn in = S.in;
  const Cell G = S.G, NN = G * G, from = S.band[part.from(BANDS)], to = S.band[part.to(BANDS)];
  // the microphone hears five cells' mean: kept off the grid's edge, where a cell has fewer neighbours
  const Cell mic = most(G + 1, least(NN - G - 2, Cell(in.mic)));
  const bool finger = fingerTouches(in);
  if (finger) placeFinger(S, in, from, to);
  unsigned now = S.now, made = 0;
  float heard = 0;
  for (unsigned s = 0; s < in.steps; s++) {
    // a stroke: a smooth push, as long as the stick touches
    Pushes pushes;
    for (int h = 0; h < 4; h++) {
      const float done = (float(s) - in.time[h].start) / most(in.time[h].last, 1.0f);
      if (!(done >= 0.0f && done < 1.0f)) continue;
      const float rise = sine(3.14159265f * done);
      pushes.force[h] = in.hit[h].force * rise * rise;
      pushes.struck = true;
    }
    if (finger) pushes.finger = fingerForce(in, s);
    const float *u = S.moved + now * NN;
    float *next = S.moved + (1 - now) * NN;
    if (part.first()) {
      heard += u[mic] + 0.5f * (u[mic - 1] + u[mic + 1] + u[mic - G] + u[mic + G]);
      if (s % in.K == in.K - 1) {
        S.tape[made++] = heard / (3.0f * float(in.K));
        heard = 0;
      }
    }
    const float c2 = in.c2 + in.c2_step * float(s);
    if (pushes.struck) sweep<Touch::hits>(S, pushes, c2, u, next, from, to);
    else if (finger) sweep<Touch::finger>(S, pushes, c2, u, next, from, to);
    else sweep<Touch::none>(S, pushes, c2, u, next, from, to);
    if (s % GLOW_STEPS == GLOW_STEPS - 1) glowOn(S, next, in.glowKept, from, to);
    now = 1 - now;
    part.wait();   // the next step reads its neighbours' cells
  }
  letGo(S.moved, 2 * NN, part, 1e-25f);
  if (part.first()) S.now = now;
  return made;
}

}  // namespace resonant
