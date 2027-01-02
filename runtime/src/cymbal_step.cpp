// A cymbal's step: one plate (plate_step.hpp), its middle resting on felts.
#include "grid_kernels.hpp"
#include "plate_step.hpp"

namespace resonant {
namespace {

constexpr float HAND = 0.2345f;   // s: how soon the hand stops the stick's ring

template <Touch TOUCH>
void sweep(CymbalState &S, Corrected &bends, const Pushes &pushes, float mu2, const float *u, float *next, const Part &part) {
  const CymbalIn in = S.in;   // (copied: the cell loop need not read it again)
  const float press = pushes.finger;
  sweepCells(S, bends, u, next, part.from(BANDS), part.to(BANDS), CELL(Plate<0>, Cell i, Cell j, Cell k, const Bent &bent, float &give) {
    const float c = u[k], finger = TOUCH == Touch::none ? 0.0f : S.finger[k];
    const float loss = in.s0 + in.fdamp * finger + in.sf * S.felt[k];
    give = 1.0f / (1.0f + loss);
    // (from c, by how far it moved: 2 c - before over 1 + loss rounds so that a plate free to tilt can slowly tip over)
    const float moves = (1.0f - loss) * (c - next[k]) + metal(S, in, mu2, u, k, bent) - in.rk * S.clamp[k] * c;
    float to = c + moves * give - press * finger;
    if constexpr (TOUCH == Touch::hits) to -= struckBy(in, pushes, i, j);
    return to;
  });
}

/** Each cell's speed, and each block's. */
void speeds(CymbalState &S, const float *u, const float *before, float perSample, const Part &part) {
  const Cell G = S.G, from = part.from(G / 2), to = part.to(G / 2);
  float *speed = S.speed;
  SIDE_BY_SIDE
  for (Cell k = 2 * from * G; k < 2 * to * G; k++) speed[k] = (u[k] - before[k]) * perSample;
  blockSpeeds(speed, G, from, to);
}

}  // namespace

void cymbalReset(CymbalState &S) { restPlates(S), reaches(S); }
void cymbalRestretch(CymbalState &S) { restretch(S); }

unsigned cymbalRun(CymbalState &S, const Part &part) {
  const CymbalIn in = S.in;
  const Cell G = S.G, NN = G * G, from = S.band[part.from(BANDS)], to = S.band[part.to(BANDS)];
  const Strokes strokes(S, in, HAND);
  const Delays delays = shareOf(S.earStart, part);
  const bool finger = fingerTouches(in), stretches = in.vk > 0;
  if (finger) placeFinger(S, in, from, to);
  if (stretches && S.stretch[0].strength != in.vk) {
    part.wait();
    if (part.first()) restretch(S);
    part.wait();
  }
  correctAgain(S, part);
  const unsigned curved = curveEvery(in);
  // every part follows these alike; the first keeps them for the next batch
  StretchState stretch = S.stretch[0];
  Sticks sticks = S.sticks[0];
  Smooth smooth;
  Corrected bends;
  for (unsigned i = 0; i <= SHELL_PLACES; i++) smooth.were[i] = S.shapesWere[i];
  const unsigned at = unsigned(sticks.at);
  unsigned now = S.now, made = 0;

  for (unsigned s = 0; s < in.steps; s++) {
    const float *u = S.moved + now * NN;
    float *next = S.moved + (1 - now) * NN;   // (a step ago, until the sweep)
    Pushes pushes;
    const bool lookedBack = strokes.step(in, u, next, G, s, sticks, pushes);
    if (finger) pushes.finger = fingerForce(in, s);
    if (stretches) stretchPull(S, u, s, &stretch, part);
    if (s % in.K == 0) {   // a sample
      if (in.sh > 0 && (at + made) % curved == 0) followCurve(S, u, float(in.K * curved), in.kr, smooth, part);
      speeds(S, u, next, 1.0f / (HEARD_RATE * in.dt), part);
      part.wait();
      sendOff(S, S.earStart, delays, S.onWay, at + made);
      part.wait();
      if (part.first()) S.tape[made] = hear(S, in, G, (at + made) % EAR_RING, sticks);
    }
    else if (lookedBack) part.wait();   // (the sweeps write over what the stick looked at; a sample's waits do as well)
    const float mu2 = in.mu2 + in.mu2_step * float(s);
    if (pushes.struck) sweep<Touch::hits>(S, bends, pushes, mu2, u, next, part);
    else if (finger) sweep<Touch::finger>(S, bends, pushes, mu2, u, next, part);
    else sweep<Touch::none>(S, bends, pushes, mu2, u, next, part);
    if (stretches) {
      part.wait();
      stretchStep(S, next, &stretch, part);
    }
    if (s % GLOW_STEPS == GLOW_STEPS - 1) glowOn(S, next, in.glowKept, from, to);
    if (s % in.K == in.K - 1) made++;
    now = 1 - now;
    part.wait();   // the next step reads its neighbours' cells
  }

  letGo(S.moved, 2 * NN, part, 1e-25f);
  if (part.first()) {
    if (stretches && in.steps > 0) addSquares(S, in.steps - 1, &stretch);
    S.now = now;
    S.stretch[0] = stretch;
    S.sticks[0] = sticks;
    for (unsigned i = 0; i <= SHELL_PLACES; i++) S.shapesWere[i] = smooth.were[i];
  }
  return made;
}

}  // namespace resonant
