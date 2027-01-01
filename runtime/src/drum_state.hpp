// The two-head drum's state (resonant/drum.hpp): private to drum_engine.cpp, which sets it up and strikes it, and drum_step.cpp and
// drum_wires_step.cpp, which are compiled as the kernels are. What doesn't change while it plays they read from the model.
#pragma once
#include <vector>

#include "floats.hpp"
#include "resonant/drum.hpp"

namespace resonant {

struct DrumState {
  /** The stick of the other hand, still bouncing (buzz) as this one strikes: as a beater's in Moving. */
  struct Stick {
    float zb = 0, vb = 0, dprev = 0, Fc = 0, buzz = 0, rest = 0;
  };
  /** What goes on when the drum is retuned. */
  struct Moving {
    float zb = 0, vb = 0, hold = 0, push = 0;                       // the beater: where it is (m, into the head), its speed, what holds it there, the foot
    float dprev = 0, Fc = 0;                                        // how deep it was in the head, and its force
    float buzz = 0, rest = 0;                                       // 1: pressed and left to bounce, -1: lifted off; how long it has lain on the head (s)
    Stick other;
    float UMm = 0, UMf[2] = {}, Qf[2] = {};                         // the room: its masses' flows, on both heads together and each face; its springs
    float r[2] = {};                                                // the heads' stretching, sqrt(2 V)
    float mx = 0, my1 = 0, my2 = 0;                                 // the inside mic's diaphragm
    float UnPrev = 0, UfPrev = 0, round = 0;                        // what the heads pushed out a step ago; its share round the shell
  } now;
  float wm1 = 0, wm2 = 0, xm1 = 0, fm1 = 0, fm2 = 0, fx1 = 0;       // the close mic's last readings, of the top head and of the bottom one off the floor
  Floats u, up, q, qp;                                              // the heads' modes and the air's, now and a step ago
  Floats OTHER;                                                     // how they see the other hand's stick
  Floats KIN, TOP, TOS;                                             // how the modes see the beater where it lands, and the close mic
  std::vector<float> w0, w1, wd;                                    // the wires now and a step ago, their ends with them; how deep each point was
  std::vector<float> around, floor;                                 // on their way: round the shell to the front mic, off the floor to the close one
  unsigned aroundAt = 0, floorAt = 0;
  float Kb = 0, pb = 0, lb = 0, gFront = 0, gTop = 0;               // the beater's face; the mics' gains
  float still = 0;                                                  // a loss that stills the wires as they are first laid on the head (0: they play)
  Floats F, z;                                                      // room for the step: the pushes on the modes, then where they go; the air's
};

/** n samples at the inside and front mics (Pa). */
void drumSteps(const DrumModel &K, DrumState &S, unsigned n, float *inside, float *front);
/** The beater leaves the pedal at v m/s, hold pushing it on (N); buzz: pressed, and left to bounce. */
void drumStroke(const DrumModel &K, DrumState &S, float v, float hold, bool buzz);
/** The wires a step on, and their push on the bottom head (into S.F). */
void wiresStep(const DrumModel &K, DrumState &S);

}  // namespace resonant
