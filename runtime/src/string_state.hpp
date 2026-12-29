// The strings' state (resonant/strings.hpp): private to strings.cpp, which sets it up and changes it, and string_step.cpp, which
// is compiled as the kernels are.
#pragma once
#include <vector>

#include "floats.hpp"
#include "resonant/strings.hpp"

namespace resonant {

/** One string: a list of modes, first its swing up and down (from .. along), then its swing along the body (along .. to). */
struct OneString {
  unsigned from = 0, along = 0, to = 0;
  float beta = 0;                  // the stretch
  float dist = 0, mg = 0;          // how high it is over the pickups' poles (m), and its steel there
  // where it is stopped: the fret, the action (m), the pickups' blend; the stretch at which it could meet a fret; its modes' norm
  unsigned fret = 0;
  float action = 0, blend = 0, lim = 0, norm = 0;

  /** What goes on when its tables change. */
  struct Moving {
    float tp = 0, fp = 0, tr = 0, ts = 0;       // a pluck: how long ago (s), its force (N), the seconds it rises over and slips off over
    float dm = 0;                               // the hands' damping (1/s)
    float bt = 0, bT = 0, vd = 0, vdT = 0;      // a bend's tension and the vibrato's depth, now and to be (N)
    float r = 0;                                // the stretch, sqrt(2 V)
    float ya = 0, za = 0, yb = 0, zb = 0;       // where it last was over the two pickups, up and along
  } now;
};

struct StringState {
  float h = 0, touch = 0;                       // the step (s); how a finger on a string damps it (1/s)
  float bendA = 0, vibC = 0, vibS = 0;          // how fast a bend comes; the vibrato's turn a step
  float give = 0;                               // how far the bridge moves (m/N)
  float Kf = 0, relief = 0;                     // the frets' stiffness; the neck's bow (m)
  float off = 0, pole2 = 0;                     // the pickups' poles: how far beside the string (m), and their size squared
  float vc = 1, vs = 0;                         // the vibrato's turn, one hand for all the strings
  unsigned row = 0, frets = 0, reach = 0;       // modes a row of fret.SZ; frets on the neck; how many past its own a string can meet
  std::vector<OneString> strings;
  StringTables t;                               // the modes, in STRING_TABLES order (the last empty where no bridge gives)
  Floats u, up, pluck, next;                    // their motion now and a step ago; the plucking hand's weights; room for the step
  FretTables fret;
};

/** n samples of the pickups. */
void stringSteps(StringState &S, unsigned n, float *out);
/** Where a string is over the pickups, read anew after its tables changed (else the flux would jump). */
void stringOver(const StringState &S, OneString &s);

}  // namespace resonant
