// The two-head drum's model in its parts: a private header of the runtime's, for the drum_*.cpp files.
#pragma once
#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <vector>

#include "resonant/drum.hpp"
#include "resonant/eigh.hpp"
#include "resonant/params.hpp"
#include "resonant/pmath.hpp"

namespace resonant::drumparts {

inline constexpr double PI = std::numbers::pi;
inline constexpr unsigned MMAX = 40;
inline constexpr double XMAX = 520;
inline constexpr double LOW = 20;   // shapes with j below this feel the lugs; the finer ones mix too little to hear (0.2-0.5 dB, no pitch)
inline constexpr unsigned WIRED_MOST = 4096;   // the bottom head's shapes the wires' kernel has room for (src/parts/components.js eu)

/** JavaScript's Math.round: the nearest integer, halves up. */
inline double jsRound(double x) {
  const double r = std::floor(x);
  return x - r >= 0.5 ? r + 1 : r;
}
inline double hyp(double x, double y) { return jsHypot(x, y); }

/* ------------------------------ a head's shapes (drum_head.cpp) ------------------------------ */

/** J_m on a uniform grid for m = 0..M, with cubic (Catmull-Rom) interpolation. */
struct BesselTable {
  unsigned M, n;
  double dx;
  std::vector<double> T;
  BesselTable(unsigned M_, double xmax, double dx_ = 0.02) : M(M_), dx(dx_) {
    n = unsigned(std::ceil(xmax / dx)) + 3;
    T.resize(std::size_t(M + 1) * n);
    for (unsigned i = 0; i < n; i++) {
      const std::vector<double> J = besselJAll(i * dx, M);
      for (unsigned m = 0; m <= M; m++) T[std::size_t(m) * n + i] = J[m];
    }
  }
  double at(unsigned m, double x) const {
    const double t = x / dx;
    const double i = std::min(double(n - 3), std::max(1.0, std::floor(t))), f = t - i;
    const std::size_t o = std::size_t(m) * n + std::size_t(i);
    const double p0 = T[o - 1], p1 = T[o], p2 = T[o + 1], p3 = T[o + 2];
    return p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)));
  }
};
const BesselTable &table();
/** Zeros of J_m below xmax, cached per m. */
std::vector<double> jZeros(unsigned m, double xmax);
/** Zeros of J_m' (small arguments only: air modes). */
std::vector<double> jpZeros(unsigned m, double xmax);

/** The beater's face: a disc of radius rad centred x0 from the axis, on the x axis. */
struct Disc {
  double x0, rad;
};
inline Disc beaterDisc(double x0, double rad) { return {x0, rad}; }
/** A head mode's mean displacement over the beater's face: how hard a stroke there pushes it. */
double discWeight(const BesselTable &T, unsigned m, double j, double a, double norm, const Disc &d);
/** An angular factor: cos(m t), or sin(m t) for the shape turned a quarter wave. */
inline double turned(int sg, double x) { return sg ? pm::sin(x) : pm::cos(x); }

/** Weights given for the even head's low shapes (the first of w), as the uneven head's shapes see them. */
template <class T>
std::vector<T> mixed(const LugShapes *lugs, std::vector<T> w) {
  if (!lugs) return w;
  const std::size_t N = lugs->shapes.size();
  std::vector<T> out = w;
  for (std::size_t q = 0; q < N; q++) {
    double s = 0;
    for (std::size_t i = 0; i < N; i++) s += lugs->V[q * N + i] * double(w[i]);
    out[q] = T(s);
  }
  return out;
}

/** A close mic over the batter, without the travel time: fills TOP0. */
void closeMic(const std::vector<HeadMode> &kept, double a, double fm, double hm, std::vector<float> &TOP0);
/** The mic over the batter, with the time sound takes to it from each point of the head: fills TOP0 and TOS0. */
void travelMic(const std::vector<HeadMode> &kept, double a, double fm, double hm, std::vector<float> &TOP0, std::vector<float> &TOS0, double cut = 0, int head = 0,
               double share = 1);
/** The close mic's weights when it sits at angle psi from the stroke's direction: TOP then TOS. */
std::vector<float> micTurn(const DrumModel &K, double psi);
/** The weights of a stroke x0 metres from the centre at angle phi. */
std::vector<float> landing(const DrumModel &K, double x0, double phi);
/** The low shapes of a head whose lugs are not equally tight. */
std::shared_ptr<const LugShapes> lugShapes(double spread);
/** How many times heavier the air makes a head's shape m, j (kg/m2 sig). */
double airMass(unsigned m, double j, double sig, const DrumParams &P);
/** What a head's shape m, j, moving at w, loses to the air on its open side, 1/s. */
double radiates(unsigned m, double j, double w, double norm, double Jm1, double a);
/** Overlap of a head mode with an air mode. */
double overlap(const HeadMode &mode, const AirMode &cm, double a);

/* ------------------------------ the snare wires (drum_wires.cpp) ------------------------------ */

/** Which class of shapes, by how they are even or odd about the wires' axes. */
inline unsigned wireClass(const HeadMode &md) { return 2 * unsigned(md.sg) + ((md.m + unsigned(md.sg)) & 1); }
WireModel wireModel(const DrumParams &P, const std::vector<HeadMode> &kept, const std::vector<float> &UDH, double h);

}  // namespace resonant::drumparts
