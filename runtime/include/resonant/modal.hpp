// Playing an instrument's linear part as a bank of modes (docs/native.md, step 3, module 5; src/modal/bank.js,
// policy.js, engine.js): the coefficient tables, when to use the modes and when the grid, and the modal engine
// with its hand-overs to and from the grid.
//
// The per-sample work is the md_* C in dist/kit.c, as in the page; around it, arithmetic is in double in the
// JavaScript's order, so the engine plays the same samples (test/runtime/modal.test.js).
#pragma once
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "resonant/core.hpp"
#include "resonant/grid.hpp"
#include "resonant/modes.hpp"
#include "resonant/params.hpp"
#include "resonant/spec.hpp"

namespace resonant {

inline constexpr double AUDIBLE_HZ = 20000;   // modes above this are dropped

/** The linear recursion's weights for parameters P (spec.modal: k, s0, s1, s2; s2 0 without one). */
struct ModalCoef {
  double k, s0, s1, s2;
};
ModalCoef modalCoef(const Spec &spec, const double *P);
/** The plate coupling's strength for parameters P (0 without one). */
double modalNonlinear(const Spec &spec, const double *P);

/**
 * Coefficient tables for modes 0..M-1 (those below AUDIBLE_HZ and stable), mode-major as md_run reads them:
 *   C     6M: p00 p01 p10 p11 (per sample) and o0 o1 (mic, before the mic weight)
 *   kin   2K M, kout K M (kout before the mic weight)
 *   cos, inv  per-step cos(theta) and 1/sin^2(theta), for amplitude estimates
 */
struct Bank {
  unsigned M = 0, K = 0;
  double fs = 0;
  std::vector<float> C, kin, kout, cos, inv;
};
Bank makeBank(const Modes &modes, const ModalCoef &coef, unsigned K, double fs);

/* ------------------------------ policy ------------------------------ */

inline constexpr double QUIET = 3e-3;     // the coupling's energy, as a fraction of the linear, to hand back below
inline constexpr double MIN_GRID = 0.05;  // seconds the grid runs at least

/** What the policy weighs a grid state with: the stress modes (nullptr: none) and the probed stiffness. */
struct PolicyContext {
  const StressModes *airy = nullptr;
  const Csr *B = nullptr;
};
/** Does the next batch of k samples need the grid (the finger, or a hit with the coupling on)? */
bool needsGrid(const Spec &spec, const double *P, const Excitation &ex, unsigned k);
/** The coupling's energy as a fraction of the linear energy, for grid state (u, up). */
double crashLevel(const Spec &spec, const double *P, const Grid &grid, const float *u, const float *up,
                  const PolicyContext &ctx);
/** Can the grid hand back to the modes now? since: seconds the grid has run. */
bool canUseModes(const Spec &spec, const double *P, const Grid &grid, const Excitation &ex, const float *u,
                 const float *up, double since, unsigned k, const PolicyContext &ctx);

/* ------------------------------ engine ------------------------------ */

/** A grid state rebuilt from the modes. */
struct GridState {
  std::vector<float> cur, prev, e;
  std::map<std::string, std::vector<float>> carries;
  double r = 0;   // the coupling's SAV variable for cur: sqrt(2 (V + EPS))
};

class ModalEngine {
 public:
  static constexpr unsigned MAX_BATCH = 4096;   // samples per md_run call
  static constexpr unsigned HITS = 4;

  explicit ModalEngine(const Spec &spec);

  bool ready() const { return modes_ && bank_.K; }
  unsigned count() const { return bank_.K ? bank_.M : 0; }
  const Bank &bank() const { return bank_; }

  /** Modes from solveModes, the operators they came from (for carries), stress modes for the coupling (or null). */
  void setModes(std::shared_ptr<const Modes> modes, const Grid &grid, std::shared_ptr<const Operators> ops,
                std::shared_ptr<const StressModes> airy = nullptr);
  void setParams(const double *P, unsigned K, double fs);
  void setMic(int mk);
  void reset();

  /** n mic samples from ex.samp with ex's hits (ex is not advanced); valid until the next call. */
  std::span<const float> run(unsigned n, const Excitation &ex);
  /** Take over from the grid: displacement now and one step earlier (NN each). */
  void fromGrid(const float *cur, const float *prev);
  /** Hand over to the grid. */
  GridState toGrid();
  /** Displacement and a smooth amplitude envelope over the grid (NN each), for drawing; valid until the next call. */
  std::pair<std::span<const float>, std::span<const float>> field(double decay = 1);
  /** The step changed length (ratio = old / new): keep each mode's velocity. */
  void retime(double ratio);
  /** Seed the envelope from a grid engine's energy field (NN). */
  void setGlow(const float *e);
  PolicyContext ctx() const;

  /** The modes' state (count each): displacement now and one step earlier. */
  std::span<float> x() { return x_; }
  std::span<float> y() { return y_; }

 private:
  void weigh();
  const std::vector<float> &hitWeights(const Hit &h);

  const Spec &spec_;
  std::shared_ptr<const Modes> modes_;
  std::shared_ptr<const Operators> ops_;
  std::shared_ptr<const StressModes> airy_;
  Grid grid_;
  std::vector<std::int32_t> at_;
  Bank bank_;
  int mk_ = -1;
  unsigned ver_ = 0;
  std::vector<double> P_;
  std::vector<float> x_, y_, C_, proj_, kin_, kout_, F_, tape_, u_, w_, e_, out_, fu_, fe_;
  struct Cached {
    Hit h;
    unsigned ver;
    std::vector<float> p;
  };
  std::vector<Cached> cache_;
};

}  // namespace resonant
