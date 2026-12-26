// The grid core: drives one instrument's kernels (dist/kit.c) on a state of its own (docs/native.md, step 3,
// module 4; src/cpu/core.js).
#pragma once
#include <cstddef>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "resonant/grid.hpp"
#include "resonant/params.hpp"
#include "resonant/spec.hpp"

namespace resonant {

/** Where the kernels' arrays are: Kernels::addr's argument (src/engine/c.js ADDR). */
enum Addr : int {
  A_PARAMS = 0, A_STATE = 1, A_ENERGY = 2, A_TAPE = 4, A_MASK = 5, A_ROW_LO = 6, A_ROW_HI = 7,
  A_FIELD = 10,   // + field number
  A_CARRY = 20,   // + carry number
  A_STRESS = 30,  // the von Karman stress modes, (airyModes + 2) x NN
  A_STICK = 32,   // the sticks' state (src/engine/stick.js)
  A_EAR_START = 33, A_EAR_SOURCE = 34, A_EAR_WEIGHT = 35,   // what reaches the microphone when (resonant/ears.hpp)
  A_EAR_SOUND = 36,   // the sound on its way to it, by sample (stick.js EAR_RING)
  A_SHELL = 37, A_SHELL_WAS = 38,   // the curved plate's smooth shapes, and how much of each a sample ago (src/engine/shell.js)
  A_EAR_SHAPE = 40, A_EAR_LATE = 41, A_EAR_TAPS = 42, A_EAR_LOW = 43, A_STICK_SOUND = 44, A_STICK_TAPS = 45,   // the microphone's low half: ears.hpp shape, late, taps; its sound on the way
  A_EAR_PAIR = 46,   // two plates: where the table of what their difference sends starts, by delay (ears.hpp PairTable; in the same arrays, after the other)
  A_VK = 31,      // the coupling's two control words: [1] the number of stress modes
};

/** In-plane stress modes for the von Karman coupling, over the inside cells, scaled (src/engine/coupling.js). */
struct StressModes {
  CouplingKind kind = CouplingKind::vk;   // stretching: none (na = 0), and its energy is local (resonant/coupling.hpp)
  unsigned na = 0, NI = 0;   // modes, inside cells
  std::vector<float> psi;    // na x NI
};

class Core {
 public:
  explicit Core(const Spec &spec);
  Core(const Core &) = delete;
  Core &operator=(const Core &) = delete;

  const Spec &spec() const { return spec_; }
  const Grid &grid() const { return grid_; }

  /** Load a grid: mask, row spans, fields; then zero the state. */
  void setup(Grid grid);
  void reset();
  /** Become a copy of another core of the same instrument: its grid and its whole state. */
  void copyFrom(const Core &o);
  /** The stress modes for the coupling (nullptr switches the von Karman coupling off; a stretching one needs none). */
  void setStress(const StressModes *modes);

  /**
   * Simulate k audio samples: P the parameters (spec.params order), ex the voice's excitation (advanced k samples),
   * K steps a sample, fs the simulation rate. Returns the k mic samples (valid until the next call).
   */
  std::span<const float> run(unsigned k, const double *P, Excitation &ex, unsigned K, double fs);
  /** The same with the parameter block already written (params(): layout(spec).size bytes). */
  std::span<const float> runBlock();
  void *params() { return at<void>(A_PARAMS); }
  /** The whole state, spec().kernels.size() bytes (no pointers: the same bytes natively; test/native/trace.js). */
  const void *raw() const { return S_.get(); }

  /** The displacement now and one step earlier, and the energy (valid until the next run). */
  std::span<float> cur();
  std::span<float> prev();
  std::span<float> energy();
  /** A carried value, by its place in the spec's carries. */
  std::span<float> carry(std::size_t i) { return {at<float>(A_CARRY + int(i)), grid_.NN}; }
  /** The step got `ratio` times shorter: the sticks' speeds, per step, with it. */
  void retimeSticks(double ratio);
  /** The sound on its way to the microphone gone (it is laid out by sample: another rate cannot take it over). */
  void hush();
  /** How many samples after a cell moves its sound can still arrive (0: a microphone on the plate). */
  unsigned reach() const;
  /** Load a state: displacement now and before, carried values by name, energy (empty: kept). */
  void setState(std::span<const float> cur, std::span<const float> prev,
                const std::map<std::string, std::vector<float>> &carries = {}, std::span<const float> e = {});

 private:
  template <class T>
  T *at(int what) const { return static_cast<T *>(spec_.kernels.addr(S_.get(), what)); }

  struct Free {
    void operator()(void *p) const;
  };
  const Spec &spec_;
  Layout lay_;
  std::unique_ptr<void, Free> S_;
  void listen(std::uint32_t mk, double height, double travel, double strike, double fs);
  Grid grid_;
  Grid plate_;   // one of two plates' own (Spec::plate)
  const Grid &heard() const { return spec_.plate > 0 ? plate_ : grid_; }   // the grid the microphone's tables are for
  double ear_[5] = {-1, 0, 0, 0, 0};   // the cell, height, travel, stick's place and rate the ear tables are for
};

}  // namespace resonant
