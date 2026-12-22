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
  Grid grid_;
};

}  // namespace resonant
