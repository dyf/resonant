// The grid core: runs one instrument's simulation (src/grid_kernels.hpp) on a state of its own.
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

struct GridState;    // src/grid_state.hpp
struct PlateState;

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

  /**
   * Simulate k audio samples: P the parameters (spec.params order), ex the voice's excitation (advanced k samples),
   * K steps a sample, fs the simulation rate. Returns the k mic samples (valid until the next call).
   */
  std::span<const float> run(unsigned k, const double *P, Excitation &ex, unsigned K, double fs);
  /** The same with the parameter block already written (params(): layout(spec).size bytes). */
  std::span<const float> runBlock();
  void *params() { return spec_.kernels.params(S_.get()); }
  /** The whole state, spec().kernels.size bytes (no pointers: the same bytes natively; test/native/trace.js). */
  const void *raw() const { return S_.get(); }

  /** The displacement now and one step earlier, and the energy (valid until the next run). */
  std::span<float> cur();
  std::span<float> prev();
  std::span<float> energy();
  /** A carried value, by its place in the spec's carries. */
  std::span<float> carry(std::size_t i) { return {spec_.kernels.carry(S_.get(), unsigned(i)), grid_.NN}; }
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
  GridState &state() const;
  PlateState &plates() const;   // (only of a cymbal or a hi-hat: Spec::stick)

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
