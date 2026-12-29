// One thread's part of a batch of a grid instrument's simulation.
#pragma once

namespace resonant {

/** Whole bands of rows (grid_state.hpp BANDS). Where a part reads what another wrote, all of them wait for each other. */
struct Part {
  unsigned number = 0, of = 1;
  void (*barrier)(void *) = nullptr;   // waits for every part; crew: what it is given
  void *crew = nullptr;
  void wait() const { if (of > 1) barrier(crew); }
  /** Where this part's share of n things starts; the next part's start is its end. */
  template <class T> T from(T n) const { return n * number / of; }
  template <class T> T to(T n) const { return n * (number + 1) / of; }
  bool first() const { return number == 0; }
};

}  // namespace resonant
