// Arrays for the instruments' steps (drum_step.cpp, string_step.cpp, piano_step.cpp).
#pragma once
#include <cstddef>
#include <new>
#include <vector>

namespace resonant {

/** Floats that start on a cache line, so that no eight of them lie across two. */
template <class T> struct OnLine {
  using value_type = T;
  static constexpr std::align_val_t LINE{64};
  OnLine() = default;
  template <class U> OnLine(const OnLine<U> &) {}
  T *allocate(std::size_t n) { return static_cast<T *>(::operator new(n * sizeof(T), LINE)); }
  void deallocate(T *p, std::size_t) { ::operator delete(p, LINE); }
  bool operator==(const OnLine &) const = default;
};
using Floats = std::vector<float, OnLine<float>>;

}  // namespace resonant
