// The grid instruments, each described in a file of its own: its outline and fields, its physical values, and what its controls
// are as parameters of its step (spec.hpp says what each part is).
#pragma once
#include <cstring>
#include <type_traits>

#include "resonant/spec.hpp"

namespace resonant {

Spec drumSpec();     // drum_spec.cpp
Spec cymbalSpec();   // cymbal_spec.cpp
Spec hihatSpec();    // hihat_spec.cpp

/** How many numbers a struct of numbers alone holds. */
template <class T>
constexpr std::size_t COUNT = sizeof(T) / sizeof(double);
/** Such a struct from a list, in the order of its members, and back. */
template <class T>
T readAs(const double *list) {
  static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % sizeof(double) == 0);
  T t;
  std::memcpy(&t, list, sizeof(T));
  return t;
}
template <class T>
void writeTo(double *list, const T &t) {
  static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % sizeof(double) == 0);
  std::memcpy(list, &t, sizeof(T));
}

}  // namespace resonant
