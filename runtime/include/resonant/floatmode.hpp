#pragma once
// The floating-point mode the engine computes in, whatever its caller's: the default one (round to nearest, subnormals
// kept, as WebAssembly always has it). A host may have set its thread to flush subnormals to zero, as audio software
// does, and a new thread may inherit that: the chaotic pieces (the snare, the cymbals) then come out otherwise.
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace resonant {

/** The engine's mode while this lives, then the caller's again. */
class FloatMode {
 public:
#if defined(__x86_64__) || defined(_M_X64)
  FloatMode() : was_(_mm_getcsr()) { _mm_setcsr(0x1f80); }
  ~FloatMode() { _mm_setcsr(was_); }

 private:
  unsigned was_;
#elif defined(__aarch64__)
  FloatMode() {
    __asm__ volatile("mrs %0, fpcr" : "=r"(was_));
    __asm__ volatile("msr fpcr, %0" : : "r"(0ul));
  }
  ~FloatMode() { __asm__ volatile("msr fpcr, %0" : : "r"(was_)); }

 private:
  unsigned long was_;
#else
  FloatMode() {}
  ~FloatMode() {}   // (not trivial, so that an unused one is not warned about)
#endif

 public:
  FloatMode(const FloatMode &) = delete;
  FloatMode &operator=(const FloatMode &) = delete;
};

}  // namespace resonant