// The grid instruments' simulations alone, as a shared library for test/native/kernels.py: they replay what WebAssembly recorded
// (test/native/trace.js), with nothing of the engine round them.
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "../src/grid_kernels.hpp"

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

using namespace resonant;

namespace {
const Kernels *kernels(const char *id) {
  return !std::strcmp(id, "drum") ? &membraneKernels : !std::strcmp(id, "cymbal") ? &cymbalKernels : !std::strcmp(id, "hihat") ? &hihatKernels : nullptr;
}
}  // namespace

/** The calling thread takes numbers too small for a float's full precision as 0, as audio programs have it. */
API void kernels_flush_tiny() {
#if defined(__x86_64__)
  _mm_setcsr(_mm_getcsr() | 0x8040);
#elif defined(__aarch64__)
  unsigned long r;
  __asm__ volatile("mrs %0, fpcr" : "=r"(r));
  __asm__ volatile("msr fpcr, %0" : : "r"(r | 1ul << 24));
#endif
}
/** How big an instrument's state is, in bytes; where its parameters are; where its samples. */
API unsigned kernels_size(const char *id) { return unsigned(kernels(id)->size); }
API void *kernels_params(const char *id, void *state) { return kernels(id)->params(state); }
API const float *kernels_tape(void *state) { return static_cast<GridState *>(state)->tape; }
/** Part `number` of `of` of a batch; wait(ctx): until every part has got there. Returns the samples made (the first part). */
API unsigned kernels_run(const char *id, void *state, unsigned number, unsigned of, void (*wait)(void *), void *ctx) {
  return kernels(id)->run(state, Part{number, of, wait, ctx});
}
