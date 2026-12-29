// The grid instruments' simulations behind one table each (Kernels), for the core and the crew, which run any of them alike.
#include "grid_kernels.hpp"

namespace resonant {
namespace {

template <class S> S &as(void *state) { return *static_cast<S *>(state); }

float *drumField(void *, unsigned) { return nullptr; }
float *drumCarry(void *state, unsigned) { return as<MembraneState>(state).lp; }

// (in the order of Spec::fields and Spec::carries)
float *cymbalField(void *state, unsigned i) {
  CymbalState &S = as<CymbalState>(state);
  Field *const all[] = {&S.dk, &S.clamp, &S.felt};
  return *all[i];
}
float *hihatField(void *state, unsigned i) {
  HihatState &S = as<HihatState>(state);
  Field *const all[] = {&S.dk, &S.top, &S.clamp, &S.gap};
  return *all[i];
}
template <class S> float *plateCarry(void *state, unsigned i) {
  S &s = as<S>(state);
  if constexpr (S::PLATES == 2)
    if (i == 5) return s.fe;
  Field *const all[] = {&s.lp, &s.bp, &s.hb, &s.wh, &s.dw};
  return *all[i];
}

template <class S, void (*RESET)(S &), unsigned (*RUN)(S &, const Part &)> constexpr Kernels table() {
  Kernels k;
  k.size = sizeof(S);
  k.paramBytes = sizeof(S::in);
  k.params = [](void *state) -> void * { return &as<S>(state).in; };
  k.reset = [](void *state) { RESET(as<S>(state)); };
  k.run = [](void *state, const Part &part) { return RUN(as<S>(state), part); };
  return k;
}
template <class S, void (*RESET)(S &), unsigned (*RUN)(S &, const Part &), void (*RESTRETCH)(S &)> constexpr Kernels plates() {
  Kernels k = table<S, RESET, RUN>();
  k.restretch = [](void *state) { RESTRETCH(as<S>(state)); };
  k.carry = plateCarry<S>;
  return k;
}

}  // namespace

const Kernels membraneKernels = [] {
  Kernels k = table<MembraneState, membraneReset, membraneRun>();
  k.field = drumField;
  k.carry = drumCarry;
  return k;
}();
const Kernels cymbalKernels = [] {
  Kernels k = plates<CymbalState, cymbalReset, cymbalRun, cymbalRestretch>();
  k.field = cymbalField;
  return k;
}();
const Kernels hihatKernels = [] {
  Kernels k = plates<HihatState, hihatReset, hihatRun, hihatRestretch>();
  k.field = hihatField;
  return k;
}();

}  // namespace resonant
