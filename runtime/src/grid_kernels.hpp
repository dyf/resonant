// The grid instruments' simulations, as the rest of the engine calls them (core.cpp): each on a state of its own (grid_state.hpp).
#pragma once
#include "grid_state.hpp"
#include "resonant/part.hpp"
#include "resonant/spec.hpp"

namespace resonant {

/** The state at rest, its grid, mask, rows and fields in place. */
void membraneReset(MembraneState &S);
void cymbalReset(CymbalState &S);
void hihatReset(HihatState &S);

/** This thread's part of one batch, as S.in says. The first part returns the samples made (S.tape). */
unsigned membraneRun(MembraneState &S, const Part &part);
unsigned cymbalRun(CymbalState &S, const Part &part);
unsigned hihatRun(HihatState &S, const Part &part);

/** The metal's stretching as the displacements have it now, for S.in.vk: after a new displacement. */
void cymbalRestretch(CymbalState &S);
void hihatRestretch(HihatState &S);

/** Each as Core and Crew run it (grid_kernels.cpp). */
extern const Kernels membraneKernels, cymbalKernels, hihatKernels;

}  // namespace resonant
