// The plate coupling's helpers (docs/native.md, step 3, module 5; src/engine/coupling.js): the von Karman stress
// modes, and the energies the modal policy weighs. The coupling's step itself is in the kernels (dist/kit.c).
#pragma once
#include "resonant/core.hpp"
#include "resonant/grid.hpp"
#include "resonant/modes.hpp"

namespace resonant {

inline constexpr double VK_EPS = 1e-12;

/**
 * The lowest in-plane stress modes, scaled by 1/sqrt(mu), from L (the probed Laplacian): at least `want`, and
 * never splitting a degenerate pair. Stretching wants none (na = 0).
 */
StressModes airyModes(const Csr &L, const Grid &grid, unsigned want, CouplingKind kind = CouplingKind::vk);

/** The coupling's energy V for grid displacement u at strength gamma (airy nullptr: 0). */
double couplingEnergy(const StressModes *airy, const Grid &grid, const float *u, double gamma);

/** Linear energy of a grid state (kinetic + stiffness), per step; B the probed stiffness, k its weight. */
double linearEnergy(const Csr &B, double k, const Grid &grid, const float *u, const float *up);

}  // namespace resonant
