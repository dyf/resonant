// The shapes a curved plate with a free rim bends in without stretching (src/engine/shell.js).
#pragma once
#include <vector>

#include "resonant/grid.hpp"

namespace resonant {

constexpr unsigned SHELL_SHAPES = 21;   // r^n cos n(angle), r^n sin n(angle), n up to 10

/** They, orthonormal over the grid's inside cells: SHELL_SHAPES x NN, 0 outside. */
std::vector<float> shellShapes(const Grid &grid);

/** For the GPU, which takes them as they come (powers of x + i y, in SHELL_UNIT of the grid's side): the inverse of their
 * products with each other over the cells, SHELL_SHAPES x SHELL_SHAPES. */
constexpr double SHELL_UNIT = 0.43;
std::vector<float> shellInverse(const Grid &grid);

}  // namespace resonant
