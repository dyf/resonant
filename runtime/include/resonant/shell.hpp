// The shapes a curved plate with a free rim bends in without stretching.
#pragma once
#include <vector>

#include "resonant/grid.hpp"

namespace resonant {

constexpr unsigned SHELL_SHAPES = 21;   // r^n cos n(angle), r^n sin n(angle), n up to 10

/**
 * They, orthonormal over the grid's inside cells, for the CPU: along any row each is a polynomial of the column, of degree 10 at most.
 * So a row needs only its products with SHELL_POWERS polynomials, the same for every row, and what each shape has of them there.
 * Half the shapes are alike left and right, made of the even polynomials, and half are opposite, made of the odd ones; each half
 * is in SHELL_SIDE places, the last ones empty.
 */
constexpr unsigned SHELL_EVEN = 6, SHELL_ODD = 5, SHELL_POWERS = SHELL_EVEN + SHELL_ODD, SHELL_SIDE = 12;
struct ShellRows {
  std::vector<float> powers;   // SHELL_POWERS x G / 2: the even ones, then the odd, over a row's right half
  std::vector<float> has;      // G x SHELL_POWERS x SHELL_SIDE: what the shapes of that side have of each, row by row
};
ShellRows shellRows(const Grid &grid);

/** For the GPU, which takes them as they come (powers of x + i y, in SHELL_UNIT of the grid's side): the inverse of their
 * products with each other over the cells, SHELL_SHAPES x SHELL_SHAPES. */
constexpr double SHELL_UNIT = 0.43;
std::vector<float> shellInverse(const Grid &grid);

}  // namespace resonant
