// The simulation grid of an instrument: which cells are inside, the per-cell fields, the row spans the kernels
// sweep, and a mask texture for drawing. A port of src/engine/grid.js (docs/native.md, step 3, module 2); the
// outline and the fields are the instrument's geometry, compiled from the instrument language (spec.hpp).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "resonant/spec.hpp"

namespace resonant {

/** Cells within this many of the grid's edge are never inside (the stencil's reach; src/lang/lang.js). */
inline constexpr unsigned STENCIL_RADIUS = 2;

struct Grid {
  unsigned G = 0;   // cells across (and down)
  double R = 0;     // cells per instrument radius
  std::size_t NN = 0;
  std::vector<std::uint8_t> inside;          // NN: 1 inside
  std::vector<std::uint32_t> ix;             // the inside cells, in order
  std::vector<std::vector<float>> fields;    // one NN array per spec.fields
  std::vector<std::uint8_t> tex;             // NN RGBA: r = inside, b = distance to the edge (cells / 8)
  std::vector<std::uint32_t> lo, hi;         // G each: row j's inside cells are [lo, hi) (0, 0: none)
};

/**
 * The grid for spec: G cells across, R cells per radius. Cell (i, j) sits at x = (i + 0.5 - G/2) / R, y likewise.
 * shape picks the outline (empty or unknown: the first).
 */
/** own: its physical values (ownValues); none: its shape's. */
Grid buildGrid(const Spec &spec, unsigned G, double R, std::string_view shape = {}, const std::vector<double> &own = {});
/** A grid from an outline and fields of its own. */
Grid buildGrid(GeometryFn inside, const std::vector<GeometryFn> &fieldFns, unsigned G, double R, bool freeEdge = false,
               const double *own = nullptr);
/** For two plates side by side (Spec::plate): the grid one of them is on by itself, half as wide; and a cell of either, there. */
Grid plateGrid(const Grid &grid, double plate);
std::uint32_t plateCell(const Grid &grid, std::uint32_t k);
/** A round grid with no fields: the kick's and toms' drawing (their spec.geometry, SHAPES.round). */
Grid roundGrid(unsigned G, double R);

/** The inside cell nearest grid coordinates (x, y). */
std::uint32_t nearestInside(const Grid &grid, double x, double y);

}  // namespace resonant
