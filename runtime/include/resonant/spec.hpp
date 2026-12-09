// An instrument as the runtime sees it: the data the compiler writes (build/kit-data.js, dist/kit_specs.inc and
// dist/kit_geometry.inc).
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace resonant {

enum class Pickup { displacement = 0, velocity = 1, acceleration = 2 };

/** A function of a place (x, y in instrument radii, y down): an outline (non-zero inside) or a field's value. */
using GeometryFn = double (*)(double x, double y);

struct Outline {
  std::string name;   // a ui.shape, or "default"
  GeometryFn inside;
};

struct GridSize {
  unsigned G;   // cells across
  double R;     // cells per instrument radius
};

struct Spec {
  std::string id;
  std::vector<std::string> params;   // the instrument's parameters, in block order
  std::vector<std::string> ramps;    // those that glide through a batch (a subset of params)
  double fingerDamp;
  int pickup;                        // Pickup
  double gain;
  std::vector<std::string> fields;   // per-cell fields, in the kernels' order
  std::vector<Outline> outlines;     // the first is the default
  std::vector<GeometryFn> fieldFns;  // one per field
  GridSize cpu, gpu;                 // default grids
};

/** Every instrument the kit was built with, in the compiler's order. */
const std::vector<Spec> &specs();
/** One by id; nullptr if none. */
const Spec *spec(std::string_view id);

}  // namespace resonant
