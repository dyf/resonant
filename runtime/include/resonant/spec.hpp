// An instrument as the runtime sees it: the data the compiler writes (build/kit-data.js, dist/kit_specs.inc and
// dist/kit_geometry.inc).
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace resonant {

enum class PickupKind { displacement = 0, velocity = 1, acceleration = 2 };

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

/** An instrument's kernels (dist/kit.c, src/engine/c.js), on a state of its own (opaque, size() bytes). */
struct Kernels {
  unsigned (*size)();
  void (*init)(void *S);
  void (*setG)(void *S, unsigned G);
  unsigned (*gmax)();
  void *(*addr)(void *S, int what);   // where one of the state's arrays is (Addr)
  unsigned (*cur)(void *S);           // which of the two displacement buffers is now
  void (*reset)(void *S);
  unsigned (*run)(void *S);           // one batch, as the parameter block says; returns the samples made
  void (*vkInit)(void *S);            // the plate coupling's start (nullptr without one)
};

/** The plate coupling (src/engine/coupling.js): none, stretching, or von Karman through stress modes. */
enum class CouplingKind { none = 0, stretch = 1, vk = 2 };

struct Spec {
  std::string id;
  std::vector<std::string> params;   // the instrument's parameters, in block order
  std::vector<std::string> ramps;    // those that glide through a batch (a subset of params)
  double fingerDamp;
  int pickup;                        // PickupKind
  double gain;
  std::vector<std::string> fields;   // per-cell fields, in the kernels' order
  std::vector<Outline> outlines;     // the first is the default
  std::vector<GeometryFn> fieldFns;  // one per field
  GridSize cpu, gpu;                 // default grids
  std::vector<std::string> carries;  // per-cell values carried from step to step
  CouplingKind coupling;
  unsigned airyModes;                // the stress modes the von Karman coupling wants
  Kernels kernels;
};

/** Every instrument the kit was built with, in the compiler's order. */
const std::vector<Spec> &specs();
/** One by id; nullptr if none. */
const Spec *spec(std::string_view id);

}  // namespace resonant
