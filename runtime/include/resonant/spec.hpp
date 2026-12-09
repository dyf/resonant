// An instrument as the runtime sees it: the data the compiler writes (build/kit-data.js, dist/kit_specs.inc).
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace resonant {

enum class Pickup { displacement = 0, velocity = 1, acceleration = 2 };

struct Spec {
  std::string id;
  std::vector<std::string> params;   // the instrument's parameters, in block order
  std::vector<std::string> ramps;    // those that glide through a batch (a subset of params)
  double fingerDamp;
  int pickup;                        // Pickup
  double gain;
};

/** Every instrument the kit was built with, in the compiler's order. */
const std::vector<Spec> &specs();
/** One by id; nullptr if none. */
const Spec *spec(std::string_view id);

}  // namespace resonant
