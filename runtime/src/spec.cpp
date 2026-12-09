#include "resonant/spec.hpp"

#include <cmath>

#include "kit.h"
#include "resonant/geometry.hpp"

namespace resonant {
namespace {
#include "kit_geometry.inc"
}  // namespace

const std::vector<Spec> &specs() {
  static const std::vector<Spec> all = {
#include "kit_specs.inc"
  };
  return all;
}

const Spec *spec(std::string_view id) {
  for (const Spec &s : specs())
    if (s.id == id) return &s;
  return nullptr;
}

}  // namespace resonant
