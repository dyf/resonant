#include "resonant/spec.hpp"

namespace resonant {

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
