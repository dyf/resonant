#include "resonant/spec.hpp"

#include <algorithm>
#include <cmath>

#include "grid_kernels.hpp"
#include "resonant/geometry.hpp"
#include "resonant/pmath.hpp"

namespace resonant {
namespace {
#include "kit_geometry.inc"
#include "kit_control.inc"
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

std::vector<double> ownValues(const Spec &spec, const Setting &ui) {
  std::vector<double> out;
  if (spec.physics.empty()) return out;
  const double shape = ui ? ui("shape").value_or(0) : 0;
  for (const PhysicsValue &p : spec.physics) {
    const std::size_t i = std::size_t(std::min(std::max(std::floor(shape + 0.5), 0.0), double(p.value.size() - 1)));
    out.push_back((ui ? ui("physics." + p.id) : std::nullopt).value_or(p.value[i]));
  }
  return out;
}

std::vector<double> controlInputs(const Spec &spec, const Setting &ui) {
  std::vector<double> in;
  in.reserve(spec.control.inputs.size());
  for (const auto &[name, def] : spec.control.inputs) in.push_back(ui ? ui(name).value_or(def) : def);
  for (double v : ownValues(spec, ui)) in.push_back(v);
  return in;
}

unsigned stepsFor(const Spec &spec, const Setting &ui, double fs, double R) {
  return unsigned(spec.control.steps(controlInputs(spec, ui).data(), fs, R));
}

std::vector<double> paramsFor(const Spec &spec, const Setting &ui, double fs, unsigned K, double R) {
  std::vector<double> out(spec.params.size() + spec.control.extra.size());
  spec.control.params(controlInputs(spec, ui).data(), fs, K, R, out.data());
  return out;
}

}  // namespace resonant
