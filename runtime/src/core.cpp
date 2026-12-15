#include "resonant/core.hpp"

#include "resonant/crew.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>

namespace resonant {

void Core::Free::operator()(void *p) const { ::operator delete(p, std::align_val_t(64)); }

Core::Core(const Spec &spec) : spec_(spec), lay_(layout(spec)) {
  const std::size_t n = spec.kernels.size();
  S_.reset(::operator new(n, std::align_val_t(64)));
  std::memset(S_.get(), 0, n);
  spec.kernels.init(S_.get());
}

void Core::setup(Grid grid) {
  if (grid.G > spec_.kernels.gmax()) throw std::invalid_argument(spec_.id + ": grid exceeds the CPU maximum");
  grid_ = std::move(grid);
  spec_.kernels.setG(S_.get(), grid_.G);
  float *M = at<float>(A_MASK);
  for (std::size_t k = 0; k < grid_.NN; k++) M[k] = grid_.inside[k];
  std::copy(grid_.lo.begin(), grid_.lo.end(), at<std::uint32_t>(A_ROW_LO));
  std::copy(grid_.hi.begin(), grid_.hi.end(), at<std::uint32_t>(A_ROW_HI));
  for (std::size_t f = 0; f < spec_.fields.size(); f++) std::copy(grid_.fields[f].begin(), grid_.fields[f].end(), at<float>(A_FIELD + int(f)));
  reset();
}

void Core::reset() { spec_.kernels.reset(S_.get()); }

void Core::copyFrom(const Core &o) {
  if (&o.spec_ != &spec_) throw std::invalid_argument("copyFrom: another instrument's core");
  grid_ = o.grid_;
  std::memcpy(S_.get(), o.S_.get(), spec_.kernels.size());   // the state holds no pointers
}

void Core::setStress(const StressModes *modes) {
  if (spec_.coupling == CouplingKind::none) return;
  if (spec_.coupling == CouplingKind::stretch) { spec_.kernels.vkInit(S_.get()); return; }
  const std::size_t NN = grid_.NN, max = spec_.airyModes + 2;
  float *P = at<float>(A_STRESS), *vk = at<float>(A_VK);
  std::fill(P, P + max * NN, 0.0f);
  if (!modes) { vk[1] = 0; return; }
  if (modes->na > max) throw std::invalid_argument("too many stress modes");
  for (std::size_t n = 0; n < modes->na; n++)
    for (std::size_t c = 0; c < grid_.ix.size(); c++) P[n * NN + grid_.ix[c]] = modes->psi[n * modes->NI + c];
  vk[1] = float(modes->na);
  spec_.kernels.vkInit(S_.get());
}

std::span<const float> Core::run(unsigned k, const double *P, Excitation &ex, unsigned K, double fs) {
  packParams(spec_, lay_, ex, P, K, k, fs, params());
  return runBlock();
}
std::span<const float> Core::runBlock() {
  // with a crew (the mixer gave this thread's voice helpers for the block), as several parts at once: the same bits
  Crew *crew = Crew::current();
  const unsigned got = crew ? crew->run(spec_.kernels.runPart, S_.get()) : spec_.kernels.run(S_.get());
  return {at<const float>(A_TAPE), got};
}

std::span<float> Core::cur() { return {at<float>(A_STATE) + spec_.kernels.cur(S_.get()) * grid_.NN, grid_.NN}; }
std::span<float> Core::prev() { return {at<float>(A_STATE) + (1 - spec_.kernels.cur(S_.get())) * grid_.NN, grid_.NN}; }
std::span<float> Core::energy() { return {at<float>(A_ENERGY), grid_.NN}; }

void Core::setState(std::span<const float> c, std::span<const float> p, const std::map<std::string, std::vector<float>> &carries,
                    std::span<const float> e) {
  std::copy(c.begin(), c.end(), cur().begin());
  std::copy(p.begin(), p.end(), prev().begin());
  for (std::size_t i = 0; i < spec_.carries.size(); i++) {
    const auto it = carries.find(spec_.carries[i]);
    if (it != carries.end()) std::copy(it->second.begin(), it->second.end(), at<float>(A_CARRY + int(i)));
  }
  if (!e.empty()) std::copy(e.begin(), e.end(), energy().begin());
  if (spec_.coupling != CouplingKind::none) spec_.kernels.vkInit(S_.get());
}

}  // namespace resonant
