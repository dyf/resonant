#include "resonant/core.hpp"

#include "resonant/crew.hpp"
#include "resonant/ears.hpp"
#include "resonant/shell.hpp"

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
  ear_[0] = -1;
  spec_.kernels.setG(S_.get(), grid_.G);
  float *M = at<float>(A_MASK);
  for (std::size_t k = 0; k < grid_.NN; k++) M[k] = grid_.inside[k];
  std::copy(grid_.lo.begin(), grid_.lo.end(), at<std::uint32_t>(A_ROW_LO));
  std::copy(grid_.hi.begin(), grid_.hi.end(), at<std::uint32_t>(A_ROW_HI));
  for (std::size_t f = 0; f < spec_.fields.size(); f++) std::copy(grid_.fields[f].begin(), grid_.fields[f].end(), at<float>(A_FIELD + int(f)));
  if (spec_.plate > 0) plate_ = plateGrid(grid_, spec_.plate);
  if (spec_.shell && spec_.plate > 0) {   // each plate's own shapes, in its cells
    const std::vector<float> s = shellShapes(plate_);
    float *to = at<float>(A_SHELL);
    std::fill(to, to + SHELL_SHAPES * grid_.NN, 0.0f);
    const std::size_t G = grid_.G, H = G / 2;
    for (std::size_t a = 0; a < SHELL_SHAPES; a++)
      for (const std::uint32_t k : plate_.ix) {
        const std::size_t q = a * grid_.NN + (k / H + H / 2) * G + k % H;
        to[q] = to[q + H] = s[a * plate_.NN + k];
      }
  } else if (spec_.shell) { const std::vector<float> s = shellShapes(grid_); std::copy(s.begin(), s.end(), at<float>(A_SHELL)); }
  reset();
}

void Core::listen(std::uint32_t mk, double height, double travel, double strike, double fs) {
  if (ear_[0] == mk && ear_[1] == height && ear_[2] == travel && ear_[3] == strike && ear_[4] == fs) return;
  const std::uint32_t cell = spec_.plate > 0 ? plateCell(grid_, mk) : mk;
  const EarTable t = earTable(heard(), cell, height, travel);
  std::copy(t.start.begin(), t.start.end(), at<std::uint32_t>(A_EAR_START));
  std::copy(t.source.begin(), t.source.end(), at<std::uint32_t>(A_EAR_SOURCE));
  std::copy(t.weight.begin(), t.weight.end(), at<float>(A_EAR_WEIGHT));
  std::copy(t.shape.begin(), t.shape.end(), at<float>(A_EAR_SHAPE));
  if (spec_.plate > 0) {
    const PairTable q = pairTable(plate_, cell, height, travel, t.first);
    std::copy(q.source.begin(), q.source.end(), at<std::uint32_t>(A_EAR_SOURCE) + t.source.size());
    std::copy(q.weight.begin(), q.weight.end(), at<float>(A_EAR_WEIGHT) + t.source.size());
    std::transform(q.start.begin(), q.start.end(), at<std::uint32_t>(A_EAR_PAIR), [&](std::uint32_t s) { return s + std::uint32_t(t.source.size()); });
  }
  std::copy(t.late.begin(), t.late.end(), at<float>(A_EAR_LATE));
  *at<std::uint32_t>(A_EAR_TAPS) = t.taps;
  const StickSound s = stickSound(heard(), cell, height, travel, strike, fs, t.first);
  std::copy(s.sound.begin(), s.sound.end(), at<float>(A_STICK_SOUND));
  *at<std::uint32_t>(A_STICK_TAPS) = s.taps;
  ear_[0] = mk; ear_[1] = height; ear_[2] = travel; ear_[3] = strike; ear_[4] = fs;
}

void Core::retimeSticks(double ratio) {
  if (!spec_.stick) return;
  constexpr int SHAPES = 11, WORDS = 2 + 2 * SHAPES;   // stick.js STICK_WORDS
  float *k = at<float>(A_STICK);
  for (int h = 0; h < 4; h++, k += WORDS) {
    k[1] = float(k[1] / ratio);
    for (int m = 0; m < SHAPES; m++) k[2 + SHAPES + m] = float(k[2 + SHAPES + m] / ratio);
  }
}

void Core::hush() {
  if (!spec_.stick) return;
  float *ring = at<float>(A_EAR_SOUND);
  std::fill(ring, ring + EAR_RING, 0.0f);
  ring = at<float>(A_EAR_LOW);
  std::fill(ring, ring + EAR_RING, 0.0f);
  float *filter = at<float>(A_STICK) + 4 * 24 + STICK_SHAPES + 1;   // stick.js STICK_KEPT: after the sticks' words, theirs and the place in the ring; and that it has heard
  std::fill(filter, filter + 5, 0.0f);
}

unsigned Core::reach() const {
  if (!spec_.stick) return 0;
  const std::uint32_t *start = at<const std::uint32_t>(A_EAR_START);
  unsigned n = 0;
  while (n < EAR_RING && start[n] < start[EAR_RING]) n++;
  if (spec_.plate > 0) {
    const std::uint32_t *pair = at<const std::uint32_t>(A_EAR_PAIR);
    unsigned m = 0;
    while (m < EAR_RING && pair[m] < pair[EAR_RING]) m++;
    n = std::max(n, m);
  }
  return std::max({n, unsigned(*at<const std::uint32_t>(A_EAR_TAPS)), unsigned(*at<const std::uint32_t>(A_STICK_TAPS))});
}

void Core::reset() { spec_.kernels.reset(S_.get()); }

void Core::copyFrom(const Core &o) {
  if (&o.spec_ != &spec_) throw std::invalid_argument("copyFrom: another instrument's core");
  grid_ = o.grid_;
  plate_ = o.plate_;
  std::copy(o.ear_, o.ear_ + 3, ear_);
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
  if (spec_.stick) {
    const auto p = [&](const char *n) { return P[std::find(spec_.params.begin(), spec_.params.end(), n) - spec_.params.begin()]; };
    listen(ex.mk, p("eh"), p("er"), p("es"), fs);
  }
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
  if (spec_.shell) at<float>(A_SHELL_WAS)[SHELL_SHAPES * (spec_.plate > 0 ? 2 : 1)] = 0;   // (a sample ago was another state)
  if (spec_.coupling != CouplingKind::none) spec_.kernels.vkInit(S_.get());
}

}  // namespace resonant
