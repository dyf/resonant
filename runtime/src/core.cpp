#include "resonant/core.hpp"

#include "resonant/crew.hpp"
#include "resonant/ears.hpp"
#include "resonant/shell.hpp"
#include "grid_state.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <new>
#include <stdexcept>

namespace resonant {

void Core::Free::operator()(void *p) const { ::operator delete(p, std::align_val_t(64)); }

Core::Core(const Spec &spec) : spec_(spec), lay_(layout(spec)) {
  const std::size_t n = spec.kernels.size;
  if (lay_.size != spec.kernels.paramBytes) throw std::logic_error(spec.id + ": its parameters are not the ones its kernels read");
  S_.reset(::operator new(n, std::align_val_t(64)));
  std::memset(S_.get(), 0, n);
}

GridState &Core::state() const { return *static_cast<GridState *>(S_.get()); }
PlateState &Core::plates() const { return *static_cast<PlateState *>(S_.get()); }

void Core::setup(Grid grid) {
  if (grid.G > GRID_MOST) throw std::invalid_argument(spec_.id + ": grid exceeds the CPU maximum");
  grid_ = std::move(grid);
  ear_[0] = -1;
  GridState &S = state();
  S.G = grid_.G;
  std::copy(grid_.inside.begin(), grid_.inside.end(), S.mask.at);
  std::copy(grid_.lo.begin(), grid_.lo.end(), S.lo.at);
  std::copy(grid_.hi.begin(), grid_.hi.end(), S.hi.at);
  for (std::size_t f = 0; f < spec_.fields.size(); f++) std::copy(grid_.fields[f].begin(), grid_.fields[f].end(), spec_.kernels.field(S_.get(), unsigned(f)));
  if (spec_.plate > 0) plate_ = plateGrid(grid_, spec_.plate);
  if (spec_.shell && spec_.plate > 0) {   // each plate's own shapes, in its cells
    const std::vector<float> s = shellShapes(plate_);
    float *to = plates().shapes;
    std::fill(to, to + SHELL_SHAPES * grid_.NN, 0.0f);
    const std::size_t G = grid_.G, H = G / 2;
    for (std::size_t a = 0; a < SHELL_SHAPES; a++)
      for (const std::uint32_t k : plate_.ix) {
        const std::size_t q = a * grid_.NN + (k / H + H / 2) * G + k % H;
        to[q] = to[q + H] = s[a * plate_.NN + k];
      }
  } else if (spec_.shell) { const std::vector<float> s = shellShapes(grid_); std::copy(s.begin(), s.end(), plates().shapes.at); }
  reset();
  if (spec_.kernels.restretch) spec_.kernels.restretch(S_.get());
}

void Core::listen(std::uint32_t mk, double height, double travel, double strike, double fs) {
  if (ear_[0] == mk && ear_[1] == height && ear_[2] == travel && ear_[3] == strike && ear_[4] == fs) return;
  PlateState &S = plates();
  const std::uint32_t cell = spec_.plate > 0 ? plateCell(grid_, mk) : mk;
  const EarTable t = earTable(heard(), cell, height, travel);
  std::copy(t.start.begin(), t.start.end(), S.earStart.at);
  std::copy(t.source.begin(), t.source.end(), S.earSource.at);
  std::copy(t.weight.begin(), t.weight.end(), S.earWeight.at);
  std::copy(t.shape.begin(), t.shape.end(), S.earShape.at);
  if (spec_.plate > 0) {
    const PairTable q = pairTable(plate_, cell, height, travel, t.first);
    std::copy(q.source.begin(), q.source.end(), S.earSource + t.source.size());
    std::copy(q.weight.begin(), q.weight.end(), S.earWeight + t.source.size());
    std::transform(q.start.begin(), q.start.end(), S.earPair.at, [&](std::uint32_t s) { return s + std::uint32_t(t.source.size()); });
  }
  std::copy(t.late.begin(), t.late.end(), S.earLate.at);
  S.earTaps = t.taps;
  const StickSound s = stickSound(heard(), cell, height, travel, strike, fs, t.first);
  std::copy(s.sound.begin(), s.sound.end(), S.stickSound.at);
  S.stickTaps = s.taps;
  ear_[0] = mk; ear_[1] = height; ear_[2] = travel; ear_[3] = strike; ear_[4] = fs;
}

void Core::retimeSticks(double ratio) {
  if (!spec_.stick) return;
  for (Stick &k : plates().sticks[0].stick) {
    k.speed = float(k.speed / ratio);
    for (float &swing : k.swing) swing = float(swing / ratio);
  }
}

void Core::hush() {
  if (!spec_.stick) return;
  PlateState &S = plates();
  for (auto *ring : {&S.onWay, &S.lowOnWay}) std::fill(std::begin(ring->at), std::end(ring->at), 0.0f);
  Sticks &k = S.sticks[0];
  std::fill(std::begin(k.filter), std::end(k.filter), 0.0f);
  k.heard = 0;
}

unsigned Core::reach() const {
  if (!spec_.stick) return 0;
  const PlateState &S = plates();
  const std::uint32_t *start = S.earStart;
  unsigned n = 0;
  while (n < EAR_RING && start[n] < start[EAR_RING]) n++;
  if (spec_.plate > 0) {
    const std::uint32_t *pair = S.earPair;
    unsigned m = 0;
    while (m < EAR_RING && pair[m] < pair[EAR_RING]) m++;
    n = std::max(n, m);
  }
  return std::max({n, unsigned(S.earTaps), unsigned(S.stickTaps)});
}

void Core::reset() { spec_.kernels.reset(S_.get()); }

void Core::copyFrom(const Core &o) {
  if (&o.spec_ != &spec_) throw std::invalid_argument("copyFrom: another instrument's core");
  grid_ = o.grid_;
  plate_ = o.plate_;
  std::copy(std::begin(o.ear_), std::end(o.ear_), ear_);
  std::memcpy(S_.get(), o.S_.get(), spec_.kernels.size);   // the state holds no pointers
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
  const unsigned got = crew ? crew->run(spec_.kernels.run, S_.get()) : spec_.kernels.run(S_.get(), Part{});
  return {state().tape.at, got};
}

std::span<float> Core::cur() { return {state().moved + state().now * grid_.NN, grid_.NN}; }
std::span<float> Core::prev() { return {state().moved + (1 - state().now) * grid_.NN, grid_.NN}; }
std::span<float> Core::energy() { return {state().glow.at, grid_.NN}; }

void Core::setState(std::span<const float> c, std::span<const float> p, const std::map<std::string, std::vector<float>> &carries,
                    std::span<const float> e) {
  std::copy(c.begin(), c.end(), cur().begin());
  std::copy(p.begin(), p.end(), prev().begin());
  for (std::size_t i = 0; i < spec_.carries.size(); i++) {
    const auto it = carries.find(spec_.carries[i]);
    if (it != carries.end()) std::copy(it->second.begin(), it->second.end(), carry(i).begin());
  }
  if (!e.empty()) std::copy(e.begin(), e.end(), energy().begin());
  if (spec_.shell) plates().shapesWere[2 * SHELL_SHAPES] = 0;   // (a sample ago was another state)
  if (spec_.kernels.restretch) spec_.kernels.restretch(S_.get());
}

}  // namespace resonant
