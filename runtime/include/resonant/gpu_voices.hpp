// The GPU's voices (docs/native.md, module 10; the GPU half of src/core/voices.js): a grid instrument on the GPU
// with its modes run beside it, the two-head drums and the strings as modal kernels, all in the kit's one dispatch,
// each batch kept a little ahead of the audio clock and its samples sent to a ring voice in the mix.
//
//   GpuEngine gpu ...;  GpuVoices voices(gpu);  Offline r(48000, seed, &voices);  r.render(score);
#pragma once
#include "resonant/gpu.hpp"
#include "resonant/session.hpp"

namespace resonant {

class GpuVoices : public GpuHost {
 public:
  explicit GpuVoices(GpuEngine &gpu) : gpu(gpu) {}
  std::unique_ptr<Voice> make(std::string id, const InstrumentDef &def, Session &session) override;
  void beginFrame() override { gpu.beginFrame(); }
  void endFrame() override { gpu.endFrame(); }
  bool settle() override { return gpu.settle(); }
  std::size_t reading() const override { return gpu.reading(); }
  const std::vector<std::string> &errors() const override { return gpu.errors(); }
  GpuEngine &gpu;
};

}  // namespace resonant
