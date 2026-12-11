// A modal kernel's model as the GPU holds it (docs/native.md, module 10; ported from the JavaScript's gpuLayout,
// gpuState, gpuParams and the kick's and strings' GPU hosts): where each array sits in the kernel's three buffers
// (coefficients, indices, state), a fresh state, a carried-over one, and a batch's parameter block. Plain data: no
// GPU here. Checked through the GPU's voices against the CPU's (test/runtime/gpu-offline.test.js), and each kind's
// sizes against what the build tells the GPU host (test/runtime/wgsl.test.js).
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "resonant/assembly.hpp"
#include "resonant/kick.hpp"
#include "resonant/strings.hpp"

namespace resonant {

/** The parameter block's shape (src/parts/assembly.js wgslLayout). */
struct WgslLayout {
  unsigned head;                          // event slots: 2 EV_MAX u32 (sample, kind), then 4 EV_MAX f32 args
  std::vector<std::string> u32, f32, offs;
  unsigned words, nWord, stateHeader;
  std::map<std::string, unsigned, std::less<>> states;   // each state's word at the start of the state buffer
};
WgslLayout wgslLayout(const AssemblyDef &a);

/** What a kernel's buffers hold for one model, and the most any model of the assembly needs (words). */
struct GpuLayout {
  const AssemblyDef *a = nullptr;
  WgslLayout L;
  std::map<std::string, unsigned, std::less<>> off;   // each array's word in its buffer (ou, oup, okinN, otopN too)
  std::vector<float> floats;
  std::vector<std::uint32_t> indices;
  struct Init {
    unsigned at;
    const std::vector<float> *v;
    unsigned n;
  };
  std::vector<Init> st;   // the state arrays the model starts with
  unsigned stateWords = 0, read = 0;
  struct {
    unsigned st, md, ix;
  } capacity{};
  std::shared_ptr<const AsmModel> model;
};
GpuLayout gpuLayout(const AssemblyDef &a, std::shared_ptr<const AsmModel> model);
/** A fresh state: the model's initial arrays and states. */
std::vector<float> gpuState(const GpuLayout &lay);
/** A batch's parameter block (L.words 4-byte words): n samples, the model's params with these over them, events. */
std::vector<std::uint8_t> gpuParams(const GpuLayout &lay, unsigned n, const std::map<std::string, double> &params,
                                    const std::vector<AsmEventAt> &events);
/** An assembly's capacity (a kit slot's region sizes) and how many state words are read back. */
struct GpuCapacity {
  unsigned st, md, ix, read;
};
GpuCapacity gpuCapacity(const AssemblyDef &a);

/* the two-head drums */
GpuLayout kickLayout(const KickModel &m);
inline std::vector<float> kickRestState(const GpuLayout &lay) { return gpuState(lay); }
/** A state for a new model from the last one (old: its first words at least), keeping the motion by mode identity. */
std::vector<float> kickMoveState(const KickModel &oldM, const GpuLayout &oldLay, const std::vector<float> &old,
                                 const KickModel &m, const GpuLayout &lay);
std::vector<std::uint8_t> kickParams(const KickModel &m, const GpuLayout &lay, unsigned n, const std::vector<AsmEventAt> &events,
                                     const Beater &beater, const Outside &outside);

/* the strings */
GpuLayout stringLayout(const StringModel &m);
inline std::vector<float> stringRestState(const GpuLayout &lay) { return gpuState(lay); }
std::vector<std::uint8_t> stringParams(const StringModel &m, const GpuLayout &lay, unsigned n, const std::vector<AsmEventAt> &events);

}  // namespace resonant
