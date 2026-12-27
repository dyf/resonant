// The GPU host (docs/native.md, module 10): a port of src/core/gpu.js's kit on WebGPU's C API (webgpu.h) —
// natively Dawn, under Emscripten emdawnwebgpu (the page's navigator.gpu, or Node's in the tests).
//
// Every GPU voice is part of one kit: its kernel runs beside the others' in one dispatch (runtime/src/wgsl.cpp
// writes it from the compiler's templates), its arrays are regions of four shared buffers. Between beginFrame()
// and endFrame() each voice may add one batch; endFrame() submits them together and reads each back. Nothing waits:
// results arrive through callbacks, in each voice's submission order. Natively the callbacks run inside process()
// (call it often: settle() does until every batch is back); under Emscripten they come from the browser's (or
// Node's) event loop.
#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <webgpu/webgpu.h>

#include "resonant/grid.hpp"
#include "resonant/spec.hpp"
#include "resonant/wgsl.hpp"

namespace resonant {

/** The most simulation samples one batch can produce (per tape). */
inline constexpr unsigned TAPE_CAPACITY = 4096;
/** And of an instrument with a stick: what its ring of sound has room for (src/engine/stick.js EAR_BATCH). */
inline constexpr unsigned STICK_CAPACITY = 1664;

/** What a batch delivers: its samples (each tape's k, one after the other), the state read back (a grid's
 * u | prev | e, 3 NN floats; a modal kernel's read words), and its timings: the frame's wall time on the GPU,
 * the kit's own (timestamps), the batch's audio length, in ms. */
struct GpuOn {
  std::function<void(std::vector<float> &&)> samples;
  std::function<void(std::vector<float> &&)> vis;
  std::function<void(double wallMs, std::optional<double> gpuMs, double audioMs)> timing;
};

/** A voice's place in the kit (the host owns it; release() gives it up). */
struct GpuKernel {
  ~GpuKernel();
  const Spec *spec = nullptr;            // a grid voice
  const wgsl::GridTemplate *tmpl = nullptr;
  const wgsl::ModalKindInfo *kind = nullptr;   // a modal voice
  std::string name;
  unsigned G = 0, NN = 0, NI = 0, NI0 = 0;
  bool split = false, dropped = false;
  Grid grid;                             // an instrument with a stick: its grid, for the microphone's table,
  double ear[5] = {-1, 0, 0, 0, 0};      // and the microphone's cell, height, travel, stick's place and rate that is for
  float na = 0;                          // stress modes (the coupling's; 1 for the stretching crash's mask)
  std::vector<std::uint32_t> order;      // the inside cells in the kernel's order
  std::array<std::uint32_t, 8> words{};  // each region's size, 4-byte words (0: none)
  std::array<bool, 8> has{};
  wgsl::Bases bases{};
  std::vector<std::uint8_t> block;       // the parameter block last written
  unsigned stepsWord = 0;                // where the block says how many steps (a modal kind: its sample count)
  WGPUBuffer params = nullptr, rtParams = nullptr;
  WGPUComputePipeline rtPipeline = nullptr;
  WGPUBindGroup rtBind = nullptr;
  bool placed = false;                   // its regions are in the arena
  struct Write {
    int region;
    std::size_t off;
    std::vector<std::uint8_t> data;
  };
  std::vector<Write> unplaced;           // written before it was placed: written when it is
  // batches in flight, delivered in submission order
  unsigned inFlight = 0;
  std::uint64_t seq = 0, next = 0;
  std::chrono::steady_clock::time_point lastDone{};
  struct Readback { WGPUBuffer tape = nullptr, state = nullptr, time = nullptr; bool busy = false; };
  std::vector<Readback> pool;
  std::map<std::uint64_t, std::pair<std::vector<float>, std::vector<float>>> pending;
};

class GpuEngine {
 public:
  /** Find a GPU and open it; ready gets the engine, or nullptr (and why) when there is none. */
  static void create(std::function<void(std::unique_ptr<GpuEngine>, std::string why)> ready);
  ~GpuEngine();
  GpuEngine(const GpuEngine &) = delete;
  GpuEngine &operator=(const GpuEngine &) = delete;

  std::string name;
  bool software = false, subgroups = false, timestamps = false;
  bool smallSubgroups = false;   // some may have under 16 threads: 512 threads would be more than two plates' sums allow for (PAIR_NSG)
  unsigned WG = 256, workgroupBytes = 16384;

  /** Run the callbacks that are due (natively; under Emscripten the event loop does). */
  void process();
  /** Natively: process() until every batch submitted has been delivered (false: gave up after timeoutMs). */
  bool settle(double timeoutMs = 10000);
  /** Batches submitted and not yet delivered. */
  std::size_t reading() const { return reading_; }
  /** The device's validation errors and losses so far (a kernel that failed to compile shows here). */
  const std::vector<std::string> &errors() const { return errors_; }

  /** Largest grid side whose kernel fits in workgroup memory, and the threads per workgroup it runs with. */
  unsigned maxGrid(const Spec &spec) const;
  unsigned wgFor(const Spec &spec) const;
  /** The kit's threads per workgroup. */
  unsigned kitWG() const { return WG < 512 || smallSubgroups ? 256 : 512; }

  /** A grid voice in the kit: its fields and inside cells written, the coupling's r at rest. */
  GpuKernel *addVoice(const Spec &spec, const Grid &grid);
  /** A modal voice in the kit (kind: drum2, bass, guitar), with nothing loaded yet. */
  GpuKernel *addModalVoice(std::string name, std::string_view kind);
  /** Give a voice up: results still in flight are dropped, the kit is rebuilt without it. */
  void release(GpuKernel *k);

  /** Write into one of a voice's regions (wgsl::Region), from byte off within it. */
  void put(GpuKernel *k, int region, std::size_t off, const void *data, std::size_t bytes);
  /** The stress modes: the stretching crash's inside-cell mask (psi: null), or von Karman's (na of them, psi). */
  void setAiry(GpuKernel *k, const float *psi = nullptr, std::size_t n = 0, unsigned na = 0);
  /** The coupling's SAV variable r, the strength it was computed for (vk; -1: recompute), sum q^2. */
  void writeCoupling(GpuKernel *k, float r, float vk = -1, float q2 = 0);
  /** Rest: displacement, previous step and glow zero, carries zero. */
  void clear(GpuKernel *k);
  /** A state from the modal engine: displacement, previous step, carried values by name (NN each), glow. */
  void writeState(GpuKernel *k, const float *cur, const float *prev, const std::map<std::string, const float *> &carries,
                  const float *e, float r, float vk = -1);
  /** The step length changes (ratio = old step / new step): queued between batches, keeping the motion. */
  void retime(double ratio, GpuKernel *k);
  /** A modal voice's model (its floats and indices) and state, from its kind's layout. */
  void loadModal(GpuKernel *k, const std::vector<float> &floats, const std::vector<std::uint32_t> &indices,
                 const std::vector<float> &state);
  /** Write a modal voice's state words from word `at`. */
  void writeModal(GpuKernel *k, std::size_t at, const float *data, std::size_t n);

  void beginFrame();
  void endFrame();
  /** One batch of k samples with its parameter block (a grid voice's, packed by packParams; a modal kind's), fs
   * its simulation rate. False (nothing done) when too many are in flight or this frame has one already. */
  bool dispatch(GpuKernel *k, unsigned samples, const void *block, std::size_t bytes, double fs, GpuOn on);

 private:
  GpuEngine() = default;
  struct Frame;
  struct Job;
  void init(WGPUAdapter adapter, std::function<void(std::unique_ptr<GpuEngine>, std::string)> ready, std::unique_ptr<GpuEngine> self);
  void rebuildKit();
  void ensureKit();
  void makeEars();
  void initData(GpuKernel *k);
  /** What reaches the microphone, and when (an instrument with a stick: resonant/ears.hpp), as its parameter block has it: sent when that changes. */
  void listen(GpuKernel *k);
  void readBack(std::shared_ptr<Job> job, std::chrono::steady_clock::time_point t0);
  void deliver(Job &job);
  WGPUBuffer buffer(std::size_t bytes, WGPUBufferUsage usage) const;

  WGPUInstance instance_ = nullptr;
  WGPUAdapter adapter_ = nullptr;
  WGPUDevice device_ = nullptr;
  WGPUQueue queue_ = nullptr;
  WGPUQuerySet querySet_ = nullptr;
  WGPUBuffer queryBuf_ = nullptr;
  std::vector<std::shared_ptr<GpuKernel>> slots_;   // the kit's voices, as added
  std::vector<GpuKernel *> order_;                   // in workgroup order
  std::array<WGPUBuffer, 3> arena_{};                // rw, ro, rou
  WGPUComputePipeline pipeline_ = nullptr;
  WGPUBindGroup bind_ = nullptr;
  // the microphone (src/engine/stick.js EAR_WGSL): its four dispatches, and its table, a line for each voice that has one
  std::array<WGPUComputePipeline, 4> ears_{};
  WGPUBindGroupLayout earLayout_ = nullptr;
  WGPUBindGroup earBind_ = nullptr;
  WGPUBuffer earTable_ = nullptr;
  bool dirty_ = false;   // voices came or went: the kit is rebuilt at the next frame (ensureKit)
  std::unique_ptr<Frame> frame_;
  std::size_t reading_ = 0;
  std::vector<std::string> errors_;
  std::shared_ptr<bool> alive_ = std::make_shared<bool>(true);
};

}  // namespace resonant
