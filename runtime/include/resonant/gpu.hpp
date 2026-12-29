// The GPU host, on WebGPU's C API (webgpu.h):
// natively Dawn, under Emscripten emdawnwebgpu (the page's navigator.gpu, or Node's in the tests).
//
// The grid instruments play here; those made of modes (drums with two heads, strings, the piano) play on the CPU alone.
// Every GPU voice is part of one kit: its kernel runs beside the others' in one dispatch (runtime/src/wgsl.cpp
// puts it together from runtime/gpu), its arrays are regions of three shared buffers. Between beginFrame()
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

/** The most simulation samples one batch can produce. */
inline constexpr unsigned TAPE_CAPACITY = 4096;
/** And of an instrument with a stick: what its ring of sound has room for. */
inline constexpr unsigned STICK_CAPACITY = 1664;

/** What a batch delivers: its samples, the state read back (u | prev | e, 3 NN floats), and its timings: the frame's wall time on the GPU,
 * the kit's own (timestamps), the batch's audio length, in ms. */
struct GpuOn {
  std::function<void(std::vector<float> &&)> samples;
  std::function<void(std::vector<float> &&)> vis;
  std::function<void(double wallMs, std::optional<double> gpuMs, double audioMs)> timing;
};

/** A voice's place in the kit (the host owns it; release() gives it up). */
struct GpuKernel {
  ~GpuKernel();
  const Spec *spec = nullptr;
  wgsl::KitVoice voice;                  // its kernel, and its regions' places
  unsigned G = 0, NN = 0, NI = 0;
  bool split = false, dropped = false;   // split: two plates
  Grid grid;                             // an instrument with a stick: its grid, for the microphone's table,
  double ear[5] = {-1, 0, 0, 0, 0};      // and the microphone's cell, height, travel, stick's place and rate that is for
  std::vector<std::uint32_t> order;      // the inside cells in the kernel's order
  wgsl::Bases words{};                   // each region's size, 4-byte words
  std::vector<std::uint8_t> block;       // the parameter block last written
  unsigned stepsWord = 0;                // where the block says how many steps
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
  struct Result { bool ok; std::vector<float> samples, state; GpuOn on; };
  std::map<std::uint64_t, Result> pending;   // read back, waiting for one sent before it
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
  bool smallSubgroups = false;   // some may have under 16 threads: of 512 threads there would be more than wgsl::MOST_GROUPS
  unsigned WG = 256, workgroupBytes = 16384;

  /** Run the callbacks that are due (natively; under Emscripten the event loop does). */
  void process();
  /** Natively: process() until every batch submitted has been delivered (false: gave up after timeoutMs). */
  bool settle(double timeoutMs = 10000);
  /** Batches submitted and not yet delivered. */
  std::size_t reading() const { return reading_; }
  /** The device's validation errors and losses so far (a kernel that failed to compile shows here). */
  const std::vector<std::string> &errors() const { return errors_; }

  /** Largest grid side whose kernel fits in workgroup memory. */
  unsigned maxGrid(const Spec &spec) const;
  /** Whether a grid of G cells across leaves room to correct a cymbal's bending for a long step (plate.wgsl). */
  bool corrects(const Spec &spec, unsigned G) const;
  /** Simulation steps per sample, on this grid. */
  unsigned stepsFor(const Spec &spec, const Setting &ui, double fs, const Grid &grid) const;
  /** The kit's threads per workgroup. */
  unsigned kitWG() const { return WG < 512 || smallSubgroups ? 256 : 512; }

  /** A grid voice in the kit: its fields and inside cells written, the coupling's r at rest. */
  GpuKernel *addVoice(const Spec &spec, const Grid &grid);
  /** Give a voice up: results still in flight are dropped, the kit is rebuilt without it. */
  void release(GpuKernel *k);

  /** Write into one of a voice's regions (wgsl::Region), from byte off within it. */
  void put(GpuKernel *k, int region, std::size_t off, const void *data, std::size_t bytes);
  /** Rest: displacement, previous step and glow zero, carries zero. */
  void clear(GpuKernel *k);
  /** The step length changes (ratio = old step / new step): queued between batches, keeping the motion. */
  void retime(double ratio, GpuKernel *k);

  void beginFrame();
  void endFrame();
  /** One batch of k samples with its parameter block (packed by packParams), fs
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
  /** The coupling at rest: its variable r for a plate that is flat, the rest worked out at the next step. */
  void restCoupling(GpuKernel *k);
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
  // the microphone (runtime/gpu/ear.wgsl): its four dispatches, and its table, a line for each voice that has one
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
