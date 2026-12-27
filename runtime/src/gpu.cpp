#include "resonant/gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <regex>
#include <stdexcept>

#include "resonant/coupling.hpp"
#include "resonant/ears.hpp"
#include "resonant/params.hpp"
#include "resonant/shell.hpp"

namespace resonant {

namespace {
constexpr unsigned MAX_IN_FLIGHT = 3;
// an instrument with a stick (src/engine/stick.js wgslStick: STICK_AT, SHELL_WAS, STICK_STATE, EAR_MOST, GPU_RING, LOW_RING, EAR_CROSS, EAR_ENTRIES)
constexpr unsigned STICK_AT = 8, SHELL_WAS = 4 * 24 + STICK_SHAPES + 6, STICK_STATE = SHELL_WAS + 1, EAR_MOST = 384, GPU_RING = 2048, LOW_RING = 4096, STICK_ROWS = 2048;
static_assert(STICK_CAPACITY == GPU_RING - EAR_MOST);
constexpr unsigned AIR_KEPT = 6;   // what a cell of two facing plates keeps of the air (wgsl-split.js)
/** The most entries earTable makes a cell: two, and a block's from every direction; of two plates, two more for each of pairTable's. */
unsigned earEntries(const Spec &s) { return s.plate > 0 ? 8 : 5; }
/** A line of the microphone's table (EAR_WGSL's Ear). */
struct Ear { std::uint32_t st, tape, cp, psi, ix, NN, NI, G, room, two, samples; float eg; };
constexpr unsigned MAX_FRAME_JOBS = 16;   // batches a frame can time (the kit's share one)
// natively callbacks run inside process(); in the browser they come from the event loop
#ifdef __EMSCRIPTEN__
constexpr WGPUCallbackMode MODE = WGPUCallbackMode_AllowSpontaneous;
#else
constexpr WGPUCallbackMode MODE = WGPUCallbackMode_AllowProcessEvents;
#endif

WGPUStringView sv(std::string_view s) { return {s.data(), s.size()}; }
std::string str(WGPUStringView s) { return s.data ? std::string(s.data, s.length == WGPU_STRLEN ? std::strlen(s.data) : s.length) : std::string(); }
bool isSoftwareRenderer(const std::string &name) {
  static const std::regex re("swiftshader|llvmpipe|software|basic render|microsoft basic", std::regex::icase);
  return std::regex_search(name, re);
}
double ms(std::chrono::steady_clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
}  // namespace

GpuKernel::~GpuKernel() {
  for (WGPUBuffer b : {params, rtParams}) if (b) wgpuBufferRelease(b);
  if (rtBind) wgpuBindGroupRelease(rtBind);
  if (rtPipeline) wgpuComputePipelineRelease(rtPipeline);
  for (Readback &rb : pool)
    for (WGPUBuffer b : {rb.tape, rb.state, rb.time}) if (b) wgpuBufferRelease(b);
}

struct GpuEngine::Frame {
  WGPUCommandEncoder enc = nullptr;
  std::vector<std::shared_ptr<Job>> jobs;
};
struct GpuEngine::Job {
  GpuEngine *engine;
  std::weak_ptr<bool> alive;
  std::shared_ptr<GpuKernel> K;
  unsigned k, tapeWords;
  std::size_t rb;
  bool timed;
  GpuOn on;
  double fs;
  std::uint64_t seq;
  int maps = 0;
  bool failed = false;
  std::chrono::steady_clock::time_point t0;
};

/* ------------------------------ opening the GPU ------------------------------ */

void GpuEngine::create(std::function<void(std::unique_ptr<GpuEngine>, std::string)> ready) {
  std::unique_ptr<GpuEngine> e(new GpuEngine());
  e->instance_ = wgpuCreateInstance(nullptr);
  if (!e->instance_) { ready(nullptr, "no WebGPU"); return; }
  struct Ctx {
    std::function<void(std::unique_ptr<GpuEngine>, std::string)> ready;
    std::unique_ptr<GpuEngine> e;
    std::shared_ptr<bool> done;
  };
  auto done = std::make_shared<bool>(false);
  WGPUInstance inst = e->instance_;
  auto *ctx = new Ctx{[ready, done](std::unique_ptr<GpuEngine> g, std::string why) { *done = true; ready(std::move(g), std::move(why)); },
                      std::move(e), done};
  WGPURequestAdapterOptions o = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  o.powerPreference = WGPUPowerPreference_HighPerformance;
  WGPURequestAdapterCallbackInfo cb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  cb.mode = MODE;
  cb.userdata1 = ctx;
  cb.callback = [](WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView msg, void *u1, void *) {
    std::unique_ptr<Ctx> c(static_cast<Ctx *>(u1));
    if (status != WGPURequestAdapterStatus_Success || !adapter) { c->ready(nullptr, "no GPU adapter: " + str(msg)); return; }
    GpuEngine *g = c->e.get();
    g->init(adapter, std::move(c->ready), std::move(c->e));
  };
  wgpuInstanceRequestAdapter(inst, &o, cb);
#ifndef __EMSCRIPTEN__
  while (!*done) wgpuInstanceProcessEvents(inst);   // natively the engine is ready on return
#endif
}

void GpuEngine::init(WGPUAdapter adapter, std::function<void(std::unique_ptr<GpuEngine>, std::string)> ready, std::unique_ptr<GpuEngine> self) {
  adapter_ = adapter;
  WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
  wgpuAdapterGetInfo(adapter, &info);
  name = str(info.description);
  if (name.empty()) {
    const std::string v = str(info.vendor), a = str(info.architecture);
    name = v + (v.empty() || a.empty() ? "" : " ") + a;
  }
  if (name.empty()) name = "unnamed GPU";
  const unsigned least = info.subgroupMinSize;
  software = info.adapterType == WGPUAdapterType_CPU || isSoftwareRenderer(name);
  wgpuAdapterInfoFreeMembers(info);
  WGPULimits L = WGPU_LIMITS_INIT;
  wgpuAdapterGetLimits(adapter, &L);
  workgroupBytes = std::min<unsigned>(L.maxComputeWorkgroupStorageSize, 32768);
  WG = L.maxComputeInvocationsPerWorkgroup >= 1024 && L.maxComputeWorkgroupSizeX >= 1024 ? 1024 : 256;
  timestamps = wgpuAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery);
  subgroups = wgpuAdapterHasFeature(adapter, WGPUFeatureName_Subgroups) && least >= 8;
  smallSubgroups = subgroups && least < 16;

  WGPULimits req = WGPU_LIMITS_INIT;
  req.maxComputeWorkgroupStorageSize = workgroupBytes;
  req.maxStorageBufferBindingSize = L.maxStorageBufferBindingSize;   // (the rings of sound: some 80 MB for the live cymbals, more on finer grids)
  req.maxBufferSize = L.maxBufferSize;
  if (WG == 1024) { req.maxComputeInvocationsPerWorkgroup = 1024; req.maxComputeWorkgroupSizeX = 1024; }
  std::vector<WGPUFeatureName> features;
  if (timestamps) features.push_back(WGPUFeatureName_TimestampQuery);
  if (subgroups) features.push_back(WGPUFeatureName_Subgroups);
  WGPUDeviceDescriptor d = WGPU_DEVICE_DESCRIPTOR_INIT;
  d.requiredFeatureCount = features.size();
  d.requiredFeatures = features.data();
  d.requiredLimits = &req;
  d.uncapturedErrorCallbackInfo.userdata1 = this;
  d.uncapturedErrorCallbackInfo.callback = [](WGPUDevice const *, WGPUErrorType, WGPUStringView msg, void *u1, void *) {
    static_cast<GpuEngine *>(u1)->errors_.push_back(str(msg));
  };
  struct Ctx {
    std::function<void(std::unique_ptr<GpuEngine>, std::string)> ready;
    std::unique_ptr<GpuEngine> self;
  };
  WGPURequestDeviceCallbackInfo cb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  cb.mode = MODE;
  cb.userdata1 = new Ctx{std::move(ready), std::move(self)};
  cb.callback = [](WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView msg, void *u1, void *) {
    std::unique_ptr<Ctx> c(static_cast<Ctx *>(u1));
    if (status != WGPURequestDeviceStatus_Success || !device) { c->ready(nullptr, "no GPU device: " + str(msg)); return; }
    GpuEngine &g = *c->self;
    g.device_ = device;
    g.queue_ = wgpuDeviceGetQueue(device);
    if (g.timestamps) {
      WGPUQuerySetDescriptor q = WGPU_QUERY_SET_DESCRIPTOR_INIT;
      q.type = WGPUQueryType_Timestamp;
      q.count = 2 * MAX_FRAME_JOBS;
      g.querySet_ = wgpuDeviceCreateQuerySet(device, &q);
      g.queryBuf_ = g.buffer(16 * MAX_FRAME_JOBS, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
    }
    c->ready(std::move(c->self), "");
  };
  wgpuAdapterRequestDevice(adapter, &d, cb);
}

GpuEngine::~GpuEngine() {
  *alive_ = false;
  frame_.reset();
  slots_.clear();
  order_.clear();
  for (WGPUBuffer &b : arena_) if (b) wgpuBufferRelease(b);
  if (bind_) wgpuBindGroupRelease(bind_);
  if (pipeline_) wgpuComputePipelineRelease(pipeline_);
  if (earBind_) wgpuBindGroupRelease(earBind_);
  if (earTable_) wgpuBufferRelease(earTable_);
  if (earLayout_) wgpuBindGroupLayoutRelease(earLayout_);
  for (WGPUComputePipeline p : ears_) if (p) wgpuComputePipelineRelease(p);
  if (queryBuf_) wgpuBufferRelease(queryBuf_);
  if (querySet_) wgpuQuerySetRelease(querySet_);
  if (queue_) wgpuQueueRelease(queue_);
  if (device_) wgpuDeviceRelease(device_);
  if (adapter_) wgpuAdapterRelease(adapter_);
  if (instance_) wgpuInstanceRelease(instance_);
}

void GpuEngine::process() {
#ifndef __EMSCRIPTEN__
  wgpuInstanceProcessEvents(instance_);
#endif
}

bool GpuEngine::settle(double timeoutMs) {
#ifdef __EMSCRIPTEN__
  (void)timeoutMs;
  return reading_ == 0;
#else
  const auto t0 = std::chrono::steady_clock::now();
  while (reading_) {
    wgpuInstanceProcessEvents(instance_);
    if (ms(std::chrono::steady_clock::now() - t0) > timeoutMs) return false;
  }
  return true;
#endif
}

WGPUBuffer GpuEngine::buffer(std::size_t bytes, WGPUBufferUsage usage) const {
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = std::max<std::size_t>(16, (bytes + 3) / 4 * 4);
  d.usage = usage;
  return wgpuDeviceCreateBuffer(device_, &d);
}

/* ------------------------------ sizes ------------------------------ */

namespace {
unsigned sumsPerStep(const Spec &s) { return s.shell ? SHELL_SHAPES : s.coupling == CouplingKind::stretch ? 3 : s.airyModes + 2; }
}  // namespace

unsigned GpuEngine::wgFor(const Spec &spec) const { return spec.coupling != CouplingKind::none ? kitWG() : WG; }

unsigned GpuEngine::maxGrid(const Spec &spec) const {
  const double floats = workgroupBytes / 4.0;
  const wgsl::GridTemplate *t = wgsl::gridTemplate(spec.id);
  if (t && t->kind == "split") {   // two plates: a window round each
    unsigned G = 4;
    while (G + 4 <= 160 && wgsl::splitFloats(G + 4, wgFor(spec)) <= floats) G += 4;
    return G;
  }
  const double NN = spec.coupling != CouplingKind::none ? floats - (wgsl::redFloats(sumsPerStep(spec), wgFor(spec)) + 1) : floats / 2;
  return std::min(64u, unsigned(std::floor(std::sqrt(NN) / 4)) * 4);
}

/* ------------------------------ the kit ------------------------------ */

GpuKernel *GpuEngine::addVoice(const Spec &spec, const Grid &grid) {
  auto k = std::make_shared<GpuKernel>();
  k->spec = &spec;
  k->tmpl = wgsl::gridTemplate(spec.id);
  if (!k->tmpl) throw std::runtime_error("no GPU kernel for " + spec.id);
  k->name = spec.id;
  k->G = grid.G;
  k->NN = unsigned(grid.NN);
  k->NI = unsigned(grid.ix.size());
  k->split = k->tmpl->kind == "split";
  if (k->split) {
    wgsl::Split s = wgsl::splitCounts(grid);
    k->order = std::move(s.order);
    k->NI0 = s.NI0;
  } else {
    k->order = grid.ix;
  }
  if (spec.stick) k->grid = spec.plate > 0 ? plateGrid(grid, spec.plate) : grid;   // what the microphone's tables are for
  const Layout lay = layout(spec);
  k->block.assign(lay.size, 0);
  k->stepsWord = unsigned(lay.off("steps"));
  const unsigned NN = k->NN, NI = k->NI;
  const bool coupled = spec.coupling != CouplingKind::none;
  using namespace wgsl;
  k->words[ST] = NN * 3 + STICK_AT + (spec.stick ? STICK_STATE : 0);
  k->words[TAPE] = TAPE_CAPACITY;
  k->words[CR] = unsigned(spec.carries.size() + (k->split ? AIR_KEPT : 0)) * NI;
  const unsigned EN = unsigned(k->grid.NN), ears = spec.stick ? earEntries(spec) * EN : 0;
  k->words[CP] = spec.stick ? GPU_RING * (EN + EN / 4 + (k->split ? 2 * EN : 0)) + LOW_RING / 4 * EAR_SHAPES + STICK_CAPACITY + STICK_ROWS * STICK_SHAPES : coupled ? 3 * NN : 0;
  k->words[FLD] = unsigned(spec.fields.size()) * NN;
  k->words[PSI] = !coupled ? 0 : spec.coupling == CouplingKind::stretch ? NN : (spec.airyModes + 2) * NI;
  if (ears) k->words[PSI] += ears + EAR_SHAPES * EN / 4 + EAR_LATE * EAR_SHAPES + STICK_TAPS * STICK_SHAPES + SHELL_SHAPES * SHELL_SHAPES;
  k->words[IX] = NI + (ears ? 4 + ears : 0);
  for (int r = 0; r < int(wgsl::REGIONS.size()); r++) {
    k->has[r] = r != MD;
    if (k->has[r]) k->words[r] = std::max(4u, (k->words[r] + 3) / 4 * 4);   // at least 4: clear() writes 4
  }
  k->params = buffer(lay.size, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  k->rtParams = buffer(16, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  GpuKernel *raw = k.get();
  slots_.push_back(std::move(k));
  dirty_ = true;   // placed at the next frame (its writes wait till then)
  // its constant data: fields, the inside cells in the kernel's order, the coupling's r at rest
  if (!spec.fields.empty()) {
    std::vector<float> f(spec.fields.size() * NN);
    for (std::size_t i = 0; i < spec.fields.size(); i++) std::copy(grid.fields[i].begin(), grid.fields[i].end(), f.begin() + i * NN);
    put(raw, FLD, 0, f.data(), f.size() * 4);
  }
  put(raw, IX, 0, raw->order.data(), raw->order.size() * 4);
  if (spec.shell) {
    const Grid &k_grid = raw->grid;
    const std::vector<float> inv = shellInverse(k_grid);
    put(raw, PSI, std::size_t(NN + ears + EAR_SHAPES * EN / 4 + EAR_LATE * EAR_SHAPES + STICK_TAPS * STICK_SHAPES) * 4, inv.data(), inv.size() * 4);
  }
  writeCoupling(raw, float(std::sqrt(2 * VK_EPS)));
  return raw;
}

GpuKernel *GpuEngine::addModalVoice(std::string vname, std::string_view kind) {
  const wgsl::ModalKindInfo *info = wgsl::modalKind(kind);
  if (!info) throw std::runtime_error("no modal kind " + std::string(kind));
  auto k = std::make_shared<GpuKernel>();
  k->kind = info;
  k->name = std::move(vname);
  k->NN = info->read / 3;
  using namespace wgsl;
  k->words[ST] = info->st;
  k->words[TAPE] = info->tapes * TAPE_CAPACITY;
  k->words[MD] = info->md;
  k->words[IX] = info->ix;
  for (int r : {ST, TAPE, MD, IX}) k->has[r] = true;
  k->block.assign(std::size_t(info->words) * 4, 0);
  k->stepsWord = info->nWord;
  k->params = buffer(std::size_t(info->words) * 4, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  GpuKernel *raw = k.get();
  slots_.push_back(std::move(k));
  dirty_ = true;
  return raw;
}

void GpuEngine::release(GpuKernel *k) {
  if (!k || k->dropped) return;
  k->dropped = true;
  slots_.erase(std::remove_if(slots_.begin(), slots_.end(), [&](const std::shared_ptr<GpuKernel> &s) { return s.get() == k; }), slots_.end());
  dirty_ = true;
}

// the kit rebuilt if voices came or went since: once for many (a kit compiles in a second or so, more as it grows;
// rebuilt at every add, building seven pieces took 3.5 s, and releasing them at the end as long again)
void GpuEngine::ensureKit() {
  if (!dirty_) return;
  dirty_ = false;
  rebuildKit();
}

void GpuEngine::rebuildKit() {
  std::vector<GpuKernel *> order;
  for (auto &s : slots_) order.push_back(s.get());
  if (bind_) { wgpuBindGroupRelease(bind_); bind_ = nullptr; }
  if (pipeline_) { wgpuComputePipelineRelease(pipeline_); pipeline_ = nullptr; }
  if (earBind_) { wgpuBindGroupRelease(earBind_); earBind_ = nullptr; }
  if (earTable_) { wgpuBufferRelease(earTable_); earTable_ = nullptr; }
  order_ = order;
  if (order.empty()) {
    for (WGPUBuffer &b : arena_) if (b) { wgpuBufferRelease(b); b = nullptr; }
    return;
  }
  // lay the regions out in the shared buffers
  std::array<std::uint32_t, 3> size{};
  std::vector<wgsl::Bases> bases(order.size());
  for (std::size_t i = 0; i < order.size(); i++)
    for (int r = 0; r < int(wgsl::REGIONS.size()); r++) {
      if (!order[i]->has[r]) continue;
      bases[i][r] = size[wgsl::ARENA_OF[r]];
      size[wgsl::ARENA_OF[r]] += order[i]->words[r];
    }
  std::vector<wgsl::KitVoice> voices;
  for (std::size_t i = 0; i < order.size(); i++) {
    const GpuKernel &k = *order[i];
    wgsl::KitVoice v;
    if (k.kind) { v.modal = std::string(k.kind->kind); v.name = k.name; }
    else { v.grid = k.tmpl; v.G = k.G; v.NI = k.NI; v.NI0 = k.NI0; }
    v.bases = bases[i];
    voices.push_back(std::move(v));
  }
  const wgsl::Kit kit = wgsl::kitWGSL(voices, kitWG(), subgroups);

  WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
  src.code = sv(kit.code);
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &src.chain;
  WGPUShaderModule module = wgpuDeviceCreateShaderModule(device_, &md);
  const std::size_t n = order.size();
  std::vector<WGPUBindGroupLayoutEntry> le(n + arena_.size(), WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT);
  for (std::size_t i = 0; i < n + arena_.size(); i++) {
    le[i].binding = std::uint32_t(i);
    le[i].visibility = WGPUShaderStage_Compute;
    le[i].buffer.type = i < n ? WGPUBufferBindingType_Uniform
                        : i == n ? WGPUBufferBindingType_Storage : WGPUBufferBindingType_ReadOnlyStorage;
  }
  WGPUBindGroupLayoutDescriptor bld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  bld.entryCount = le.size();
  bld.entries = le.data();
  WGPUBindGroupLayout bgl = wgpuDeviceCreateBindGroupLayout(device_, &bld);
  WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pld.bindGroupLayoutCount = 1;
  pld.bindGroupLayouts = &bgl;
  WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(device_, &pld);
  WGPUComputePipelineDescriptor cpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
  cpd.layout = pl;
  cpd.compute.module = module;
  cpd.compute.entryPoint = sv("main");
  pipeline_ = wgpuDeviceCreateComputePipeline(device_, &cpd);
  wgpuPipelineLayoutRelease(pl);
  wgpuShaderModuleRelease(module);

  std::array<WGPUBuffer, 3> arena{};
  for (std::size_t a = 0; a < arena.size(); a++) arena[a] = buffer(std::size_t(size[a]) * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
  // the voices already playing keep their state, fields and modes: copy their regions across
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device_, nullptr);
  for (std::size_t i = 0; i < n; i++) {
    const GpuKernel &k = *order[i];
    if (!k.placed) continue;
    for (int r = 0; r < int(wgsl::REGIONS.size()); r++)
      if (k.has[r]) {
        const int a = wgsl::ARENA_OF[r];
        wgpuCommandEncoderCopyBufferToBuffer(enc, arena_[a], std::uint64_t(k.bases[r]) * 4, arena[a], std::uint64_t(bases[i][r]) * 4, std::uint64_t(k.words[r]) * 4);
      }
  }
  WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
  wgpuQueueSubmit(queue_, 1, &cmd);
  wgpuCommandBufferRelease(cmd);
  wgpuCommandEncoderRelease(enc);
  for (WGPUBuffer &b : arena_) if (b) wgpuBufferRelease(b);   // freed once the copies are done
  arena_ = arena;

  for (std::size_t i = 0; i < n; i++) {
    GpuKernel &k = *order[i];
    k.bases = bases[i];
    k.placed = true;
    // what was written to it before it was placed (after the copies above, in the queue's order)
    for (const GpuKernel::Write &w : k.unplaced)
      wgpuQueueWriteBuffer(queue_, arena_[wgsl::ARENA_OF[w.region]], std::uint64_t(k.bases[w.region]) * 4 + w.off, w.data.data(), w.data.size());
    k.unplaced.clear();
    if (k.kind) continue;
    // the step-length change pass, on the shared buffers
    if (k.rtBind) wgpuBindGroupRelease(k.rtBind);
    if (k.rtPipeline) wgpuComputePipelineRelease(k.rtPipeline);
    const std::string code = wgsl::retimeWGSL(*k.tmpl, k.G, k.NI, k.bases);
    WGPUShaderSourceWGSL rs = WGPU_SHADER_SOURCE_WGSL_INIT;
    rs.code = sv(code);
    WGPUShaderModuleDescriptor rmd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    rmd.nextInChain = &rs.chain;
    WGPUShaderModule rm = wgpuDeviceCreateShaderModule(device_, &rmd);
    WGPUComputePipelineDescriptor rpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    rpd.compute.module = rm;
    rpd.compute.entryPoint = sv("main");
    k.rtPipeline = wgpuDeviceCreateComputePipeline(device_, &rpd);
    wgpuShaderModuleRelease(rm);
    WGPUBindGroupLayout rl = wgpuComputePipelineGetBindGroupLayout(k.rtPipeline, 0);
    std::array<WGPUBindGroupEntry, 3> re{WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
    const std::array<WGPUBuffer, 3> rb = {k.rtParams, arena_[0], arena_[2]};
    for (std::uint32_t b = 0; b < 3; b++) { re[b].binding = b; re[b].buffer = rb[b]; re[b].size = WGPU_WHOLE_SIZE; }
    WGPUBindGroupDescriptor rbd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    rbd.layout = rl;
    rbd.entryCount = re.size();
    rbd.entries = re.data();
    k.rtBind = wgpuDeviceCreateBindGroup(device_, &rbd);
    wgpuBindGroupLayoutRelease(rl);
  }
  std::vector<WGPUBindGroupEntry> be(n + arena_.size(), WGPU_BIND_GROUP_ENTRY_INIT);
  for (std::size_t i = 0; i < n + arena_.size(); i++) {
    be[i].binding = std::uint32_t(i);
    be[i].buffer = i < n ? order[i]->params : arena_[i - n];
    be[i].size = WGPU_WHOLE_SIZE;
  }
  WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bd.layout = bgl;
  bd.entryCount = be.size();
  bd.entries = be.data();
  bind_ = wgpuDeviceCreateBindGroup(device_, &bd);
  wgpuBindGroupLayoutRelease(bgl);

  const std::size_t sticks = std::size_t(std::count_if(order.begin(), order.end(), [](const GpuKernel *k) { return k->spec && k->spec->stick; }));
  if (!sticks) return;
  makeEars();
  earTable_ = buffer(sticks * sizeof(Ear), WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
  std::array<WGPUBindGroupEntry, 4> ee{WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
  for (std::uint32_t b = 0; b < 4; b++) { ee[b].binding = b; ee[b].buffer = b ? arena_[b - 1] : earTable_; ee[b].size = WGPU_WHOLE_SIZE; }
  WGPUBindGroupDescriptor ed = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  ed.layout = earLayout_;
  ed.entryCount = ee.size();
  ed.entries = ee.data();
  earBind_ = wgpuDeviceCreateBindGroup(device_, &ed);
}

/** The microphone's pipelines: the same for any kit, so made once. */
void GpuEngine::makeEars() {
  if (earLayout_) return;
  WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
  src.code = sv(wgsl::earWGSL());
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &src.chain;
  WGPUShaderModule module = wgpuDeviceCreateShaderModule(device_, &md);
  std::array<WGPUBindGroupLayoutEntry, 4> le{WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT};
  for (std::uint32_t b = 0; b < 4; b++) {
    le[b].binding = b;
    le[b].visibility = WGPUShaderStage_Compute;
    le[b].buffer.type = b == 1 ? WGPUBufferBindingType_Storage : WGPUBufferBindingType_ReadOnlyStorage;
  }
  WGPUBindGroupLayoutDescriptor bld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  bld.entryCount = le.size();
  bld.entries = le.data();
  earLayout_ = wgpuDeviceCreateBindGroupLayout(device_, &bld);
  WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pld.bindGroupLayoutCount = 1;
  pld.bindGroupLayouts = &earLayout_;
  WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(device_, &pld);
  static constexpr std::array<std::string_view, 4> STAGES = {"blocks", "shapes", "sums", "filter_"};
  for (std::size_t i = 0; i < ears_.size(); i++) {
    WGPUComputePipelineDescriptor cpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    cpd.layout = pl;
    cpd.compute.module = module;
    cpd.compute.entryPoint = sv(STAGES[i]);
    ears_[i] = wgpuDeviceCreateComputePipeline(device_, &cpd);
  }
  wgpuPipelineLayoutRelease(pl);
  wgpuShaderModuleRelease(module);
}

/* ------------------------------ data ------------------------------ */

void GpuEngine::put(GpuKernel *k, int region, std::size_t off, const void *data, std::size_t bytes) {
  if (!k || k->dropped || !bytes) return;
  if (!k->placed) {   // not in the arena yet: written when it is
    const auto *p = static_cast<const std::uint8_t *>(data);
    k->unplaced.push_back({region, off, std::vector<std::uint8_t>(p, p + bytes)});
    return;
  }
  wgpuQueueWriteBuffer(queue_, arena_[wgsl::ARENA_OF[region]], std::uint64_t(k->bases[region]) * 4 + off, data, bytes);
}

void GpuEngine::writeCoupling(GpuKernel *k, float r, float vk, float q2) {
  if (!k || k->kind) return;
  const float v[4] = {r, k->na, vk, q2};
  for (unsigned p = 0; p < (k->split ? 2u : 1u); p++) put(k, wgsl::ST, std::size_t(k->NN) * 12 + 16 * p, v, sizeof v);
}

void GpuEngine::setAiry(GpuKernel *k, const float *psi, std::size_t n, unsigned na) {
  if (!k || !k->spec || k->spec->coupling == CouplingKind::none) return;
  if (k->spec->coupling == CouplingKind::stretch) {   // no stress modes: the table holds the inside-cell mask
    std::vector<float> mask(k->NN, 0.f);
    for (std::uint32_t c : k->order) mask[c] = 1;
    put(k, wgsl::PSI, 0, mask.data(), mask.size() * 4);
    k->na = 1;
  } else {
    k->na = psi ? float(na) : 0;
    if (psi) put(k, wgsl::PSI, 0, psi, n * 4);
  }
  writeCoupling(k, float(std::sqrt(2 * VK_EPS)));
}

void GpuEngine::listen(GpuKernel *k) {
  const Layout lay = layout(*k->spec);
  std::uint32_t mk = 0;
  float height = 0, travel = 0, strike = 0, ah = 0;
  std::uint32_t K = 1;
  std::memcpy(&mk, k->block.data() + 4 * lay.off("mk"), 4);
  std::memcpy(&height, k->block.data() + 4 * lay.off("eh"), 4);
  std::memcpy(&travel, k->block.data() + 4 * lay.off("er"), 4);
  std::memcpy(&strike, k->block.data() + 4 * lay.off("es"), 4);
  std::memcpy(&ah, k->block.data() + 4 * lay.off("ah"), 4);
  std::memcpy(&K, k->block.data() + 4 * lay.off("K"), 4);
  const double fs = std::round(1 / (double(ah) * K));
  if (k->ear[0] == mk && k->ear[1] == height && k->ear[2] == travel && k->ear[3] == strike && k->ear[4] == fs) return;
  const std::uint32_t key = mk;
  const bool two = k->spec->plate > 0;
  if (two) {   // the microphone's cell on one plate's own grid (as grid.cpp plateCell)
    const unsigned G = k->G, H = G / 2;
    mk = (std::clamp(mk / G, H / 2, H / 2 + H - 1) - H / 2) * H + mk % G % H;
  }
  const std::size_t EN = k->grid.NN, room = earEntries(*k->spec) * EN;
  EarTable t = earTable(k->grid, mk, height, travel);
  std::uint32_t pairs = 0;
  std::vector<std::uint32_t> what{std::uint32_t(t.source.size())};
  for (std::uint32_t g = 0; g + 1 < t.start.size(); g++)
    for (std::uint32_t e = t.start[g]; e < t.start[g + 1]; e++) what.push_back(std::min(g, EAR_MOST) << 20 | t.source[e]);
  if (two) {   // behind it, what the plates' difference sends
    const PairTable q = pairTable(k->grid, mk, height, travel, t.first);
    for (std::uint32_t g = 0; g + 1 < q.start.size(); g++)
      for (std::uint32_t e = q.start[g]; e < q.start[g + 1]; e++) what.push_back(std::min(g, EAR_MOST) << 20 | q.source[e]);
    t.weight.insert(t.weight.end(), q.weight.begin(), q.weight.end());
    pairs = std::uint32_t(t.weight.size());
  }
  if (t.weight.size() > room) throw std::runtime_error("the microphone's table is longer than the GPU's room for it");
  put(k, wgsl::IX, std::size_t(k->NI) * 4, what.data(), what.size() * 4);
  put(k, wgsl::IX, (k->NI + 3 + room) * 4, &pairs, 4);
  put(k, wgsl::PSI, std::size_t(k->NN) * 4, t.weight.data(), t.weight.size() * 4);
  put(k, wgsl::IX, (k->NI + 1 + room) * 4, &t.taps, 4);
  put(k, wgsl::PSI, (k->NN + room) * 4, t.shape.data(), t.shape.size() * 4);
  put(k, wgsl::PSI, (k->NN + room) * 4 + t.shape.size() * 4, t.late4.data(), t.late4.size() * 4);
  const StickSound s = stickSound(k->grid, mk, height, travel, strike, fs, t.first);
  put(k, wgsl::IX, (k->NI + 2 + room) * 4, &s.taps, 4);
  put(k, wgsl::PSI, (k->NN + room + t.shape.size() + EAR_LATE * EAR_SHAPES) * 4, s.sound.data(), s.sound.size() * 4);
  k->ear[0] = key; k->ear[1] = height; k->ear[2] = travel; k->ear[3] = strike; k->ear[4] = fs;
}

void GpuEngine::clear(GpuKernel *k) {
  if (!k || k->kind) return;
  const std::vector<float> z(std::size_t(k->NN) * 3, 0.f);
  put(k, wgsl::ST, 0, z.data(), z.size() * 4);
  if (k->spec->stick) put(k, wgsl::ST, std::size_t(3 * k->NN + STICK_AT) * 4, z.data(), STICK_STATE * 4);   // (and with it, the ring counts as empty)
  writeCoupling(k, float(std::sqrt(2 * VK_EPS)));
  const std::vector<float> c(std::max<std::size_t>(4, (k->spec->carries.size() + (k->split ? AIR_KEPT : 0)) * k->NI), 0.f);
  put(k, wgsl::CR, 0, c.data(), c.size() * 4);
}

void GpuEngine::writeState(GpuKernel *k, const float *cur, const float *prev, const std::map<std::string, const float *> &carries,
                           const float *e, float r, float vk) {
  if (!k || k->kind) return;
  writeCoupling(k, r, vk);
  const std::size_t NN = k->NN, NI = k->NI;
  std::vector<float> st(3 * NN, 0.f);
  std::copy(cur, cur + NN, st.begin());
  std::copy(prev, prev + NN, st.begin() + NN);
  if (e) std::copy(e, e + NN, st.begin() + 2 * NN);
  put(k, wgsl::ST, 0, st.data(), st.size() * 4);
  const float none = 0;   // (a curved plate's sample before this was another state's)
  if (k->spec->shell) put(k, wgsl::ST, (3 * NN + STICK_AT + SHELL_WAS) * 4, &none, 4);
  std::vector<float> cr(std::max<std::size_t>(4, k->spec->carries.size() * NI), 0.f);
  for (std::size_t ci = 0; ci < k->spec->carries.size(); ci++) {
    const auto g = carries.find(k->spec->carries[ci]);
    if (g == carries.end() || !g->second) continue;
    for (std::size_t n = 0; n < NI; n++) cr[ci * NI + n] = g->second[k->order[n]];
  }
  put(k, wgsl::CR, 0, cr.data(), cr.size() * 4);
}

void GpuEngine::retime(double ratio, GpuKernel *k) {
  ensureKit();
  if (!k || k->kind || ratio == 1 || !k->rtPipeline) return;
  const float v[4] = {float(ratio), 0, 0, 0};
  wgpuQueueWriteBuffer(queue_, k->rtParams, 0, v, sizeof v);
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device_, nullptr);
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, nullptr);
  wgpuComputePassEncoderSetPipeline(pass, k->rtPipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, k->rtBind, 0, nullptr);
  wgpuComputePassEncoderDispatchWorkgroups(pass, (k->NI + 63) / 64, 1, 1);
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
  WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
  wgpuQueueSubmit(queue_, 1, &cmd);
  wgpuCommandBufferRelease(cmd);
  wgpuCommandEncoderRelease(enc);
}

void GpuEngine::loadModal(GpuKernel *k, const std::vector<float> &floats, const std::vector<std::uint32_t> &indices,
                          const std::vector<float> &state) {
  if (!k || !k->kind) return;
  put(k, wgsl::MD, 0, floats.data(), floats.size() * 4);
  put(k, wgsl::IX, 0, indices.data(), indices.size() * 4);
  put(k, wgsl::ST, 0, state.data(), state.size() * 4);
}

void GpuEngine::writeModal(GpuKernel *k, std::size_t at, const float *data, std::size_t n) { put(k, wgsl::ST, at * 4, data, n * 4); }

/* ------------------------------ frames and batches ------------------------------ */

void GpuEngine::beginFrame() {
  ensureKit();
  frame_ = std::make_unique<Frame>();
  frame_->enc = wgpuDeviceCreateCommandEncoder(device_, nullptr);
}

bool GpuEngine::dispatch(GpuKernel *k, unsigned samples, const void *block, std::size_t bytes, double fs, GpuOn on) {
  ensureKit();   // (a frame encodes its jobs at its end, with the kit as it is then)
  if (!k || k->dropped || k->inFlight >= MAX_IN_FLIGHT || !k->placed || !pipeline_) return false;
  if (k->spec && k->spec->stick && samples > STICK_CAPACITY) throw std::runtime_error(k->name + ": a batch of " + std::to_string(samples) + " samples, and its ring of sound has room for " + std::to_string(STICK_CAPACITY));
  if (frame_)
    for (const auto &j : frame_->jobs) if (j->K.get() == k) return false;   // one batch per kit voice per frame
  std::shared_ptr<GpuKernel> K;
  for (auto &s : slots_) if (s.get() == k) K = s;
  if (!K) return false;
  const bool own = !frame_;
  if (own) beginFrame();
  std::memcpy(k->block.data(), block, std::min(bytes, k->block.size()));
  if (k->spec && k->spec->stick) listen(k);
  wgpuQueueWriteBuffer(queue_, k->params, 0, k->block.data(), k->block.size());   // lands before the submit
  std::size_t rb = 0;
  while (rb < k->pool.size() && k->pool[rb].busy) rb++;
  if (rb == k->pool.size()) {
    const WGPUBufferUsage R = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    const unsigned tapes = k->kind ? k->kind->tapes : 1;
    k->pool.push_back({buffer(std::size_t(TAPE_CAPACITY) * 4 * tapes, R), buffer(std::size_t(k->NN) * 12, R), timestamps ? buffer(16, R) : nullptr, false});
  }
  k->inFlight++;
  k->pool[rb].busy = true;
  auto job = std::make_shared<Job>();
  job->engine = this;
  job->alive = alive_;
  job->K = K;
  job->k = samples;
  job->tapeWords = (k->kind ? k->kind->tapes : 1) * samples;
  job->rb = rb;
  job->timed = k->pool[rb].time != nullptr;   // the kit's voices share one dispatch and one timing
  job->on = std::move(on);
  job->fs = fs;
  job->seq = k->seq++;
  frame_->jobs.push_back(std::move(job));
  if (own) endFrame();
  return true;
}

void GpuEngine::endFrame() {
  std::unique_ptr<Frame> f = std::move(frame_);
  if (!f) return;
  if (f->jobs.empty()) { wgpuCommandEncoderRelease(f->enc); return; }
  // the kit's dispatch: voices without a batch run none (their last parameters, steps = 0)
  for (GpuKernel *k : order_) {
    bool busy = false;
    for (const auto &j : f->jobs) busy = busy || j->K.get() == k;
    if (busy) continue;
    const std::uint32_t zero = 0;
    std::memcpy(k->block.data() + std::size_t(k->stepsWord) * 4, &zero, 4);
    wgpuQueueWriteBuffer(queue_, k->params, 0, k->block.data(), k->block.size());
  }
  bool timed = false;
  for (const auto &j : f->jobs) timed = timed || j->timed;
  WGPUPassTimestampWrites tw = WGPU_PASS_TIMESTAMP_WRITES_INIT;
  WGPUComputePassDescriptor pd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
  if (timed) {
    tw.querySet = querySet_;
    tw.beginningOfPassWriteIndex = 0;
    tw.endOfPassWriteIndex = 1;
    pd.timestampWrites = &tw;
  }
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(f->enc, &pd);
  wgpuComputePassEncoderSetPipeline(pass, pipeline_);
  wgpuComputePassEncoderSetBindGroup(pass, 0, bind_, 0, nullptr);
  wgpuComputePassEncoderDispatchWorkgroups(pass, std::uint32_t(order_.size()), 1, 1);
  // then what the microphones hear of it (each dispatch waits for the one before)
  std::vector<Ear> ears;
  std::array<std::uint32_t, 4> groups = {0, 0, 0, 1};
  for (const auto &j : f->jobs) {
    const GpuKernel &k = *j->K;
    if (!k.spec || !k.spec->stick) continue;
    float travel = 0;
    std::memcpy(&travel, k.block.data() + 4 * layout(*k.spec).off("er"), 4);
    const unsigned EN = unsigned(k.grid.NN);
    ears.push_back({k.bases[wgsl::ST], k.bases[wgsl::TAPE], k.bases[wgsl::CP], k.bases[wgsl::PSI], k.bases[wgsl::IX], k.NN, k.NI, k.grid.G,
                    earEntries(*k.spec) * EN, k.split ? 1u : 0u, j->k, float(std::tan(EAR_CROSS / 2 / travel))});
    groups[0] = std::max(groups[0], (j->k * (EN / 4) + 63) / 64);
    groups[1] = std::max(groups[1], ((j->k / 4 + 1) * EAR_SHAPES + 63) / 64);
    groups[2] = std::max(groups[2], j->k);
  }
  if (!ears.empty()) {
    wgpuQueueWriteBuffer(queue_, earTable_, 0, ears.data(), ears.size() * sizeof(Ear));
    wgpuComputePassEncoderSetBindGroup(pass, 0, earBind_, 0, nullptr);
    for (std::size_t i = 0; i < ears_.size(); i++) {
      wgpuComputePassEncoderSetPipeline(pass, ears_[i]);
      wgpuComputePassEncoderDispatchWorkgroups(pass, groups[i], std::uint32_t(ears.size()), 1);
    }
  }
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
  if (timed) {
    wgpuCommandEncoderResolveQuerySet(f->enc, querySet_, 0, 2, queryBuf_, 0);
    for (const auto &j : f->jobs)
      if (j->timed) wgpuCommandEncoderCopyBufferToBuffer(f->enc, queryBuf_, 0, j->K->pool[j->rb].time, 0, 16);
  }
  for (const auto &j : f->jobs) {
    const GpuKernel &k = *j->K;
    wgpuCommandEncoderCopyBufferToBuffer(f->enc, arena_[0], std::uint64_t(k.bases[wgsl::TAPE]) * 4, k.pool[j->rb].tape, 0, std::uint64_t(j->tapeWords) * 4);
    wgpuCommandEncoderCopyBufferToBuffer(f->enc, arena_[0], std::uint64_t(k.bases[wgsl::ST]) * 4, k.pool[j->rb].state, 0, std::uint64_t(k.NN) * 12);
  }
  WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(f->enc, nullptr);
  wgpuQueueSubmit(queue_, 1, &cmd);
  wgpuCommandBufferRelease(cmd);
  wgpuCommandEncoderRelease(f->enc);
  const auto t0 = std::chrono::steady_clock::now();
  for (auto &j : f->jobs) readBack(j, t0);
}

void GpuEngine::readBack(std::shared_ptr<Job> job, std::chrono::steady_clock::time_point t0) {
  job->t0 = t0;
  GpuKernel::Readback &rb = job->K->pool[job->rb];
  reading_++;
  std::vector<std::pair<WGPUBuffer, std::size_t>> maps = {{rb.tape, std::size_t(job->tapeWords) * 4}, {rb.state, std::size_t(job->K->NN) * 12}};
  if (job->timed) maps.push_back({rb.time, 16});
  job->maps = int(maps.size());
  for (const auto &[b, bytes] : maps) {
    WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    cb.mode = MODE;
    cb.userdata1 = new std::shared_ptr<Job>(job);
    cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView msg, void *u1, void *) {
      std::unique_ptr<std::shared_ptr<Job>> hold(static_cast<std::shared_ptr<Job> *>(u1));
      Job &j = **hold;
      if (j.alive.expired() || !*j.alive.lock()) return;   // the engine is gone
      if (status != WGPUMapAsyncStatus_Success) {
        if (!j.failed) j.engine->errors_.push_back("GPU readback failed: " + str(msg));
        j.failed = true;
      }
      if (--j.maps == 0) j.engine->deliver(j);
    };
    wgpuBufferMapAsync(b, WGPUMapMode_Read, 0, bytes, cb);
  }
}

void GpuEngine::deliver(Job &j) {
  GpuKernel &K = *j.K;
  GpuKernel::Readback &rb = K.pool[j.rb];
  reading_--;
  std::vector<float> samples, state;
  std::optional<double> gpuMs;
  if (!j.failed) {
    const auto *t = static_cast<const float *>(wgpuBufferGetConstMappedRange(rb.tape, 0, std::size_t(j.tapeWords) * 4));
    samples.assign(t, t + j.tapeWords);
    const auto *s = static_cast<const float *>(wgpuBufferGetConstMappedRange(rb.state, 0, std::size_t(K.NN) * 12));
    state.assign(s, s + std::size_t(K.NN) * 3);
    if (j.timed) {
      const auto *q = static_cast<const std::uint64_t *>(wgpuBufferGetConstMappedRange(rb.time, 0, 16));
      gpuMs = double(q[1] - q[0]) / 1e6;
    }
  }
  for (WGPUBuffer b : {rb.tape, rb.state, rb.time})
    if (b && wgpuBufferGetMapState(b) == WGPUBufferMapState_Mapped) wgpuBufferUnmap(b);
  rb.busy = false;
  K.inFlight--;
  const auto now = std::chrono::steady_clock::now();
  const double wall = ms(now - std::max(j.t0, K.lastDone));
  K.lastDone = now;
  if (K.dropped || j.failed) return;   // its voice was rebuilt or removed meanwhile
  if (j.on.timing) j.on.timing(wall, gpuMs, j.k / j.fs * 1000);
  K.pending[j.seq] = {std::move(samples), std::move(state)};
  for (auto it = K.pending.find(K.next); it != K.pending.end(); it = K.pending.find(K.next)) {   // in submission order
    auto [s, v] = std::move(it->second);
    K.pending.erase(it);
    K.next++;
    if (j.on.samples) j.on.samples(std::move(s));
    if (j.on.vis) j.on.vis(std::move(v));
  }
}

}  // namespace resonant
