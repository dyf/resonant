// The GPU host natively (docs/native.md, module 10): open the GPU, put every grid instrument and a modal voice in
// the kit, strike each grid voice, run batches frame by frame (callbacks through process()), and print each voice's
// peak and the time the GPU took. test/native/test_gpu.py runs it. Exit status 0 when every struck voice sounded
// and no device error came; 1 without a GPU; 2 otherwise.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "resonant/gpu.hpp"
#include "resonant/grid.hpp"
#include "resonant/params.hpp"
#include "resonant/spec.hpp"

using namespace resonant;

/** The grid's side, the steps a sample, the frames and a frame's samples can be set from outside. */
static unsigned setting(const char *name, unsigned otherwise) { const char *v = std::getenv(name); return v ? unsigned(std::atoi(v)) : otherwise; }

int main(int argc, char **argv) {   // the instruments to run (none: all of them)
  std::unique_ptr<GpuEngine> gpu;
  std::string why;
  GpuEngine::create([&](std::unique_ptr<GpuEngine> g, std::string w) { gpu = std::move(g); why = std::move(w); });
  if (!gpu) { std::printf("no GPU: %s\n", why.c_str()); return 1; }
  gpu->WG = setting("SMOKE_WG", gpu->WG);
  std::printf("gpu: %s, %u threads, subgroups %d, timestamps %d\n", gpu->name.c_str(), gpu->WG, gpu->subgroups, gpu->timestamps);
  struct Voice {
    const Spec *spec;
    Grid grid;
    GpuKernel *k;
    Layout lay;
    Excitation ex;
    std::vector<double> P;
    unsigned K;
    float peak = 0;
    double energy = 0;
    std::size_t batches = 0;
  };
  const double fs = 48000;
  std::vector<std::unique_ptr<Voice>> voices;
  for (const Spec &s : specs()) {
    if (argc > 1 && std::none_of(argv + 1, argv + argc, [&](const char *a) { return s.id == a; })) continue;
    const unsigned G = std::min(setting("SMOKE_G", s.gpu.G), gpu->maxGrid(s));
    const double R = s.gpu.R * G / s.gpu.G;
    auto v = std::make_unique<Voice>(Voice{&s, buildGrid(s, G, R), nullptr, layout(s), {}, {}, 0});
    v->k = gpu->addVoice(s, v->grid);
    if (s.coupling == CouplingKind::stretch) gpu->setAiry(v->k);
    const Setting none = [](std::string_view) { return std::optional<double>(); };
    v->K = setting("SMOKE_K", stepsFor(s, none, fs, R));
    v->P = paramsFor(s, none, fs, v->K, R);
    v->ex.mk = v->grid.ix[v->grid.ix.size() / 2];
    v->ex.frad = 0.05 * R;
    addHit(v->ex, {G / (s.plate > 0 ? 4.0 : 2.0) + 1.3, G / 2.0 - 2.1, 0.06 * R, 1.0, 24, 3});
    voices.push_back(std::move(v));
  }
  GpuKernel *kick = gpu->addModalVoice("kick", "drum2");   // in the kit, idle (nothing loaded: its sample count stays 0)
  (void)kick;

  const unsigned k = setting("SMOKE_SAMPLES", 512), frames = setting("SMOKE_FRAMES", 20);
  std::vector<std::uint8_t> block;
  double gpuMs = 0;
  for (unsigned f = 0; f < frames; f++) {
    gpu->beginFrame();
    for (auto &v : voices) {
      block.assign(v->lay.size, 0);
      packParams(*v->spec, v->lay, v->ex, v->P.data(), v->K, k, fs, block.data());
      Voice *vp = v.get();
      GpuOn on;
      on.samples = [vp](std::vector<float> &&s) { for (float x : s) { vp->peak = std::max(vp->peak, std::fabs(x)); vp->energy += double(x) * x; } vp->batches++; };
      on.timing = [&gpuMs](double, std::optional<double> g, double) { if (g) gpuMs += *g; };
      gpu->dispatch(v->k, k, block.data(), block.size(), fs, std::move(on));
    }
    gpu->endFrame();
    while (gpu->reading() >= 2 * voices.size()) gpu->process();   // two frames in flight at most
  }
  if (!gpu->settle()) { std::puts("timed out"); return 2; }
  bool ok = gpu->errors().empty();
  for (const std::string &e : gpu->errors()) std::printf("error: %s\n", e.c_str());
  for (auto &v : voices) {
    std::printf("%s: G %u, %u steps, %zu batches, peak %.3g, energy %.9g\n", v->spec->id.c_str(), v->grid.G, v->K, v->batches, double(v->peak), v->energy);
    ok = ok && v->batches == frames && v->peak > 0 && std::isfinite(v->peak);
  }
  std::printf("gpu time: %.3f ms per frame of %.1f ms audio\n", gpuMs / voices.size() / frames, k / fs * 1000);
  return ok ? 0 : 2;
}
