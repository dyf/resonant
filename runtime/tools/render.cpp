// Render a score (docs/headless.md) with the C++ runtime, as bin/render.js does with the JavaScript's:
//
//   resonant-render score.json out.wav [--rate 48000] [--seed n] [--bits 16|24|32] [--stems dir] [--backend cpu|gpu]
//                                      [--threads n]
//
// The score's rate, seed and backend are used unless given here. --threads: how many threads simulate the voices
// (default: one per hardware thread); the output is the same for any count (docs/native.md, step 6). With backend gpu the pieces run on the GPU (Dawn,
// docs/native.md module 10) when the build has one and the machine an adapter; otherwise "no GPU". The WAV is float32
// (format 3) or PCM, as src/core/offline.js wavBytes writes it. Errors go to stderr with exit code 1.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "resonant/session.hpp"
#ifdef RESONANT_GPU
#include <memory>
#include "resonant/gpu.hpp"
#include "resonant/gpu_voices.hpp"
#endif

using namespace resonant;

namespace {

/** src/core/offline.js wavBytes. */
std::vector<std::uint8_t> wavBytes(const std::vector<const std::vector<float> *> &ch, std::uint32_t rate, unsigned bits) {
  const std::uint32_t C = std::uint32_t(ch.size()), N = std::uint32_t(ch[0]->size()), bps = bits / 8, data = N * C * bps;
  const bool flt = bits == 32;
  std::vector<std::uint8_t> b(44 + std::size_t(data));
  const auto u16 = [&](std::size_t o, std::uint32_t v) { b[o] = std::uint8_t(v); b[o + 1] = std::uint8_t(v >> 8); };
  const auto u32 = [&](std::size_t o, std::uint32_t v) { u16(o, v & 0xffff); u16(o + 2, v >> 16); };
  std::memcpy(&b[0], "RIFF", 4); u32(4, 36 + data); std::memcpy(&b[8], "WAVE", 4);
  std::memcpy(&b[12], "fmt ", 4); u32(16, 16); u16(20, flt ? 3 : 1); u16(22, C);
  u32(24, rate); u32(28, rate * C * bps); u16(32, C * bps); u16(34, bits);
  std::memcpy(&b[36], "data", 4); u32(40, data);
  const double full = std::ldexp(1.0, int(bits) - 1) - 1;
  std::size_t o = 44;
  for (std::uint32_t i = 0; i < N; i++)
    for (std::uint32_t c = 0; c < C; c++, o += bps) {
      const float x = (*ch[c])[i];
      if (flt) { std::uint32_t v; std::memcpy(&v, &x, 4); u32(o, v); continue; }
      // Math.round, then clamped
      const double q = std::max(-full - 1, std::min(full, std::floor(double(x) * full + 0.5)));
      const std::int32_t v = std::int32_t(q);
      b[o] = std::uint8_t(v); b[o + 1] = std::uint8_t(v >> 8);
      if (bits == 24) b[o + 2] = std::uint8_t(v >> 16);
    }
  return b;
}

void write(const std::string &path, const std::vector<std::uint8_t> &bytes) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
}

}  // namespace

int main(int argc, char **argv) {
  try {
    std::vector<std::string> pos;
    double rate = 0;
    long seed = -1;
    unsigned bits = 32;
    std::string stems, backend;
    unsigned threads = 0;
    for (int i = 1; i < argc; i++) {
      const std::string a = argv[i];
      const auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
        return argv[++i];
      };
      if (a == "--rate") rate = std::stod(next());
      else if (a == "--seed") seed = std::stol(next());
      else if (a == "--bits") bits = unsigned(std::stoul(next()));
      else if (a == "--stems") stems = next();
      else if (a == "--backend") backend = next();
      else if (a == "--threads") threads = unsigned(std::stoul(next()));
      else pos.push_back(a);
    }
    if (pos.size() != 2 || (bits != 16 && bits != 24 && bits != 32) || (!backend.empty() && backend != "cpu" && backend != "gpu")) {
      std::cerr << "usage: resonant-render score.json out.wav [--rate 48000] [--seed n] [--bits 16|24|32] [--stems dir] [--backend cpu|gpu] [--threads n]\n";
      return 2;
    }
    std::ifstream f(pos[0], std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + pos[0]);
    std::stringstream ss;
    ss << f.rdbuf();
    Json score = Json::parse(ss.str());
    if (!backend.empty()) {   // the score's backend, replaced
      if (!score.isObject()) throw std::invalid_argument("a score is a JSON object");
      Json::Object o;
      for (const auto &kv : score.object()) if (kv.first != "backend") o.push_back(kv);
      o.emplace_back("backend", Json(backend));
      score = Json(std::move(o));
    }
    if (rate == 0) rate = score.num("rate").value_or(48000);
    if (seed < 0) seed = long(score.num("seed").value_or(1));
    GpuHost *host = nullptr;
#ifdef RESONANT_GPU
    std::unique_ptr<GpuEngine> gpu;
    std::unique_ptr<GpuVoices> voices;
    if (score.str("backend") == "gpu") {   // natively the engine opens at once (no adapter: no GPU, as without one)
      GpuEngine::create([&](std::unique_ptr<GpuEngine> g, std::string) { gpu = std::move(g); });
      if (gpu) { voices = std::make_unique<GpuVoices>(*gpu); host = voices.get(); }
    }
#endif
    Offline off(rate, std::uint32_t(seed), host);
    off.threads(threads);
    const Offline::Result r = off.render(score, !stems.empty());
    if (r.unders) std::cerr << pos[1] << ": the GPU fell behind " << r.unders << " times\n";
    write(pos[1], wavBytes({&r.left, &r.right}, std::uint32_t(rate), bits));
    for (const auto &[p, x] : r.stems) write(stems + "/" + p + ".wav", wavBytes({&x}, std::uint32_t(rate), bits));
    std::cerr << pos[1] << ": " << r.left.size() / rate << " s at " << rate << " Hz, " << off.threads() << (off.threads() == 1 ? " thread\n" : " threads\n");
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "resonant-render: " << e.what() << "\n";
    return 1;
  }
}
