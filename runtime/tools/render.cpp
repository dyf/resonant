// Render a score (docs/headless.md) with the C++ runtime, natively:
//
//   resonant-render score.json|song.txt|song.mid out.wav [--rate 48000] [--seed n] [--bits 16|24|32] [--stems dir] [--backend cpu|gpu]
//                                      [--threads n]
//
// A MIDI file plays as the score it makes (resonant/midi.hpp), and so does a text in the notation (docs/notation.md). The score's rate, seed and backend are used unless
// given here. --threads: how many threads simulate the voices
// (default: one per hardware thread); the output is the same for any count. With backend gpu the pieces run on the GPU (Dawn)
// when the build has one and the machine an adapter; otherwise "no GPU". The WAV is float32
// (format 3) or PCM, as src/core/wav.js writes it (resonant/wav.hpp). Errors go to stderr with exit code 1.
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "resonant/midi.hpp"
#include "resonant/notation.hpp"
#include "resonant/score.hpp"
#include "resonant/session.hpp"
#include "resonant/wav.hpp"
#ifdef RESONANT_GPU
#include <memory>
#include "resonant/gpu.hpp"
#include "resonant/gpu_voices.hpp"
#endif

using namespace resonant;

namespace {

void write(const std::string &path, const std::vector<std::uint8_t> &bytes) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
  f.close();
  if (!f) throw std::runtime_error("could not write all of " + path);
}

// an option's number, from lo to hi
double number(const std::string &option, const std::string &text, double lo, double hi, bool whole = true) {
  double x = 0;
  const auto r = std::from_chars(text.data(), text.data() + text.size(), x);
  if (r.ec != std::errc() || r.ptr != text.data() + text.size() || !(x >= lo && x <= hi) || (whole && x != std::floor(x)))
    throw std::invalid_argument(option + " takes a " + (whole ? "whole number" : "number") + " from " + std::to_string(std::uint64_t(lo)) + " to " +
                                std::to_string(std::uint64_t(hi)) + ", not " + text);
  return x;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    std::vector<std::string> pos;
    double rate = 0;
    std::optional<std::uint32_t> seed;
    unsigned bits = 32;
    std::string stems, backend;
    unsigned threads = 0;
    for (int i = 1; i < argc; i++) {
      const std::string a = argv[i];
      const auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
        return argv[++i];
      };
      if (a == "--rate") rate = number(a, next(), 8000, 192000, false);
      else if (a == "--seed") seed = std::uint32_t(number(a, next(), 0, 4294967295.0));
      else if (a == "--bits") bits = unsigned(number(a, next(), 16, 32));
      else if (a == "--stems") stems = next();
      else if (a == "--backend") backend = next();
      else if (a == "--threads") threads = unsigned(number(a, next(), 0, 1024));
      else pos.push_back(a);
    }
    if (pos.size() != 2 || (bits != 16 && bits != 24 && bits != 32) || (!backend.empty() && backend != "cpu" && backend != "gpu")) {
      std::cerr << "usage: resonant-render score.json|song.txt|song.mid out.wav [--rate 48000] [--seed n] [--bits 16|24|32] [--stems dir] [--backend cpu|gpu] [--threads n]\n";
      return 2;
    }
    std::ifstream f(pos[0], std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + pos[0]);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    const std::span<const std::uint8_t> bytes(reinterpret_cast<const std::uint8_t *>(text.data()), text.size());
    unsigned leftOut = 0;
    std::vector<std::string> notes;
    Json score = isMidi(bytes) ? midiScore(bytes, &leftOut) : scoreFrom(text, &notes);   // a MIDI file plays as its score
    for (const std::string &n : notes) std::cerr << pos[0] << ": " << n << "\n";
    if (leftOut) std::cerr << pos[0] << ": " << leftOut << " notes left out: nothing in the kit plays them\n";
    if (!backend.empty()) {   // the score's backend, replaced
      checkScore(score);
      Json::Object o;
      for (const auto &kv : score.object()) if (kv.first != "backend") o.push_back(kv);
      o.emplace_back("backend", Json(backend));
      score = Json(std::move(o));
    }
    checkScore(score);
    if (rate == 0) rate = score.num("rate").value_or(48000);
    if (!seed) seed = std::uint32_t(score.num("seed").value_or(1));
    GpuHost *host = nullptr;
#ifdef RESONANT_GPU
    std::unique_ptr<GpuEngine> gpu;
    std::unique_ptr<GpuVoices> voices;
    if (score.str("backend") == "gpu") {   // natively the engine opens at once (no adapter: no GPU, as without one)
      GpuEngine::create([&](std::unique_ptr<GpuEngine> g, std::string) { gpu = std::move(g); });
      if (gpu) { voices = std::make_unique<GpuVoices>(*gpu); host = voices.get(); }
    }
#endif
    Offline off(rate, *seed, host);
    off.threads(threads);
    const Offline::Result r = off.render(score, !stems.empty());
    if (r.unders) std::cerr << pos[1] << ": the GPU fell behind " << r.unders << " times\n";
    write(pos[1], wavBytes({&r.left, &r.right}, std::uint32_t(rate), bits));
    if (!stems.empty()) std::filesystem::create_directories(stems);
    for (const auto &[p, x] : r.stems) write(stems + "/" + p + ".wav", wavBytes({&x}, std::uint32_t(rate), bits));
    std::cerr << pos[1] << ": " << r.left.size() / rate << " s at " << rate << " Hz, " << off.threads() << (off.threads() == 1 ? " thread\n" : " threads\n");
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "resonant-render: " << e.what() << "\n";
    return 1;
  }
}
