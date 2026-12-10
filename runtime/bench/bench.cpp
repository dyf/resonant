// What the C++ runtime costs on top of the kernels, natively (docs/native.md, step 3, module 4).
//
// Each grid instrument, set up as a voice is (default settings and grid), struck twice, plays a second at 48 kHz,
// 4 steps a sample, in 128-sample calls, two ways:
//
//   core     Core::run: the runtime packs the parameter block (hits, ramps, finger) and runs the kernels
//   kernels  the same blocks, written beforehand, and the kernels alone (Core::runBlock)
//
// Then the mode shapes (module 5): probing the cymbal's operators, solving for its modes and its von Karman stress
// modes, on its CPU and GPU grids. And the kick (module 6): building its model, and playing a second of a stroke; the strings (module 7) alike.
//
// Best of five, one thread. Needs dist/runtime/bench-params.txt (node runtime/bench/params.js).
//
//   build-native/runtime_bench [dist/runtime/bench-params.txt]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "kit.h"
#include "resonant/core.hpp"
#include "resonant/coupling.hpp"
#include "resonant/kick.hpp"
#include "resonant/strings.hpp"
#include "resonant/modes.hpp"

using namespace resonant;
using Clock = std::chrono::steady_clock;

namespace {

constexpr double RATE = 48000;
constexpr unsigned K = 4, CHUNK = 128, CALLS = 375;   // a second

Excitation struck(const Grid &g) {
  Excitation ex;
  ex.mk = g.ix[g.ix.size() / 4];
  const double G = g.G;
  addHit(ex, {G / 2 + 2, G / 2, 1.5, 0.4, 20, 0});
  addHit(ex, {G / 2 - 3, G / 2 + 2, 1.2, 0.3, 15, std::floor(0.4 * RATE)});
  return ex;
}

double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

}  // namespace

int main(int argc, char **argv) {
  kit_ftz();
  std::ifstream in(argc > 1 ? argv[1] : "dist/runtime/bench-params.txt");
  if (!in) { std::fprintf(stderr, "no bench-params.txt: node runtime/bench/params.js\n"); return 1; }
  std::printf("%-8s %10s %10s %9s   (ms per second of sound, best of 5)\n", "", "core", "kernels", "overhead");
  for (std::string line; std::getline(in, line);) {
    std::istringstream ls(line);
    std::string id;
    unsigned G;
    double R;
    ls >> id >> G >> R;
    const Spec *sp = spec(id);
    if (!sp) continue;
    std::vector<double> P;
    for (double v; ls >> v;) P.push_back(v);

    Core core(*sp);
    const Layout lay = layout(*sp);
    // the blocks the core will write, for the kernels-alone run
    std::vector<std::vector<unsigned char>> blocks;
    {
      core.setup(buildGrid(*sp, G, R, "default"));
      Excitation ex = struck(core.grid());
      for (unsigned c = 0; c < CALLS; c++) {
        core.run(CHUNK, P.data(), ex, K, RATE);
        auto *b = static_cast<unsigned char *>(core.params());
        blocks.emplace_back(b, b + lay.size);
      }
    }
    double best[2] = {1e9, 1e9};
    float sink = 0;
    for (int rep = 0; rep < 5; rep++) {
      for (int way = 0; way < 2; way++) {
        core.reset();
        core.setStress(nullptr);
        Excitation ex = struck(core.grid());
        const auto t0 = Clock::now();
        for (unsigned c = 0; c < CALLS; c++) {
          std::span<const float> out;
          if (way == 0) out = core.run(CHUNK, P.data(), ex, K, RATE);
          else { std::memcpy(core.params(), blocks[c].data(), lay.size); out = core.runBlock(); }
          sink += out[0];
        }
        best[way] = std::min(best[way], ms(t0, Clock::now()));
      }
    }
    std::printf("%-8s %10.1f %10.1f %8.1f%%%s\n", id.c_str(), best[0], best[1], 100 * (best[0] - best[1]) / best[1], sink == 12345 ? "!" : "");
  }

  // mode shapes
  const Spec *cy = spec("cymbal");
  if (!cy) return 0;
  std::printf("\n%-14s %8s %8s %8s %8s   (ms, best of 5)\n", "cymbal modes", "probe", "solve", "stress", "modes");
  for (const GridSize &gs : {cy->cpu, cy->gpu}) {
    const Grid grid = buildGrid(*cy, gs.G, gs.R, "default");
    double best[3] = {1e9, 1e9, 1e9};
    unsigned count = 0;
    for (int rep = 0; rep < 5; rep++) {
      Core core(*cy);
      const auto t0 = Clock::now();
      const Operators ops = probeOperators(core, grid);
      const auto t1 = Clock::now();
      const Modes m = solveModes(ops.at("B"), ops.at("L"), grid, lambdaBound(*cy));
      const auto t2 = Clock::now();
      const StressModes a = airyModes(ops.at("L"), grid, cy->airyModes, CouplingKind::vk);
      const auto t3 = Clock::now();
      best[0] = std::min(best[0], ms(t0, t1));
      best[1] = std::min(best[1], ms(t1, t2));
      best[2] = std::min(best[2], ms(t2, t3));
      count = m.count + 0 * a.na;
    }
    std::printf("G = %-10u %8.1f %8.1f %8.1f %8u\n", gs.G, best[0], best[1], best[2], count);
  }

  // the kick (module 6): building its model, and a second of a stroke
  std::printf("\n%-14s %8s %8s %8s   (ms, best of 5)\n", "kick", "model", "1 s", "modes");
  KickParams kp;
  kp.strikeAt = {0.05, 0.35, 0.65};
  double bm = 1e9, br = 1e9;
  unsigned modes = 0;
  float sink = 0;
  for (int rep = 0; rep < 5; rep++) {
    kp.fB = 55 + rep * 1e-9;   // a new model each time (the Bessel zeros stay cached, as in the page)
    const auto t0 = Clock::now();
    const auto m = kickModel(kp, RATE);
    const auto t1 = Clock::now();
    KickEngine e;
    e.setModel(m);
    e.stroke(3.5);
    const auto t2 = Clock::now();
    for (unsigned c = 0; c < CALLS; c++) sink += e.run(CHUNK).first[0];
    bm = std::min(bm, ms(t0, t1));
    br = std::min(br, ms(t2, Clock::now()));
    modes = m->M;
  }
  std::printf("%-14s %8.1f %8.1f %8u%s\n", "default", bm, br, modes, sink == 12345 ? "!" : "");

  // the strings (module 7): a model, and a second of a strummed chord
  std::printf("\n%-14s %8s %8s %8s   (ms, best of 5)\n", "strings", "model", "1 s", "modes");
  for (const bool guitar : {false, true}) {
    double sm = 1e9, sr = 1e9;
    unsigned M = 0;
    for (int rep = 0; rep < 5; rep++) {
      const auto t0 = Clock::now();
      StringModel m = stringModel(guitar ? guitarDefaults() : bassDefaults(), RATE);
      const auto t1 = Clock::now();
      M = m.M;
      StringEngine e;
      e.setModel(std::move(m));
      for (unsigned s = 0; s < e.model().Ns.size(); s++) e.pluck(s, Pluck{}, int(200 * s));
      const auto t2 = Clock::now();
      for (unsigned c = 0; c < CALLS; c++) sink += e.run(CHUNK)[0];
      sm = std::min(sm, ms(t0, t1));
      sr = std::min(sr, ms(t2, Clock::now()));
    }
    std::printf("%-14s %8.2f %8.1f %8u%s\n", guitar ? "guitar" : "bass", sm, sr, M, sink == 12345 ? "!" : "");
  }
}
