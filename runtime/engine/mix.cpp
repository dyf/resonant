// The mix as the page's mix worker runs it (src/cpu/mix-worker.js; docs/native.md, step 11): engine-mix.mjs, built
// with Emscripten's pthreads, so the voices simulate side by side on shared memory exactly as natively
// (Mixer::threads, src/pool.cpp). The session's bytes in (wire.hpp ToMix), the sound out a block at a time, reports and
// dropouts back as bytes (mx_out_*: what the last calls had to say).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <string>
#include <vector>

#include "resonant/session.hpp"
#include "resonant/wire.hpp"

#define API extern "C" __attribute__((used, visibility("default")))

using namespace resonant;

namespace {

std::vector<Bytes> outbox;
std::string error;

template <class F>
bool guard(F &&f) {
  try {
    f();
    return true;
  } catch (const std::exception &e) {
    error = e.what();
  } catch (...) {
    error = "the mix failed";
  }
  return false;
}

struct Mix {
  explicit Mix(double rate) : mixer(rate, [this] { return now; }), end(mixer, [](Bytes b) { outbox.push_back(std::move(b)); }) {}
  double now = 0;
  Mixer mixer;
  MixEnd end;
  std::vector<float> out;
  std::map<std::string, double> peaks;   // each voice's loudest sample since the last ask (for tests)
  std::string text;
};

}  // namespace

API unsigned mx_out_count() { return unsigned(outbox.size()); }
API const std::uint8_t *mx_out_ptr(unsigned i) { return outbox[i].data(); }
API unsigned mx_out_len(unsigned i) { return unsigned(outbox[i].size()); }
API void mx_out_clear() { outbox.clear(); }
API const char *mx_error() { return error.c_str(); }

API Mix *mx_new(double rate) {
  Mix *m = nullptr;
  guard([&] { m = new Mix(rate); });
  return m;
}
/** How many threads simulate the voices, this one included (Mixer::threads; at most the module's pthread pool + 1). */
API void mx_threads(Mix *m, unsigned n) { guard([&] { m->mixer.threads(std::max(1u, n)); }); }
API unsigned mx_thread_count(Mix *m) { return m->mixer.threads(); }
/** The audio time (s) of the next sample out. */
API void mx_now(Mix *m, double t) { m->now = t; }
/** A message from the session (wire.hpp ToMix). 0: it failed (mx_error). */
API int mx_receive(Mix *m, const std::uint8_t *p, std::size_t n) {
  return guard([&] { m->end.receive({p, n}); });
}
/** The next L (at most 1024) samples: left then right (2 L floats), valid until the next call; null if it failed. */
API const float *mx_render(Mix *m, unsigned L) {
  const bool ok = guard([&] {
    const auto [l, r] = m->mixer.render(L);
    m->out.assign(l, l + L);
    m->out.insert(m->out.end(), r, r + L);
  });
  return ok ? m->out.data() : nullptr;
}
/** Each voice's loudest sample since the last ask, as JSON ({ id: peak }); starts keeping them at the first ask. */
API const char *mx_peaks(Mix *m) {
  if (!m->mixer.tap)
    m->mixer.tap = [m](const std::string &id, const float *x, unsigned L) {
      double &pk = m->peaks[id];
      for (unsigned i = 0; i < L; i++) pk = std::max(pk, double(std::abs(x[i])));
    };
  std::string o = "{";
  char b[48];
  for (const auto &[id, pk] : m->peaks) {
    std::snprintf(b, sizeof b, "%.9g", pk);
    o += (o.size() > 1 ? ",\"" : "\"") + id + "\":" + b;
  }
  m->text = o + "}";
  m->peaks.clear();
  return m->text.c_str();
}
