// The threaded mix module's test build (mix_test.mjs; test/runtime/mix-threads.test.js): a score rendered offline on
// pthreads, the voices across n threads, to check the output is the same for any count in WebAssembly too.
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "resonant/json.hpp"
#include "resonant/session.hpp"

#define API extern "C" __attribute__((used, visibility("default")))

using namespace resonant;

namespace {
struct Rendered {
  Offline::Result r;
  std::string err;
  unsigned threads = 0;
};
}  // namespace

/** Render a score (JSON) at a rate with a seed, the mix on n threads. Read it with mt_rendered_*. */
API Rendered *mt_render(const char *score, double rate, unsigned seed, unsigned threads) {
  auto *o = new Rendered();
  try {
    Offline off(rate, seed, nullptr, false);
    off.threads(threads);
    o->threads = off.threads();
    o->r = off.render(Json::parse(score), false);
  } catch (const std::exception &e) {
    o->err = e.what();
  }
  return o;
}
API const char *mt_rendered_error(const Rendered *o) { return o->err.c_str(); }
API unsigned mt_rendered_threads(const Rendered *o) { return o->threads; }
API unsigned mt_rendered_length(const Rendered *o) { return unsigned(o->r.left.size()); }
API const float *mt_rendered_left(const Rendered *o) { return o->r.left.data(); }
API const float *mt_rendered_right(const Rendered *o) { return o->r.right.data(); }
API void mt_rendered_free(Rendered *o) { delete o; }
