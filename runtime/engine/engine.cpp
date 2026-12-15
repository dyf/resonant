// The engine as the page's modes worker loads it (docs/native.md, step 4): engine.wasm, standalone (no Emscripten
// glue), CPU only: a grid's modes solved (en_solve), as bytes for the page's session. (The mix and its voices run in the
// mix worker's threaded module since step 11: runtime/engine/mix.cpp.)
// Bytes cross as the JavaScript reads them out of memory: en_out_* is what the last calls had to say.
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "resonant/grid.hpp"
#include "resonant/session.hpp"
#include "resonant/spec.hpp"
#include "resonant/wire.hpp"

#define API extern "C" __attribute__((used, visibility("default")))

using namespace resonant;

namespace {

/* what the engine has to say since the JavaScript last asked: messages (bytes) and the last error */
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
    error = "the engine failed";
  }
  return false;
}

}  // namespace

/* ---------------------------------- memory ---------------------------------- */

API void *en_alloc(std::size_t n) { return std::malloc(n); }
API void en_free(void *p) { std::free(p); }
API unsigned en_out_count() { return unsigned(outbox.size()); }
API const std::uint8_t *en_out_ptr(unsigned i) { return outbox[i].data(); }
API unsigned en_out_len(unsigned i) { return unsigned(outbox[i].size()); }
API void en_out_clear() { outbox.clear(); }
API const char *en_error() { return error.c_str(); }

/* ------------------------------ the modes worker ------------------------------ */

/** A grid's modes (inst, G, R, shape: UTF-8) as bytes (wire.hpp encodeSolved) in the outbox. 0: it failed. */
API int en_solve(const char *inst, std::size_t ni, unsigned G, double R, const char *shape, std::size_t ns) {
  return guard([&] {
    const Spec *sp = spec(std::string_view(inst, ni));
    if (!sp) throw std::invalid_argument("no instrument " + std::string(inst, ni));
    const Grid grid = buildGrid(*sp, G, R, std::string_view(shape, ns));
    outbox.push_back(encodeSolved(solveFor(*sp, grid)));
  });
}
