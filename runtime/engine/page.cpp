// The engine as the page holds it (docs/native.md, step 4): engine-page, built by Emscripten with its JavaScript (the
// GPU's WebGPU comes through emdawnwebgpu). The session, its voices and the GPU's live here; the mix is in the audio
// worklet, the CPU voices simulate there or in voice threads (runtime/engine/engine.cpp), and modes are solved in the
// modes worker: what goes to them leaves through the outbox as bytes, what comes back arrives by pg_receive and
// pg_provide. src/app/engine.js is the page's side of this.
//
// local: the mix in here instead (pg_render), every message still crossing the wire: the same as the page's threads
// would make of it, for tests.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "resonant/json.hpp"
#include "resonant/session.hpp"
#include "resonant/wire.hpp"
#ifdef RESONANT_GPU
#include "resonant/gpu.hpp"
#include "resonant/gpu_voices.hpp"
#endif

#define API extern "C" __attribute__((used, visibility("default")))

using namespace resonant;

namespace {

/** What the page has to say: to the mix (bytes), a modes request (key, instrument, G, R, shape). */
enum Tag : int { TO_MIX = 0, SOLVE = 1 };
struct Out {
  int tag;
  Bytes b;
};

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

void putString(Bytes &b, const std::string &s) {
  const auto n = std::uint32_t(s.size());
  b.insert(b.end(), reinterpret_cast<const std::uint8_t *>(&n), reinterpret_cast<const std::uint8_t *>(&n) + 4);
  b.insert(b.end(), s.begin(), s.end());
}
template <class T>
void putNumber(Bytes &b, T x) {
  b.insert(b.end(), reinterpret_cast<const std::uint8_t *>(&x), reinterpret_cast<const std::uint8_t *>(&x) + sizeof x);
}

}  // namespace

struct Page {
  Page(double rate, std::uint32_t seed, bool local, GpuHost *gpu)
      : mixer(rate, [this] { return now; }),
        audio(rate, [this] { return now; },
              [this, local](Bytes b) {
                if (local) end->receive(b);
                else out.push_back({TO_MIX, std::move(b)});
              }),
        end(local ? std::make_unique<MixEnd>(mixer, [this](Bytes b) { audio.receive(b); }) : nullptr),
        session(audio, seed, gpu) {
    session.solveElsewhere([this](const std::string &key, const Spec &spec, const Grid &grid, const std::string &shape) {
      Bytes b;
      putString(b, key);
      putString(b, spec.id);
      putNumber(b, std::uint32_t(grid.G));
      putNumber(b, grid.R);
      putString(b, shape);
      out.push_back({SOLVE, std::move(b)});
    });
  }
  double now = 0;
  Mixer mixer;   // local only
  WireAudio audio;
  std::unique_ptr<MixEnd> end;
  Session session;
  std::vector<Out> out;
  std::vector<float> lr;
  std::string text;
};

/* ---------------------------------- the page ---------------------------------- */

API Page *pg_new(double rate, unsigned seed, int local) {
  Page *p = nullptr;
  guard([&] { p = new Page(rate, seed, local != 0, nullptr); });
  return p;
}
API void pg_free(Page *p) { delete p; }
API const char *pg_error() { return error.c_str(); }
/** The audio time (s) of the next sample out, as the page reckons it. */
API void pg_now(Page *p, double t) { p->now = t; }

API unsigned pg_out_count(Page *p) { return unsigned(p->out.size()); }
API int pg_out_tag(Page *p, unsigned i) { return p->out[i].tag; }
API const std::uint8_t *pg_out_ptr(Page *p, unsigned i) { return p->out[i].b.data(); }
API unsigned pg_out_len(Page *p, unsigned i) { return unsigned(p->out[i].b.size()); }
API void pg_out_clear(Page *p) { p->out.clear(); }

/** Bytes from the mix or a voice thread (wire.hpp FromMix: a report, a dropout). */
API int pg_receive(Page *p, const std::uint8_t *b, std::size_t n) {
  return guard([&] { p->audio.receive({b, n}); });
}
/** A modes request's answer (key: the request's; the modes worker's bytes). */
API int pg_provide(Page *p, const char *key, const std::uint8_t *b, std::size_t n) {
  return guard([&] { p->session.provide(key, decodeSolved({b, n})); });
}

/** Build a piece's voice where the page placed it (backend: cpu, gpu; empty: as its settings say). Its id, or "". */
API const char *pg_build(Page *p, const char *piece, const char *backend) {
  p->text.clear();
  guard([&] {
    Voice *v = p->session.build(piece, *backend ? std::optional<std::string>(backend) : std::nullopt);
    if (v) p->text = v->id;
  });
  return p->text.c_str();
}
/** Change a piece's settings (a JSON object, as a score's set); at < 0: now. */
API int pg_set(Page *p, const char *piece, const char *json, double at) {
  return guard([&] { p->session.set(piece, Json::parse(json), at < 0 ? std::nullopt : std::optional<double>(at)); });
}
/** A gesture (JSON, as a score's event; t: its time, none: now): 1 played, 0 not, -1 failed. */
API int pg_perform(Page *p, const char *piece, const char *json) {
  int r = -1;
  guard([&] {
    const Json e = Json::parse(json);
    r = p->session.perform(piece, gestureOf(e, e.num("t"))) ? 1 : 0;
  });
  return r;
}
/** A piece struck where its player lands (where: hasWhere ? [x, y] : its own); at < 0: now. */
API int pg_play(Page *p, const char *piece, double vel, double at, int hasWhere, double x, double y) {
  int r = -1;
  guard([&] {
    r = p->session.play(piece, vel, at < 0 ? std::nullopt : std::optional<double>(at),
                        hasWhere ? std::optional<std::array<double, 2>>(std::array<double, 2>{x, y}) : std::nullopt)
            ? 1
            : 0;
  });
  return r;
}
API void pg_master(Page *p) { guard([&] { p->session.postMaster(); }); }
API void pg_drop(Page *p, const char *piece) { guard([&] { p->session.drop(piece); }); }

/* what a voice draws: valid until the next call that may change it */
API int pg_has(Page *p, const char *piece) { return p->session.voice(piece) ? 1 : 0; }
API const char *pg_voice_id(Page *p, const char *piece) {
  Voice *v = p->session.voice(piece);
  p->text = v ? v->id : "";
  return p->text.c_str();
}
API const char *pg_engine(Page *p, const char *piece) {
  Voice *v = p->session.voice(piece);
  p->text = v ? v->view.engine : "";
  return p->text.c_str();
}
API int pg_asleep(Page *p, const char *piece) {
  Voice *v = p->session.voice(piece);
  return v && v->view.asleep;
}
API unsigned pg_modes(Page *p, const char *piece) {
  Voice *v = p->session.voice(piece);
  return v ? v->view.modes : 0;
}
API unsigned pg_surface_n(Page *p, const char *piece) {
  Voice *v = p->session.voice(piece);
  return v ? unsigned(v->view.u.size()) : 0;
}
API const float *pg_surface_u(Page *p, const char *piece) { return p->session.voice(piece)->view.u.data(); }
API const float *pg_surface_e(Page *p, const char *piece) { return p->session.voice(piece)->view.e.data(); }

/* ---------------------------------- local ---------------------------------- */

/** The next L samples of the local mix: left then right (2 L floats); now moves on by L samples. */
API const float *pg_render(Page *p, unsigned L) {
  bool ok = guard([&] {
    const auto [l, r] = p->mixer.render(L);
    p->lr.assign(l, l + L);
    p->lr.insert(p->lr.end(), r, r + L);
  });
  p->now += L / p->mixer.rate();
  return ok ? p->lr.data() : nullptr;
}
