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

#include "resonant/instruments.hpp"
#include "resonant/json.hpp"
#include "resonant/kick.hpp"
#include "resonant/modes.hpp"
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

std::string jstr(const std::string &s) {
  std::string o = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (c == '\n') { o += "\\n"; continue; }
    o += c;
  }
  return o + "\"";
}
std::string jnum(double x) {
  if (!std::isfinite(x)) return "null";
  char b[32];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}
std::string jvalue(const Value &v) { return std::holds_alternative<double>(v) ? jnum(std::get<double>(v)) : jstr(std::get<std::string>(v)); }

/**
 * A drum's boom and punch (src/instruments/kick.js tones): the lowest coupled mode in which the heads move together
 * (little air compressed), and the strongest compressing one, from the m = 0 modes below 400 Hz and the axisymmetric
 * air modes.
 */
std::pair<std::optional<double>, std::optional<double>> kickTones(const KickModel &model) {
  constexpr double PI = 3.141592653589793;
  std::vector<std::size_t> sel, ks;
  for (std::size_t i = 0; i < model.kept.size(); i++)
    if (model.kept[i].m == 0 && model.W[i] < 2 * PI * 400) sel.push_back(i);
  for (std::size_t k = 0; k < model.cav.size(); k++)
    if (model.cav[k].m == 0) ks.push_back(k);
  const std::size_t n = sel.size() + ks.size(), ns = sel.size();
  if (!n) return {};
  std::vector<double> A(n * n, 0.0);
  std::map<std::size_t, std::size_t> pos;
  for (std::size_t r = 0; r < ns; r++) {
    pos[sel[r]] = r;
    A[r * n + r] = double(model.W[sel[r]]) * model.W[sel[r]];
  }
  for (std::size_t kk = 0; kk < ks.size(); kk++) {
    const std::size_t k = ks[kk], q = ns + kk;
    std::vector<double> c(ns, 0.0);
    for (std::int32_t o = model.rowPtr[k]; o < model.rowPtr[k + 1]; o++) {
      const auto it = pos.find(std::size_t(model.col[std::size_t(o)]));
      if (it != pos.end()) c[it->second] = model.val[std::size_t(o)];
    }
    const double cw = model.CW[k];
    A[q * n + q] = cw * cw;
    for (std::size_t r = 0; r < ns; r++) {
      A[r * n + q] = A[q * n + r] = cw * c[r];
      for (std::size_t s = 0; s < ns; s++) A[r * n + s] += c[r] * c[s];
    }
  }
  const Eigen E = eigh(A.data(), unsigned(n));
  std::optional<double> boom, punch;
  double best = 0;
  for (std::size_t e = 0; e < n; e++) {
    const double f = std::sqrt(std::max(E.values[e], 0.0)) / (2 * PI);
    if (f < 15) continue;
    double dv = 0, mot = 0;
    for (std::size_t r = 0; r < ns; r++) {
      const double x = E.vectors[e * n + r];
      dv += double(model.VOL[sel[r]]) * x;
      mot += x * x;
    }
    if (mot < 0.2) continue;   // mostly air
    const double comp = std::abs(dv) / std::sqrt(mot);
    if (!boom) boom = f;
    if (comp > best && f < 300) {
      best = comp;
      punch = f;
    }
  }
  return {boom, punch};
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
  // the GPU, once it opens
  int gpuState = 0;   // 0 opening (or not asked), 1 open, -1 none
  std::string gpuWhy;
#ifdef RESONANT_GPU
  std::unique_ptr<GpuEngine> gpu;
  std::unique_ptr<GpuVoices> gpuVoices;
#endif
  // the kick's tones, for the model they were found for (held: a new model at the same address is still new)
  std::map<std::string, std::pair<std::shared_ptr<const KickModel>, std::pair<std::optional<double>, std::optional<double>>>> tones;
};

/* ---------------------------------- the page ---------------------------------- */

API Page *pg_new(double rate, unsigned seed, int local) {
  Page *p = nullptr;
  guard([&] { p = new Page(rate, seed, local != 0, nullptr); });
  return p;
}
API void pg_free(Page *p) { delete p; }
API const char *pg_error() { return error.c_str(); }
/** The sound card's rate, once the page knows it. */
API void pg_rate(Page *p, double rate) { p->audio.setRate(rate); }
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

/* ---------------------------------- settings ---------------------------------- */

/** A piece's settings as JSON: the shared ones, its own over them, its mic. */
API const char *pg_settings(Page *p, const char *piece) {
  p->text.clear();
  guard([&] {
    std::map<std::string, Value> all;
    for (const auto &[k, v] : p->session.shared().own()) all[k] = v;
    for (const auto &[k, v] : p->session.settingsFor(piece).own()) all[k] = v;
    std::string o = "{";
    for (const auto &[k, v] : all) o += (o.size() > 1 ? "," : "") + jstr(k) + ":" + jvalue(v);
    const auto mic = p->session.micOf(piece);
    o += std::string(o.size() > 1 ? "," : "") + "\"mic\":[" + jnum(mic[0]) + "," + jnum(mic[1]) + "]}";
    p->text = o;
  });
  return p->text.c_str();
}
/** Store a piece's settings (a JSON object; mic [x, y], gridSize { cpu, gpu }), nothing applied yet. */
API int pg_put(Page *p, const char *piece, const char *json) {
  return guard([&] { p->session.put(piece, Json::parse(json)); });
}
/** Store shared settings (a JSON object of numbers and words). */
API int pg_put_shared(Page *p, const char *json) {
  return guard([&] {
    const Json values = Json::parse(json);   // (kept: a range over a temporary's member would outlive it)
    for (const auto &[k, v] : values.object()) {
      if (v.isNumber()) p->session.shared().set(k, v.number());
      else if (v.isString()) p->session.shared().set(k, v.string());
      else if (v.isBool()) p->session.shared().set(k, v.boolean() ? 1.0 : 0.0);
    }
  });
}

/* ---------------------------------- a voice's controls ---------------------------------- */

namespace {
template <class F>
int withVoice(Page *p, const char *piece, F &&f) {
  return guard([&] {
    Voice *v = p->session.voice(piece);
    if (v && !v->busy) f(*v);
  });
}
}  // namespace
/** Controls changed (new parameters), a setter by name (setBeater, setKickMic, setStrings, setAmp), the mic moved. */
API int pg_update(Page *p, const char *piece) { return withVoice(p, piece, [](Voice &v) { v.update(); }); }
API int pg_call(Page *p, const char *piece, const char *name) { return withVoice(p, piece, [&](Voice &v) { v.call(name); }); }
API int pg_set_mic(Page *p, const char *piece) {
  return withVoice(p, piece, [&](Voice &v) { v.setMic(p->session.micOf(piece)); });
}
API int pg_clear(Page *p, const char *piece) { return withVoice(p, piece, [](Voice &v) { v.clear(); }); }

/**
 * What the page shows of a voice, as JSON: { id, cfg, backend, busy, G, R, NN, cells, maxG, fs, K, P, engine, asleep,
 * modes, load, gpuLoad, timings (a GPU voice's batches timed), string (the last played, -1), tones? { boom, punch } (a drum) }.
 */
API const char *pg_info(Page *p, const char *piece) {
  p->text = "null";
  guard([&] {
    Voice *v = p->session.voice(piece);
    if (!v) return;
    const Grid &g = v->grid();
    std::string P = "[";
    for (const double x : v->controlParams()) P += (P.size() > 1 ? "," : "") + jnum(x);
    P += "]";
    std::string tones;
    if (const auto m = v->drumModel()) {
      auto &t = p->tones[v->id];
      if (t.first != m) t = {m, kickTones(*m)};
      const auto [boom, punch] = t.second;
      tones = ",\"tones\":{\"boom\":" + (boom ? jnum(*boom) : "null") + ",\"punch\":" + (punch ? jnum(*punch) : "null") + "}";
    }
    p->text = "{\"id\":" + jstr(v->id) + ",\"cfg\":" + std::to_string(v->cfg) + ",\"backend\":" + jstr(v->backend) +
              ",\"busy\":" + (v->busy ? "true" : "false") + ",\"G\":" + std::to_string(g.G) + ",\"R\":" + jnum(g.R) +
              ",\"NN\":" + std::to_string(g.NN) + ",\"cells\":" + std::to_string(g.ix.size()) + ",\"maxG\":" + std::to_string(v->maxGrid()) +
              ",\"fs\":" + jnum(v->fs()) + ",\"K\":" + std::to_string(v->steps()) + ",\"P\":" + P + ",\"engine\":" + jstr(v->view.engine) +
              ",\"asleep\":" + (v->view.asleep ? "true" : "false") + ",\"modes\":" + std::to_string(v->view.modes) +
              ",\"load\":" + jnum(v->view.load) + ",\"gpuLoad\":" + jnum(v->view.gpuLoad) + ",\"timings\":" + std::to_string(v->view.timings) + ",\"string\":" + std::to_string(v->lastString()) + tones + "}";
  });
  return p->text.c_str();
}
/* the voice's grid: inside (NN bytes), ix (cells: uint32), tex (NN RGBA) */
API const std::uint8_t *pg_grid_inside(Page *p, const char *piece) { return p->session.voice(piece)->grid().inside.data(); }
API const std::uint32_t *pg_grid_ix(Page *p, const char *piece) { return p->session.voice(piece)->grid().ix.data(); }
API const std::uint8_t *pg_grid_tex(Page *p, const char *piece) { return p->session.voice(piece)->grid().tex.data(); }
/** A new picture since the last ask (1: read pg_surface_*; it is then not new). */
API int pg_fresh(Page *p, const char *piece) {
  Voice *v = p->session.voice(piece);
  if (!v || !v->view.fresh) return 0;
  v->view.fresh = false;
  return 1;
}
/* the strings: how many, each one's fret and 48-point shape */
API unsigned pg_strings(Page *p, const char *piece) {
  Voice *v = p->session.voice(piece);
  return v ? unsigned(v->view.strings.size()) : 0;
}
API int pg_string_fret(Page *p, const char *piece, unsigned s) { return p->session.voice(piece)->view.strings[s].fret; }
API const float *pg_string_y(Page *p, const char *piece, unsigned s) { return p->session.voice(piece)->view.strings[s].y.data(); }

/* ---------------------------------- the GPU ---------------------------------- */

/** Open the GPU (its voices are made once it has): pg_gpu_state 1 open, -1 none (pg_gpu_name says why), 0 not yet. */
API void pg_gpu_open(Page *p) {
#ifdef RESONANT_GPU
  GpuEngine::create([p](std::unique_ptr<GpuEngine> g, std::string why) {
    p->gpu = std::move(g);
    p->gpuWhy = why;
    if (!p->gpu) { p->gpuState = -1; return; }
    p->gpuVoices = std::make_unique<GpuVoices>(*p->gpu);
    p->session.setGpu(p->gpuVoices.get());
    p->gpuState = 1;
  });
#else
  p->gpuState = -1;
  p->gpuWhy = "built without the GPU";
#endif
}
API int pg_gpu_state(Page *p) { return p->gpuState; }
API const char *pg_gpu_name(Page *p) {
#ifdef RESONANT_GPU
  p->text = p->gpu ? p->gpu->name : p->gpuWhy;
#else
  p->text = p->gpuWhy;
#endif
  return p->text.c_str();
}
API int pg_gpu_software(Page *p) {
#ifdef RESONANT_GPU
  return p->gpu && p->gpu->software;
#else
  (void)p;
  return 0;
#endif
}
/** The GPU's errors and losses so far (the first, or ""). */
API const char *pg_gpu_error(Page *p) {
  p->text.clear();
#ifdef RESONANT_GPU
  if (p->gpu && !p->gpu->errors().empty()) p->text = p->gpu->errors().front();
#endif
  return p->text.c_str();
}
/** The largest grid the GPU holds for an instrument (0: no GPU). */
API unsigned pg_gpu_max_grid(Page *p, const char *inst) {
#ifdef RESONANT_GPU
  const Spec *s = spec(inst);
  return p->gpu && s ? p->gpu->maxGrid(*s) : 0;
#else
  (void)p;
  (void)inst;
  return 0;
#endif
}
/** Every GPU voice's next batch, keeping ahead seconds of the audio clock (running: the sound has started). */
API int pg_tick(Page *p, int running, double now, double rate, double ahead, unsigned maxBatch) {
  return guard([&] { p->session.tick(Clock{running != 0, now, rate, ahead, maxBatch}); });
}

/* ---------------------------------- offline ---------------------------------- */

// A score rendered as fast as it goes (docs/headless.md; bin/render.js), on the CPU and, once pg_gpu_open has opened
// it, the page's GPU: pg_off_new, then while pg_off_advance is 1: while pg_gpu_reading, let the event loop run, then
// pg_off_again (0: done); then pg_off_mix. Then pg_off_finish and read the result. -1 from any: pg_error says why.
namespace {
struct OffRender {
  // with its CPU voices elsewhere (pg_off_split): what went to them, and where the mix was when it went (before
  // off: its session, ending, drops its voices)
  struct Away {
    std::string id;
    double at;   // the sample
    Bytes b;
  };
  SplitAudio *split = nullptr;
  std::vector<Away> away;
  Json score;
  std::unique_ptr<Offline> off;
  Offline::Result r;
  std::vector<std::string> stems;
};
}  // namespace
/**
 * The same with every CPU voice simulating elsewhere (bin/render.js --threads: Node's worker threads, docs/native.md
 * step 10): what is sent to them waits in pg_off_away_*, each with the sample the mix was at; what they make comes
 * back with pg_off_feed, ahead of each pg_off_mix. pg_off_skip in place of pg_off_mix passes a chunk without a
 * sound: run so, it gives a whole score's bytes for the voices first (a second, the same, then mixes).
 */
API OffRender *pg_off_split(const char *score, double rate, unsigned seed, int stems) {
  auto *o = new OffRender();
  const bool ok = guard([&] {
    o->score = Json::parse(score);
    o->off = std::make_unique<Offline>(rate, seed, nullptr, [o](Mixer &m) {
      auto a = std::make_unique<SplitAudio>(m, [o, &m](const std::string &id, Bytes b) {
        o->away.push_back({id, std::round(m.now() * m.rate()), std::move(b)});
      });
      o->split = a.get();
      return a;
    });
    o->off->start(o->score, stems != 0);
  });
  if (!ok) { delete o; return nullptr; }
  return o;
}
API int pg_off_skip(OffRender *o) { return guard([&] { o->off->skip(); }) ? 1 : -1; }
API double pg_off_total(OffRender *o) { return double(o->off->total()); }
API double pg_off_sample(OffRender *o) { return double(o->off->sample()); }
API unsigned pg_off_away_count(OffRender *o) { return unsigned(o->away.size()); }
API const char *pg_off_away_id(OffRender *o, unsigned i) { return o->away[i].id.c_str(); }
API double pg_off_away_at(OffRender *o, unsigned i) { return o->away[i].at; }
API const std::uint8_t *pg_off_away_ptr(OffRender *o, unsigned i) { return o->away[i].b.data(); }
API unsigned pg_off_away_len(OffRender *o, unsigned i) { return unsigned(o->away[i].b.size()); }
API void pg_off_away_clear(OffRender *o) { o->away.clear(); }
/** n samples more of the voice id (UTF-8, ni bytes) elsewhere. 0: no such voice. */
API int pg_off_feed(OffRender *o, const char *id, std::size_t ni, const float *s, unsigned n) {
  return o->split && o->split->feed(std::string(id, ni), s, n) ? 1 : 0;
}
API OffRender *pg_off_new(Page *p, const char *score, double rate, unsigned seed, int stems) {
  auto *o = new OffRender();
  const bool ok = guard([&] {
    o->score = Json::parse(score);
    GpuHost *gpu = nullptr;
#ifdef RESONANT_GPU
    gpu = p->gpuVoices.get();
#else
    (void)p;
#endif
    o->off = std::make_unique<Offline>(rate, seed, gpu);
    o->off->start(o->score, stems != 0);
  });
  if (!ok) { delete o; return nullptr; }
  return o;
}
API int pg_off_advance(OffRender *o) { int more = 0; return guard([&] { more = o->off->advance(); }) ? more : -1; }
API int pg_off_again(OffRender *o) { int more = 0; return guard([&] { more = o->off->again(); }) ? more : -1; }
API int pg_off_mix(OffRender *o) { return guard([&] { o->off->mix(); }) ? 1 : -1; }
API int pg_off_finish(OffRender *o) {
  return guard([&] {
    o->r = o->off->finish();
    for (const auto &[name, x] : o->r.stems) o->stems.push_back(name);
  }) ? 1 : -1;
}
API unsigned pg_off_length(OffRender *o) { return unsigned(o->r.left.size()); }
API const float *pg_off_left(OffRender *o) { return o->r.left.data(); }
API const float *pg_off_right(OffRender *o) { return o->r.right.data(); }
API unsigned pg_off_stems(OffRender *o) { return unsigned(o->stems.size()); }
API const char *pg_off_stem_name(OffRender *o, unsigned i) { return o->stems[i].c_str(); }
API const float *pg_off_stem(OffRender *o, unsigned i) { return o->r.stems.at(o->stems[i]).data(); }
API unsigned pg_off_unders(OffRender *o) { return o->r.unders; }
API void pg_off_free(OffRender *o) { delete o; }
/** GPU batches being read back (0 without a GPU). */
API unsigned pg_gpu_reading(Page *p) {
#ifdef RESONANT_GPU
  return p->gpuVoices ? unsigned(p->gpuVoices->reading()) : 0;
#else
  (void)p;
  return 0;
#endif
}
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
