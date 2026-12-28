// The engine as the page's threads load it (docs/native.md, step 4): engine.wasm, standalone (no Emscripten glue: the
// audio worklet has little of what that wants), CPU only. One module, two uses:
//   the audio worklet  the mix (en_mix_*): the session's bytes in, the sound out, reports and dropouts back as bytes;
//                      a voice simulating in a thread of the pool plays here through a port voice (en_port_*);
//   a voice thread     one simulating voice per slot (en_sim_*), its samples sent ahead to its port voice.
// Bytes cross as the JavaScript reads them out of memory: en_out_* is what the last calls had to say.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "resonant/grid.hpp"
#include "resonant/session.hpp"
#include "resonant/sim.hpp"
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

std::span<const std::uint8_t> bytes(const std::uint8_t *p, std::size_t n) { return {p, n}; }

/**
 * A port voice: samples a voice thread made, already at the output rate, played as they come. After each block the worklet tells the thread how far playback got (played) and whether it ran dry.
 */
class PortRing : public Source {
 public:
  static constexpr unsigned RING = 32768;
  /** side: a wide voice's other channel (Source::wide), or none. */
  void samples(const float *s, const float *side, unsigned n) {
    fed = true;
    if (side && side_.empty()) side_.assign(RING, 0.0f);
    for (unsigned i = 0; i < n; i++) {
      ring_[w_] = s[i];
      if (!side_.empty()) side_[w_] = side ? side[i] : 0;
      w_ = (w_ + 1) & (RING - 1);
    }
    n_ = std::min(RING, n_ + n);
  }
  void mixInto(float *mix, unsigned L) override {
    under = fed && n_ < L;
    const unsigned m = std::min(L, n_);
    block_.assign(side_.empty() ? 0 : L, 0.0f);
    for (unsigned i = 0; i < m; i++) {
      mix[i] = float(double(mix[i]) + ring_[r_]);
      if (!side_.empty()) block_[i] = side_[r_];
      r_ = (r_ + 1) & (RING - 1);
    }
    n_ -= m;
    played += m;
  }
  bool wide() const override { return !side_.empty(); }
  void sideInto(float *mix, unsigned L) override {
    for (unsigned i = 0; i < std::min<std::size_t>(L, block_.size()); i++) mix[i] += block_[i];
  }
  bool fed = false, under = false;
  double played = 0;

 private:
  std::vector<float> ring_ = std::vector<float>(RING), side_, block_;
  unsigned w_ = 0, r_ = 0, n_ = 0;
};

struct Mix {
  explicit Mix(double rate) : mixer(rate, [this] { return now; }), end(mixer, [](Bytes b) { outbox.push_back(std::move(b)); }) {}
  double now = 0;
  Mixer mixer;
  MixEnd end;
  std::vector<float> out;
  std::map<std::string, double> peaks;   // each voice's loudest sample since the last ask (for tests)
  std::string text;
};

/** One voice simulating in a voice thread: its sim, and where the thread says the next sample it makes will play. */
struct Slot {
  double rate, now = 0, load = 0;
  std::unique_ptr<Mixer> mixer;   // a mix of one: the sim, at unit gain and centre, without the bus
  Source *sim = nullptr;
  std::vector<float> block;
};

}  // namespace

/* ---------------------------------- memory ---------------------------------- */

API void *en_alloc(std::size_t n) { return std::malloc(n); }
API void en_free(void *p) { std::free(p); }
API unsigned en_out_count() { return unsigned(outbox.size()); }
API const std::uint8_t *en_out_ptr(unsigned i) { return outbox[i].data(); }
API unsigned en_out_len(unsigned i) { return unsigned(outbox[i].size()); }
API void en_out_clear() { outbox.clear(); }
API const char *en_error() { return error.c_str(); }

/* ---------------------------------- the mix ---------------------------------- */

API Mix *en_mix_new(double rate) {
  Mix *m = nullptr;
  guard([&] { m = new Mix(rate); });
  return m;
}
/** The audio time (s) of the next sample out. */
API void en_mix_now(Mix *m, double t) { m->now = t; }
/** A message from the session (wire.hpp ToMix). 0: it failed (en_error). */
API int en_mix_receive(Mix *m, const std::uint8_t *p, std::size_t n) {
  return guard([&] { m->end.receive(bytes(p, n)); });
}
/** The next L samples: left then right (2 L floats), valid until the next call; null if it failed. */
API const float *en_mix_render(Mix *m, unsigned L) {
  bool ok = guard([&] {
    const auto [l, r] = m->mixer.render(L);
    m->out.assign(l, l + L);
    m->out.insert(m->out.end(), r, r + L);
  });
  return ok ? m->out.data() : nullptr;
}
/** Each voice's loudest sample since the last ask, as JSON ({ id: peak }); starts keeping them at the first ask. */
API const char *en_mix_peaks(Mix *m) {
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

/* a voice thread's player: id (UTF-8, n bytes) */
API void en_port_add(Mix *m, const char *id, std::size_t n) { m->mixer.add(std::string(id, n), std::make_unique<PortRing>()); }
/** k samples; wide: then k of its other channel. */
API int en_port_samples(Mix *m, const char *id, std::size_t n, const float *s, unsigned k, int wide) {
  auto *p = dynamic_cast<PortRing *>(m->mixer.source(std::string(id, n)));
  if (!p) return 0;
  p->samples(s, wide ? s + k : nullptr, k);
  return 1;
}
API void en_port_idle(Mix *m, const char *id, std::size_t n) {
  if (auto *p = dynamic_cast<PortRing *>(m->mixer.source(std::string(id, n)))) p->fed = false;
}
/** Samples played so far (-1: no such port); under: whether the last block ran dry. */
API double en_port_played(Mix *m, const char *id, std::size_t n, int *under) {
  auto *p = dynamic_cast<PortRing *>(m->mixer.source(std::string(id, n)));
  if (!p) return -1;
  *under = p->under ? 1 : 0;
  return p->played;
}

/* -------------------------------- a voice thread -------------------------------- */

API Slot *en_sim_new(double rate) {
  auto *s = new Slot();
  s->rate = rate;
  s->mixer = std::make_unique<Mixer>(rate, [s] { return s->now; });
  s->mixer->onReport = [s](const std::string &id, const Report &r) {
    s->load = r.load;
    outbox.push_back(encode(FromMix{FromReport{id, r}}));
  };
  return s;
}
API void en_sim_free(Slot *s) { delete s; }
/** What its last report said it uses of the thread (simulating time over audio time). */
API double en_sim_load(Slot *s) { return s->load; }
/** Where the next sample made plays (audio time, s). */
API void en_sim_now(Slot *s, double t) { s->now = t; }
/** The session's message for this voice (ToMix bytes: its setup, a message to it). 0: it failed (en_error). */
API int en_sim_receive(Slot *s, const std::uint8_t *p, std::size_t n) {
  return guard([&] {
    const ToMix m = decodeToMix(bytes(p, n));
    if (const auto *v = std::get_if<MixVoice>(&m)) {
      if (std::holds_alternative<RingSetup>(v->d)) throw std::invalid_argument("a voice thread simulates; a ring plays in the mix");
      s->mixer->voice(v->id, v->d);
      s->sim = s->mixer->source(v->id);
    } else if (const auto *t = std::get_if<MixTo>(&m)) {
      s->mixer->to(t->id, t->m);
    }
  });
}
/** Whether its voice has two channels (Source::wide). */
API int en_sim_wide(Slot *s) { return s->sim && s->sim->wide(); }
/** The next n blocks of 128 samples, at the output rate (n * 128 floats; a wide voice's, then as many of its other channel),
 * valid until the next call. */
API const float *en_sim_make(Slot *s, unsigned n) {
  const bool wide = en_sim_wide(s);
  s->block.assign(std::size_t(n) * (wide ? 256 : 128), 0.0f);
  bool ok = guard([&] {
    if (!s->sim) return;
    // (the time stays where the thread put it, as voice-worker.js's slot computes it once a batch)
    for (unsigned i = 0; i < n; i++) {
      s->sim->mixInto(s->block.data() + std::size_t(i) * 128, 128);
      if (wide) s->sim->sideInto(s->block.data() + std::size_t(n + i) * 128, 128);
    }
  });
  return ok ? s->block.data() : nullptr;
}
/** Asleep with nothing queued: nothing to send (still a block now and then, so it reports). */
API int en_sim_idle(Slot *s) {
  const auto *sim = dynamic_cast<const Sim *>(s->sim);
  return sim && sim->asleep() && sim->queued() == 0;
}
