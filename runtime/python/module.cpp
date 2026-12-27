// The engine for Python (docs/native.md, step 7): resonant._resonant, under python/resonant/__init__.py's Session.
// A score goes in as JSON (docs/headless.md); the mix, the stems and the pieces' pictures come out as NumPy arrays.
// The GIL is released while it renders.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "resonant/instruments.hpp"
#include "resonant/json.hpp"
#include "resonant/midi.hpp"
#include "resonant/notation.hpp"
#include "resonant/physics.hpp"
#include "resonant/score.hpp"
#include "resonant/session.hpp"
#include "resonant/wav.hpp"
#ifdef RESONANT_GPU
#include "resonant/gpu.hpp"
#include "resonant/gpu_voices.hpp"
#endif

namespace nb = nanobind;
using namespace resonant;

namespace {

using Array = nb::ndarray<nb::numpy, float>;

// a NumPy array that owns the vector it views
Array array(std::vector<float> &&x, std::vector<std::size_t> shape) {
  auto *v = new std::vector<float>(std::move(x));
  nb::capsule owner(v, [](void *p) noexcept { delete static_cast<std::vector<float> *>(p); });
  return Array(v->data(), shape.size(), shape.data(), owner);
}

nb::object value(const Value &v) {
  if (const double *d = std::get_if<double>(&v)) return nb::float_(*d);
  return nb::str(std::get<std::string>(v).c_str());
}

nb::dict snapshot(Offline::Snapshot &&s) {
  nb::dict d;
  View &v = s.view;
  d["t"] = s.t;
  d["piece"] = s.piece;
  d["backend"] = s.backend;
  d["engine"] = v.engine;
  d["asleep"] = v.asleep;
  d["modes"] = v.modes;
  d["load"] = v.load;
  const std::size_t G = s.G;
  const bool field = G && v.u.size() == G * G && v.e.size() == G * G;
  d["u"] = field ? nb::object(nb::cast(array(std::move(v.u), {G, G}))) : nb::none();
  d["e"] = field ? nb::object(nb::cast(array(std::move(v.e), {G, G}))) : nb::none();
  nb::list strings;
  for (Report::String &st : v.strings) {
    const std::size_t n = st.y.size();
    strings.append(nb::make_tuple(st.fret, array(std::move(st.y), {n})));
  }
  d["strings"] = strings;
  d["beater"] = v.beater ? nb::object(nb::make_tuple(v.beater->first, v.beater->second)) : nb::none();
  return d;
}

nb::object vec(std::vector<float> &&x) {
  if (x.empty()) return nb::none();
  const std::size_t n = x.size();
  return nb::cast(array(std::move(x), {n}));
}

nb::dict inspected(Offline::Inspected &&in) {
  Inspection &s = in.state;
  nb::dict d;
  d["piece"] = in.piece;
  d["t"] = s.t;
  d["taken"] = s.taken;
  d["sample"] = s.sample;
  d["fs"] = s.fs;
  d["engine"] = s.engine;
  const std::size_t G = s.G;
  const auto grid = [&](std::vector<float> &v) {
    return G && v.size() == G * G ? nb::object(nb::cast(array(std::move(v), {G, G}))) : nb::none();
  };
  d["u"] = grid(s.u);
  d["up"] = grid(s.up);
  d["e"] = grid(s.e);
  nb::dict arrays;
  for (auto &[k, v] : s.arrays) arrays[k.c_str()] = vec(std::move(v));
  d["arrays"] = arrays;
  nb::dict values;
  for (auto &[k, v] : s.values) values[k.c_str()] = v;
  d["values"] = values;
  nb::list strings;
  for (auto &y : s.strings) strings.append(vec(std::move(y)));
  d["strings"] = strings;
  return d;
}

// what a render or a step made, for Python: {mix: (2, n), stems: {piece: (n,)}, snapshots, inspections, unders}
nb::dict result(Offline::Result &&r) {
  nb::dict out;
  const std::size_t n = r.left.size();
  std::vector<float> mix(2 * n);
  std::copy(r.left.begin(), r.left.end(), mix.begin());
  std::copy(r.right.begin(), r.right.end(), mix.begin() + std::ptrdiff_t(n));
  out["mix"] = array(std::move(mix), {2, n});
  nb::dict st;
  for (auto &[p, x] : r.stems) {
    const std::size_t m = x.size();
    st[p.c_str()] = array(std::move(x), {m});
  }
  out["stems"] = st;
  nb::list snaps;
  for (Offline::Snapshot &s : r.snapshots) snaps.append(snapshot(std::move(s)));
  out["snapshots"] = snaps;
  nb::list ins;
  for (Offline::Inspected &s : r.inspections) ins.append(inspected(std::move(s)));
  out["inspections"] = ins;
  out["unders"] = r.unders;
  return out;
}

#ifdef RESONANT_GPU
// The process's one GPU engine, opened at the first GPU render and kept: Dawn crashes compiling a shader on an
// engine opened after another was closed (D3D12), and opening one costs most of a second. Never closed (at exit
// Dawn may already be unloaded). One render on it at a time: the lock.
struct SharedGpu {
  std::mutex lock;
  GpuEngine *gpu = nullptr;
  bool tried = false;
};
SharedGpu &sharedGpu() {
  static SharedGpu *s = new SharedGpu();
  return *s;
}
#endif

nb::dict render(const std::string &text, double rate, std::uint32_t seed, unsigned threads, bool stems, std::vector<double> times,
                std::vector<std::string> watch, std::vector<double> inspectTimes, std::vector<std::string> inspectPieces) {
  Json score = Json::parse(text);
  score = expandScore(score);
  Offline::Result r;
  unsigned used = 1;
  {
    nb::gil_scoped_release free;
    GpuHost *host = nullptr;
#ifdef RESONANT_GPU
    std::unique_lock<std::mutex> held;
    std::unique_ptr<GpuVoices> voices;
    if (score.str("backend") == "gpu") {
      SharedGpu &s = sharedGpu();
      held = std::unique_lock<std::mutex>(s.lock);
      if (!s.tried) {   // natively the engine opens at once (no adapter: no GPU)
        s.tried = true;
        GpuEngine::create([&](std::unique_ptr<GpuEngine> g, std::string) { s.gpu = g.release(); });
      }
      if (s.gpu) {
        voices = std::make_unique<GpuVoices>(*s.gpu);
        host = voices.get();
      }
    }
#endif
    if (score.str("backend") == "gpu" && !host) throw std::runtime_error("no GPU: this build or this machine has none");
    Offline off(rate, seed, host);
    off.threads(threads);
    used = off.threads();
    off.observe(std::move(times), std::move(watch));
    if (!inspectTimes.empty()) off.inspect(std::move(inspectTimes), std::move(inspectPieces));
    r = off.render(score, stems);
  }
  const double played = r.rate;
  nb::dict out = result(std::move(r));
  out["rate"] = played;
  out["threads"] = used;
  return out;
}

// A render stepped from Python (docs/native.md, step 10): an Offline opened on a score, rendered a stretch at a
// time, with events put in between. On the GPU it holds the process's engine while open.
class Run {
 public:
  Run(const std::string &text, double rate, std::uint32_t seed, unsigned threads, bool stems) {
    Json score = Json::parse(text);
    score = expandScore(score);
    nb::gil_scoped_release free;
    GpuHost *host = nullptr;
#ifdef RESONANT_GPU
    if (score.str("backend") == "gpu") {
      SharedGpu &s = sharedGpu();
      held_ = std::unique_lock<std::mutex>(s.lock, std::try_to_lock);
      if (!held_) throw std::runtime_error("the GPU is in use by another open run: close it first");
      if (!s.tried) {
        s.tried = true;
        GpuEngine::create([&](std::unique_ptr<GpuEngine> g, std::string) { s.gpu = g.release(); });
      }
      if (s.gpu) {
        voices_ = std::make_unique<GpuVoices>(*s.gpu);
        host = voices_.get();
      }
    }
#endif
    if (score.str("backend") == "gpu" && !host) throw std::runtime_error("no GPU: this build or this machine has none");
    off_ = std::make_unique<Offline>(rate, seed, host);
    off_->threads(threads);
    off_->open(score, stems);
  }
  nb::dict step(std::size_t samples) {
    Offline::Result r;
    {
      nb::gil_scoped_release free;
      r = off().step(samples);
    }
    return result(std::move(r));
  }
  void inspect(std::vector<double> times, std::vector<std::string> pieces) { off().inspectMore(std::move(times), std::move(pieces)); }
  void add(const std::string &event) {
    Json e = Json::parse(event);
    checkEvent(e);
    off().add(std::move(e));
  }
  nb::object look(const std::string &piece) {
    auto s = off().look(piece);
    return s ? nb::object(snapshot(std::move(*s))) : nb::none();
  }
  void observe(std::vector<double> times, std::vector<std::string> pieces) { off().observeMore(std::move(times), std::move(pieces)); }
  double now() { return off().now(); }
  double horizon() { return off().horizon(); }
  unsigned threads() { return off().threads(); }
  void close() {
    off_.reset();
#ifdef RESONANT_GPU
    voices_.reset();
    if (held_) held_.unlock();
#endif
  }

 private:
  Offline &off() {
    if (!off_) throw std::runtime_error("this run is closed");
    return *off_;
  }
#ifdef RESONANT_GPU
  std::unique_lock<std::mutex> held_;
  std::unique_ptr<GpuVoices> voices_;
#endif
  std::unique_ptr<Offline> off_;
};

using Channel = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// a WAV file's bytes (resonant/wav.hpp, as resonant-render writes them): float32 channels, each as long
nb::bytes wav(const std::vector<Channel> &channels, std::uint32_t rate, unsigned bits) {
  std::vector<std::vector<float>> ch;
  for (const Channel &c : channels) ch.emplace_back(c.data(), c.data() + c.shape(0));
  std::vector<const std::vector<float> *> p;
  for (const auto &c : ch) p.push_back(&c);
  const std::vector<std::uint8_t> b = wavBytes(p, rate, bits);
  return nb::bytes(reinterpret_cast<const char *>(b.data()), b.size());
}

}  // namespace

NB_MODULE(_resonant, m) {
#ifdef RESONANT_X86_64_V3
  __builtin_cpu_init();
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("bmi2"))
    throw nb::import_error("resonant needs a CPU with AVX2 and FMA (x86-64-v3: Intel from 2013, AMD from 2015)");
#endif
  m.doc() = "The resonant engine (docs/native.md, step 7): use resonant.Session.";
  m.def("render", &render, nb::arg("score"), nb::arg("rate"), nb::arg("seed"), nb::arg("threads"), nb::arg("stems"),
        nb::arg("times"), nb::arg("pieces"), nb::arg("inspect_times"), nb::arg("inspect_pieces"),
        "Render a score (JSON text, docs/headless.md): {mix: (2, n) float32, stems: {piece: (n,)}, snapshots and "
        "inspections at the times asked for, rate, unders, threads}.");
  nb::class_<Run>(m, "Run", "A render stepped a stretch at a time: use resonant.Session.start().")
      .def(nb::init<const std::string &, double, std::uint32_t, unsigned, bool>(), nb::arg("score"), nb::arg("rate"),
           nb::arg("seed"), nb::arg("threads"), nb::arg("stems"))
      .def("step", &Run::step, nb::arg("samples"), "The next samples (whole blocks of 128): {mix, stems, snapshots, unders}.")
      .def("add", &Run::add, nb::arg("event"), "An event (JSON text) at its t, not before now (none: now).")
      .def("look", &Run::look, nb::arg("piece"), "A piece's picture now, or None.")
      .def("observe", &Run::observe, nb::arg("times"), nb::arg("pieces"))
      .def("inspect", &Run::inspect, nb::arg("times"), nb::arg("pieces"))
      .def_prop_ro("now", &Run::now)
      .def_prop_ro("horizon", &Run::horizon)
      .def_prop_ro("threads", &Run::threads)
      .def("close", &Run::close);
  m.def("pieces", [] {
    nb::list out;
    for (const Piece &p : pieces()) {
      nb::dict d;
      d["id"] = p.id;
      d["instrument"] = p.inst;
      d["name"] = p.name;
      d["gain"] = p.gain;
      nb::dict preset;
      for (const auto &[k, v] : p.preset) preset[k.c_str()] = value(v);
      d["preset"] = preset;
      nb::dict spots;
      for (const auto &[k, at] : p.spots) spots[k.c_str()] = nb::make_tuple(at[0], at[1]);
      d["spots"] = spots;
      const InstrumentDef &def = *instrument(p.inst);
      d["strings"] = def.kind == "strings" ? stringsDef(def.id).open : std::vector<int>{};
      out.append(d);
    }
    return out;
  }, "The kit's pieces: [{id, instrument, name, gain, preset, spots, strings}] (gain: its level in the mix; preset: where its\ncontrols differ from the instrument's defaults; spots: its named places; strings: their open pitches, MIDI notes).");
  m.def("instruments", [] {
    nb::list out;
    for (const InstrumentDef &i : instruments()) {
      nb::dict d;
      d["id"] = i.id;
      d["name"] = i.name;
      d["kind"] = i.kind;
      d["gestures"] = i.gestures;
      nb::list controls;
      for (const ControlDef &c : i.controls) {
        nb::dict cd;
        cd["id"] = c.id;
        cd["kind"] = c.kind;
        cd["default"] = c.def ? value(*c.def) : nb::none();
        cd["min"] = c.min;
        cd["max"] = c.max;
        nb::list opts;
        for (const Value &o : c.options) opts.append(value(o));
        cd["options"] = opts;
        nb::list names;
        for (const std::string &l : c.optionLabels) names.append(l);
        cd["option_labels"] = names;
        cd["label"] = c.label;
        cd["ends"] = nb::make_tuple(c.lo, c.hi);
        cd["about"] = c.about;
        controls.append(cd);
      }
      d["controls"] = controls;
      out.append(d);
    }
    return out;
  }, "The instruments: [{id, name, kind, gestures, controls: [{id, kind, default, min, max, options, option_labels,\n"
     "label, ends, about}]}]. ends: what a slider's two ends sound like (a hold: its button's text second); about:\n"
     "what the control does, with real units where there are any.");
  m.def("wav_bytes", &wav, nb::arg("channels"), nb::arg("rate"), nb::arg("bits") = 32,
        "A WAV file's bytes: float32 channels (1-d, each as long), bits 32 (float), 24 or 16 (PCM).");
  m.def("midi_score", [](nb::bytes b) {
    const std::span<const std::uint8_t> bytes(reinterpret_cast<const std::uint8_t *>(b.c_str()), b.size());
    unsigned leftOut = 0;
    Json bars;
    const std::string score = midiScore(bytes, &leftOut, &bars).dump();
    return nb::make_tuple(score, leftOut, bars.dump());
  }, nb::arg("data"), "A MIDI file's bytes as (a score, JSON text, docs/headless.md, as the page plays live MIDI; how "
                      "many of its notes nothing in the kit plays; its bars, JSON text: [{t, beats, unit}] and a last {t}, or null).");
  m.def("notation_score", [](const std::string &text) { return notationScore(text).dump(); }, nb::arg("text"),
        "A text in the music notation (docs/notation.md) as a score, JSON text.");
  m.def("standard_notation", [](const std::string &text) { return standardNotation(text); }, nb::arg("text"), "The same music in the notation's one standard spelling.");
  m.def("write_notation", [](const std::string &score, const std::string &bars) {
    const Written w = writeNotation(Json::parse(score), Json::parse(bars));
    nb::dict left;
    for (const auto &[what, n] : w.leftOut) left[what.c_str()] = n;
    return nb::make_tuple(w.text, left, w.cost, w.off);
  }, nb::arg("score"), nb::arg("bars"), "A score's events in bars ({start, end, bars: [{beats, unit, tempo}]}, both JSON text): the notation, what it leaves "
                                       "out, how unlikely the times are in these bars (nats), and how far off the steps they are (ms).");
  m.def("pattern_events", [](const std::string &patterns, double tempo, double feel, std::uint32_t seed, double start) {
    const Json bpm(tempo), loose(feel);
    PatternEvents p = patternEvents(Json::parse(patterns), &bpm, &loose, seed, start);
    return nb::make_tuple(Json(std::move(p.events)).dump(), p.seconds);
  }, nb::arg("patterns"), nb::arg("tempo"), nb::arg("feel"), nb::arg("seed"), nb::arg("start"),
        "Patterns (JSON text) as (their events, JSON text, and when they end, s).");
  m.def("physics", [](const std::string &piece, const std::string &settings) {
    checkSettings(piece, Json::parse(settings));
    const InstrumentDef &def = *instrument(resonant::piece(piece)->inst);
    if (!hasPhysics(def)) throw std::invalid_argument(piece + " has no physics to give by value");
    Mixer audio(48000, [] { return 0.0; });
    Session s(audio);
    s.put(piece, Json::parse(settings));
    const std::vector<std::vector<double>> now = physicsNow(def, s.settingsFor(piece));
    nb::list out;
    for (std::size_t i = 0; i < now.size(); i++) {
      const PhysicsField &f = physicsFields(def)[i];
      const std::vector<double> &at = now[i];
      if (at.empty()) continue;
      nb::dict x;
      x["id"] = std::string(f.id);
      x["value"] = f.count == 1 ? nb::cast(at[0]) : nb::cast(at);
      x["unit"] = std::string(f.unit);
      x["min"] = f.min;
      x["max"] = f.max;
      x["about"] = std::string(f.about);
      out.append(x);
    }
    return out;
  }, nb::arg("piece"), nb::arg("settings"), "A piece's physical values with these settings (JSON text): [{id, value, unit, min, max, about}].");
  m.def("check_score", [](const std::string &s) { checkScore(Json::parse(s)); }, nb::arg("score"),
        "ValueError if a score (JSON text) has a mistake: what is wrong, and what would be right (resonant/score.hpp).");
  m.def("check_event", [](const std::string &e) { checkEvent(Json::parse(e)); }, nb::arg("event"), "The same for one event.");
  m.def("check_settings", [](const std::string &piece, const std::string &s) { checkSettings(piece, Json::parse(s)); },
        nb::arg("piece"), nb::arg("settings"), "The same for a piece's settings.");
#ifdef RESONANT_GPU
  m.attr("has_gpu") = true;
#else
  m.attr("has_gpu") = false;
#endif
}
