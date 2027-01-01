// The session: the kit's pieces, their settings and voices (resonant/session.hpp Session).
#include "resonant/session.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "resonant/drum.hpp"
#include "resonant/params.hpp"
#include "resonant/physics.hpp"
#include "voices.hpp"

namespace resonant {

double Seeded::operator()() {
  a_ += 0x6d2b79f5u;
  std::uint32_t t = (a_ ^ (a_ >> 15)) * (1u | a_);
  t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
  return double(t ^ (t >> 14)) / 4294967296.0;
}

Session::Session(Audio &audio, std::uint32_t seed, GpuHost *gpu)
    : audio_(audio), shared_(std::make_shared<Settings>()), gpu_(gpu), random_(seed) {
  // SHARED_DEFAULTS, with the offline renderer's backend (the CPU)
  shared_->set("backend", std::string("cpu"));
  shared_->set("simRate", 48000.0);
  shared_->set("vol", 0.6);
  shared_->set("room", 0.15);
  shared_->set("foot", 0.0);
  audio_.onReport = [this](const std::string &id, const Report &r) { onReport(id, r); };
}

Settings &Session::settingsFor(const std::string &piece) {
  auto &s = settings_[piece];
  if (!s) {
    const Piece *p = resonant::piece(piece);
    if (!p) throw std::invalid_argument("no piece " + piece + " in the kit");
    s = std::make_shared<Settings>(shared_);
    defaultsFor(*instrument(p->inst), *s);
    for (const auto &[k, v] : p->preset) s->set(k, v);
    s->set("level", 0.0);
    s->set("pan", p->pan);
    mic_[piece] = p->mic.value_or(std::array<double, 2>{0.3, 0});
  }
  return *s;
}
std::array<double, 2> &Session::micOf(const std::string &piece) {
  settingsFor(piece);
  return mic_[piece];
}

Voice *Session::voice(const std::string &piece) {
  for (auto &[p, v] : voices_)
    if (p == piece) return v.get();
  return nullptr;
}
std::vector<std::string> Session::pieces() const {
  std::vector<std::string> out;
  for (const auto &[p, v] : voices_) out.push_back(p);
  return out;
}

Voice *Session::build(const std::string &piece, std::optional<std::string> placed) {
  Settings &s = settingsFor(piece);
  // the offline renderer's placing: the GPU only when asked for (auto: the CPU);
  // the page places by its own Auto
  const bool onGpu = placed ? *placed == "gpu" : s.word("backend", "cpu") == "gpu";
  if (onGpu && !gpu_) throw std::invalid_argument(piece + ": the GPU engine was asked for, but there is no GPU");
  const Piece &k = *resonant::piece(piece);
  const InstrumentDef &def = *instrument(k.inst);
  const bool there = onGpu && !def.cpuOnly;   // (all but the grid instruments play on the CPU wherever the rest does)
  const std::string backend = there ? "gpu" : "cpu";
  Voice *v = voice(piece);
  // every build starts a new simulation: the gestures sent ahead that are not due yet are played again on it, in
  // their order, or they would never sound (the page's Auto rebuilds a voice at any time; a slow machine's strokes
  // and notes wait seconds). One whose start came before the build (a note's release) finds nothing to end; but
  // what is on the CPU rings on through it (StringSim::rebuild, DrumSim::rebuild, GridSim::rebuild).
  std::vector<Gesture> ahead = v ? v->takeAhead(audio_.now()) : std::vector<Gesture>{};
  if (!v || v->backend != backend) {
    if (v) v->drop();
    const std::string id = "v" + std::to_string(++vid_);
    std::unique_ptr<Voice> made = there ? gpu_->make(id, def, *this) : cpuVoice(id, def, *this);
    made->gain = k.gain;
    v = made.get();
    auto it = std::find_if(voices_.begin(), voices_.end(), [&](const auto &x) { return x.first == piece; });
    if (it != voices_.end()) it->second = std::move(made);   // in its place, as a Map keeps a key's
    else voices_.emplace_back(piece, std::move(made));
  }
  const bool built = v->configure(settings_.at(piece), mic_.at(piece));
  for (const Gesture &g : ahead) {   // superseded too: on what there is, for the next build to keep
    v->keepAhead(g, audio_.now());
    v->gesture(g);
  }
  return built ? v : nullptr;
}

std::vector<std::function<void()>> Session::drumsAhead(const std::vector<std::string> &pieces) {
  std::vector<std::function<void()>> jobs;
  for (const std::string &p : pieces) {
    const Settings &ui = settingsFor(p);
    const InstrumentDef &def = *instrument(resonant::piece(p)->inst);
    if (def.kind != "kick" || (ui.word("backend", "cpu") == "gpu" && !def.cpuOnly)) continue;
    jobs.push_back([P = drumAsked(def, ui, gridSizeOf(p), fine), fs = ui.num("simRate", NAN), &def] {
      const DrumMade d = drumMade(P.drum.P, fs, roundGrid(def.grid.G, def.grid.R), P.fmax);
      if (d.model->wires) DrumEngine().setModel(d.model);   // (its wires stilled: DrumEngine::settle)
    });
  }
  return jobs;
}

void Session::buildAll(const std::string &first) {
  const std::vector<std::string> ps = pieces();
  if (!first.empty()) build(first);
  for (const std::string &p : ps)
    if (p != first) build(p);
}

Voice *Session::voiceById(const std::string &id) {
  for (auto &[p, v] : voices_)
    if (v->id == id) return v.get();
  return nullptr;
}

void Session::onReport(const std::string &id, const Report &r) {
  if (Voice *v = voiceById(id)) v->onReport(r);
}

Voice *Session::voiceFor(const std::string &piece) {
  Voice *v = voice(piece);
  return v ? v : build(piece);
}

Voice *Session::perform(const std::string &piece, Gesture e) {
  Voice *v = voiceFor(piece);
  if (!v || v->busy) return nullptr;
  // the page sends a gesture ahead of its time (on a machine too slow for real time, seconds ahead): kept until
  // then, for a rebuild before it (build)
  v->keepAhead(e, audio_.now());
  v->gesture(e);
  return v;
}

Voice *Session::play(const std::string &piece, double vel, std::optional<double> at, std::optional<std::array<double, 2>> where, bool buzz) {
  Voice *v = voiceFor(piece);
  if (!v) return nullptr;
  const auto [x, y] = where ? *where : resonant::piece(piece)->at.value_or(std::array<double, 2>{0.3, 0.1});
  const double j = v->def.id == "kick" ? 0 : 0.04;   // a hand never lands twice in one place; a beater on its pedal does
  for (int n = 0; n < 20; n++) {
    const double ux = x + j * (rand() * 2 - 1), uy = y + j * (rand() * 2 - 1);
    if (v->insideAt({ux, uy})) {
      Gesture g;
      g.gesture = "strike";
      g.u = {ux, uy};
      g.vel = vel;
      g.buzz = buzz;
      g.at = at;
      return perform(piece, g);
    }
  }
  return nullptr;
}

void Session::put(const std::string &piece, const Json &values) { set(piece, values, std::nullopt, false); }
void Session::set(const std::string &piece, const Json &values, std::optional<double> at) { set(piece, values, at, true); }

void Session::set(const std::string &piece, const Json &values, std::optional<double> at, bool act) {
  Settings &s = settingsFor(piece);
  const InstrumentDef &def = *instrument(resonant::piece(piece)->inst);
  std::vector<std::string> needs;   // in order, each once (the JavaScript's Set)
  const auto need = [&](std::string n) {
    if (std::find(needs.begin(), needs.end(), n) == needs.end()) needs.push_back(std::move(n));
  };
  for (const auto &[key, value] : values.object()) {
    if (std::find(MASTER_SETTINGS.begin(), MASTER_SETTINGS.end(), key) != MASTER_SETTINGS.end()) {
      shared_->set(key, valueOf(value));
      if (act) postMaster();
      continue;
    }
    if (key == "simRate") {
      shared_->set(key, valueOf(value));
      need("all");
      continue;
    }
    if (key == "mic") mic_[piece] = {value.array().at(0).number(), value.array().at(1).number()};
    else if (key == "gridSize") {
      gridSize_[piece] = value.num("cpu") ? std::optional<unsigned>(unsigned(*value.num("cpu"))) : std::nullopt;
      gpuGridSize_[piece] = value.num("gpu") ? std::optional<unsigned>(unsigned(*value.num("gpu"))) : std::nullopt;
    }
    else if (key == "physics") {
      putPhysics(def, s, value);
      need(def.kind == "kick" ? "params" : "rebuild");   // (a drum's heads are retuned as they ring; the others are built again)
    } else s.set(key, valueOf(value));
    const ControlDef *c = nullptr;
    for (const ControlDef &x : def.controls)
      if (x.id == key) c = &x;
    if (key == "backend" || key == "mic" || key == "gridSize" || key == "shape") need(key == "mic" ? "mic" : "rebuild");
    else if (key == "level" || key == "pan") need("fader");
    else if (c) need(c->on == "rod" ? "rod:" + key : c->on);
  }
  if (!act) return;
  if (std::find(needs.begin(), needs.end(), "all") != needs.end()) return buildAll(piece);
  Voice *v = voice(piece);
  if (!v) return;   // applied when it is built
  if (std::find(needs.begin(), needs.end(), "rebuild") != needs.end()) {
    // where it runs stays (the page places by its own Auto), unless that is what changed
    build(piece, values.get("backend") ? std::nullopt : std::optional<std::string>(v->backend));
    return;
  }
  for (const std::string &n : needs) {
    if (v->busy) break;
    if (n == "params") v->update();
    else if (n == "mic") v->setMic(mic_.at(piece));
    else if (n == "fader") v->postMix();
    else if (n.starts_with("rod:")) {
      Gesture g;
      g.gesture = "pedal";
      g.value = s.num(n.substr(4), NAN);
      g.at = at;
      v->gesture(g);
    } else if (n != "next") {
      v->call(n);
    }
  }
}

void Session::tick(const Clock &clock) {
  if (gpu_) gpu_->beginFrame();
  for (auto &[p, v] : voices_) v->tick(clock);
  if (gpu_) gpu_->endFrame();
  // a page that comes round less often than a batch lasts (35 ms with a stick): the rest in batches after it, or it falls behind
  const auto behind = [](const auto &pv) { return pv.second->behind(); };
  for (int more = 0; gpu_ && more < 2 && std::any_of(voices_.begin(), voices_.end(), behind); more++) {
    gpu_->beginFrame();
    for (auto &pv : voices_) if (behind(pv)) pv.second->tick(clock);
    gpu_->endFrame();
  }
}

void Session::postMaster() {
  audio_.master(masterGain(shared_->num("vol", NAN)), shared_->num("room", NAN));
}

Session::~Session() {
  for (auto &[p, v] : voices_) v->drop();
}

void Session::drop(const std::string &piece) {
  for (auto it = voices_.begin(); it != voices_.end(); ++it)
    if (it->first == piece) {
      it->second->drop();
      voices_.erase(it);
      return;
    }
}

}  // namespace resonant
