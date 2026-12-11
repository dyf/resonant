#include "resonant/session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>

#include "resonant/geometry.hpp"
#include "resonant/kick.hpp"
#include "resonant/modes.hpp"
#include "resonant/coupling.hpp"
#include "resonant/params.hpp"
#include "resonant/pmath.hpp"
#include "voices.hpp"

namespace resonant {

namespace {
const Post IGNORE = [](const Report &) {};   // the voices' reports are for the page's drawing
inline double jsRound(double x) { return std::floor(x + 0.5); }
}  // namespace

/* ------------------------------- Seeded ------------------------------- */

double Seeded::operator()() {
  a_ += 0x6d2b79f5u;
  std::uint32_t t = (a_ ^ (a_ >> 15)) * (1u | a_);
  t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
  return double(t ^ (t >> 14)) / 4294967296.0;
}

double masterGain(double vol) { return 0.4 + 4 * pm::pow(vol, 2); }

/* -------------------------------- Mixer -------------------------------- */

std::pair<double, double> panGains(double gain, double pan) {
  const double a = ((pan + 1) * std::numbers::pi) / 4;
  return {gain * pm::cos(a) * std::numbers::sqrt2, gain * pm::sin(a) * std::numbers::sqrt2};
}

Mixer::Mixer(double rate, std::function<double()> now) : rate_(rate), now_(std::move(now)), bus_(rate) {
  bus_.set(float(gain_), float(send_));
}
void Mixer::setGain(double g) {
  gain_ = g;
  bus_.set(float(gain_), float(send_));
}
void Mixer::setRoom(double v) {
  send_ = v;
  bus_.set(float(gain_), float(send_));
}
Source *Mixer::add(const std::string &id, std::unique_ptr<Source> sim) {
  for (auto &[k, v] : voices_)
    if (k == id) { v = std::move(sim); return v.get(); }
  voices_.emplace_back(id, std::move(sim));
  return voices_.back().second.get();
}
void Mixer::drop(const std::string &id) {
  std::erase_if(voices_, [&](const auto &v) { return v.first == id; });
  levels_.erase(id);
}

std::pair<const float *, const float *> Mixer::render(unsigned L) {
  if (L > 1024) throw std::invalid_argument("dsp: block too long");
  l_.assign(L, 0.0f);
  r_.assign(L, 0.0f);
  wet_.assign(L, 0.0f);
  mix_.resize(L);
  for (auto &[id, v] : voices_) {
    std::fill(mix_.begin(), mix_.end(), 0.0f);
    v->mixInto(mix_.data(), L);
    if (tap) tap(id, mix_.data(), L);
    // constant-power pan; the sums are float stores, as the JavaScript's Float32Arrays
    const auto it = levels_.find(id);
    const Level lv = it == levels_.end() ? Level{} : it->second;
    const auto [gl, gr] = panGains(lv.gain, lv.pan);
    for (unsigned i = 0; i < L; i++) {
      const double x = mix_[i];
      l_[i] = float(double(l_[i]) + x * gl);
      r_[i] = float(double(r_[i]) + x * gr);
      wet_[i] = float(double(wet_[i]) + x * lv.gain);
    }
  }
  bus_.run(l_.data(), r_.data(), wet_.data(), L);   // the room, the DC blocker, the gain, the limiter
  return {l_.data(), r_.data()};
}

/* -------------------------------- Voice -------------------------------- */

std::array<double, 2> Voice::gridPos(std::array<double, 2> u) const {
  return {u[0] * grid_.R + grid_.G / 2.0, u[1] * grid_.R + grid_.G / 2.0};
}
bool Voice::insideAt(std::array<double, 2> u) const {
  const auto [x, y] = gridPos(u);
  const double i = std::floor(x), j = std::floor(y), G = grid_.G;
  return i >= 0 && j >= 0 && i < G && j < G && grid_.inside[std::size_t(j * G + i)] == 1;
}
std::uint32_t Voice::micCell() const {
  const auto [x, y] = gridPos(mic_);
  return nearestInside(grid_, x, y);
}
Mixer &Voice::mixer() { return session_.mixer(); }
double Voice::rand() { return session_.rand(); }
void Voice::postMix() { mixer().setMix(id, gain, pan); }
void Voice::drop() { mixer().drop(id); }

std::optional<std::pair<double, double>> Voice::rodAt(double rate) const {
  if (!def.rod) return std::nullopt;
  const double p = foot_.value_or(false) ? 1 : pedal_ ? *pedal_ : ui_ ? ui_->num("pedal", 0) : 0;
  const auto [open, press] = *def.rod;
  return std::pair{open - p * (open + press), rate};
}
void Voice::moveRod(double rate) {
  const auto r = rodAt(rate);
  if (r && !busy) setRod(r->first, r->second);
}

void Voice::gesture(const Gesture &e) {
  if (std::find(def.gestures.begin(), def.gestures.end(), e.gesture) == def.gestures.end()) return;
  const PedalRates &R = pedalRates();
  if (e.gesture == "strike") return strike(e.u, e.vel, e.at);
  if (e.gesture == "press") return setFinger(e.on, e.u, e.rub);
  if (e.gesture == "pedal") {
    pedal_ = e.value;
    return moveRod(e.fast ? R.stamp : e.follow ? R.follow : R.calm);
  }
  if (e.gesture == "foot") {
    if (foot_ && *foot_ == e.down) return;
    foot_ = e.down;
    return moveRod(e.down ? R.stamp : R.release);
  }
}

namespace {

/* A grid instrument (drum, cymbal, hi-hat, snare) on the CPU: grid and modes in its sim. */
class GridVoice : public Voice {
 public:
  GridVoice(std::string id, const InstrumentDef &d, Session &s, const Spec &spec) : Voice(std::move(id), d, s), spec_(spec) {}

  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2> mic) override {
    const int c = ++cfg;
    busy = true;
    setup(std::move(ui), mic);
    GridSetup d;
    d.inst = spec_.id;
    d.fs = fs_;
    d.G = grid_.G;
    d.R = grid_.R;
    d.shape = ui_->word("shape", "");
    d.K = K_;
    d.frad = frad_;
    d.mk = mk_;
    d.cfg = c;
    if (act_) {
      d.actZ = act_->first;
      d.actV = 0;
      d.actT = act_->first;
      d.actW = act_->second;
    }
    sim_ = static_cast<GridSim *>(mixer().add(id, std::make_unique<GridSim>(IGNORE, d, mixer().host())));
    postMix();
    sendParams();
    busy = false;
    // the modes: the JavaScript solves them behind a timer, which the offline renderer waits for only before it
    // starts (settle); a rebuild after that gets them at once only if they are cached (by instrument and grid size)
    modesFor_ = spec_.modal.on ? c : 0;
    if (modesFor_ && session_.settled() && session_.cached(spec_, grid_)) loadModes();
    return true;
  }
  void update() override {
    K_ = stepsFor(spec_, ui_->setting(), fs_, grid_.R);
    P_ = paramsFor(spec_, ui_->setting(), fs_, K_, grid_.R);
    sendParams();
  }
  void setMic(std::array<double, 2> u) override {
    mic_ = u;
    mk_ = micCell();
    sim_->onMessage(GridMic{mk_});
  }
  void clear() override { sim_->onMessage(Clear{}); }
  bool wantsModes() const override { return modesFor_ != 0; }
  void loadModes() override {
    const int c = modesFor_;
    modesFor_ = 0;
    if (c != cfg) return;
    const Session::Solved &m = session_.solve(spec_, grid_);
    sim_->onMessage(GridModes{c, m.modes, m.ops, m.airy});
  }

 protected:
  void strike(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    const auto [x, y] = gridPos(u);
    const HitShape &s = *def.hit;
    const double soft = 1 - ui_->num("hard", NAN), R = grid_.R;
    Hit h{x, y, (s.w0 + s.w1 * soft) * R, s.amp * vel.value_or(NAN), std::max(3.0, jsRound(fs_ * (s.d0 + s.d1 * soft))), 0};
    sim_->onMessage(GridHit{h, at});
  }
  void setFinger(bool on, std::array<double, 2> u, double rub) override {
    if (on) fpos_ = gridPos(u);
    GridFinger f{on, {0, 0}, rub};
    if (fpos_) { f.pos[0] = (*fpos_)[0]; f.pos[1] = (*fpos_)[1]; }
    sim_->onMessage(f);
  }
  void setRod(double T, double w) override { sim_->onMessage(GridAct{std::nullopt, std::nullopt, T, w}); }

 private:
  void setup(std::shared_ptr<Settings> ui, std::array<double, 2> mic) {
    ui_ = std::move(ui);
    // the grid: the piece's own size, if it chose one, within what the engine holds
    const unsigned max = spec_.kernels.gmax();
    const auto chosen = session_.gridSizeOf(pieceOf());
    const unsigned G = std::max(16u, std::min(max, chosen.value_or(spec_.cpu.G)));
    const double R = (spec_.cpu.R * G) / spec_.cpu.G;
    grid_ = buildGrid(spec_, G, R, ui_->word("shape", ""));
    fs_ = ui_->num("simRate", NAN);
    K_ = stepsFor(spec_, ui_->setting(), fs_, R);
    P_ = paramsFor(spec_, ui_->setting(), fs_, K_, R);
    mic_ = mic;
    frad_ = engine::fingerRadius * R;
    mk_ = micCell();
    if (!pedal_) pedal_ = ui_->num("pedal");
    act_ = rodAt(pedalRates().calm);
  }
  void sendParams() { sim_->onMessage(GridParams{K_, std::vector<double>(P_.begin(), P_.begin() + std::ptrdiff_t(spec_.params.size()))}); }
  std::string pieceOf() const;

  const Spec &spec_;
  GridSim *sim_ = nullptr;
  std::vector<double> P_;
  double frad_ = 2;
  std::uint32_t mk_ = 0;
  std::optional<std::pair<double, double>> act_;
  std::optional<std::array<double, 2>> fpos_;
  int modesFor_ = 0;
};

/* The two-head drums (the kick and the toms): their modal engine in its sim; the page draws the batter. */
class KickVoice : public Voice {
 public:
  using Voice::Voice;
  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2> mic) override {
    const int c = ++cfg;
    ui_ = std::move(ui);
    K_ = 1;
    fs_ = ui_->num("simRate", NAN);
    grid_ = roundGrid(def.grid.G, def.grid.R);
    mic_ = mic;
    sendModel(true);
    busy = false;
    return c == cfg;
  }
  void update() override { sendModel(false); }
  void call(std::string_view method) override {
    if (method == "setBeater") sim_->onMessage(KickBeater{kickBeater(def.id, ui_->num("hard", NAN))});
    else if (method == "setKickMic") sendMic();
  }
  void clear() override { sim_->onMessage(Clear{}); }

 protected:
  void strike(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    KickStroke s{kickSpeed(def.id, vel.value_or(NAN)), 0, nullptr, nullptr, at};
    landing(u, s);
    sim_->onMessage(s);
  }
  /** A buried stroke: the foot keeps the beater on the head while the finger is down. */
  void setFinger(bool on, std::array<double, 2> u, double rub) override {
    if (on && !rub) {
      KickStroke s{kickSpeed(def.id, 0.8), kickHold(def.id), nullptr, nullptr, std::nullopt};
      landing(u, s);
      sim_->onMessage(s);
    } else if (!on) {
      sim_->onMessage(KickRelease{});
    }
  }

 private:
  std::string micName() const { return ui_->word("kmic", kickMicDefault(def.id)); }
  Outside outside() const { return micName() == "top" ? Outside{0, 1} : Outside{1, 0}; }
  void sendMic() {
    const std::string mic = micName();
    sim_->onMessage(KickMic{mic, kickOutGain(def.id, mic), outside()});
  }
  /** Build the model for the settings and send it (the sim keeps the motion). */
  void sendModel(bool first) {
    model_ = kickModel(kickModelParams(def.id, *ui_), fs_);
    const KickDisplay display = kickDisplay(*model_, grid_, def.id == "tom" ? 900 : 500);
    constexpr double dmax = 2e-3;   // draw 2 mm of head motion as full scale
    const std::string mic = micName();
    KickModelMsg m{model_, kickBeater(def.id, ui_->num("hard", NAN)), kickOutGain(def.id, mic),
                   KickShow{display, grid_.ix, 1 / (30 * dmax), unsigned(grid_.NN)}};
    if (first) {
      sim_ = static_cast<KickSim *>(mixer().add(id, std::make_unique<KickSim>(IGNORE, m, mixer().host())));
      postMix();
      sendMic();
    } else {
      sim_->onMessage(m);
    }
  }
  /** Where a stroke at u lands: the modes' weights for its distance from the centre, and its angle's close mic. */
  void landing(std::array<double, 2> u, KickStroke &s) {
    const double turn = std::atan2(u[1], u[0]);
    s.kin = strikeWeights(*model_, hypot(u[0], u[1]));
    s.top = micWeights(*model_, turn);
  }
  std::shared_ptr<const KickModel> model_;
  KickSim *sim_ = nullptr;
};

/* The bass and the guitar: the hands (voices.hpp), the strings in a sim. */
class StringVoice : public StringHands {
 public:
  using StringHands::StringHands;
  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2>) override {
    const int c = ++cfg;
    start(std::move(ui));
    const StringsDef &d = stringsDef(def.id);
    StringSetup st{def.id, fs_, stringTablesFor(def.id, *ui_), d.outGain, d.amp, stringAmpFor(def.id, *ui_)};
    sim_ = static_cast<StringSim *>(mixer().add(id, std::make_unique<StringSim>(IGNORE, st, mixer().host())));
    postMix();
    busy = false;
    return c == cfg;
  }
  void call(std::string_view method) override {
    if (method == "setStrings") sim_->onMessage(StringTablesMsg{stringTablesFor(def.id, *ui_), std::nullopt, std::nullopt});
    else if (method == "setAmp") sim_->onMessage(StringAmpMsg{stringAmpFor(def.id, *ui_)});
  }
  void clear() override { sim_->onMessage(Clear{}); }

 protected:
  void sendNote(std::optional<double> at, unsigned s, int fret, std::optional<Pluck> how, std::optional<double> hold, double later) override {
    sim_->onMessage(StringNote{s, fret, how, hold, at, later});
  }
  void sendOff(std::optional<double> at, unsigned s, double damp) override { sim_->onMessage(StringOff{s, damp, at, std::nullopt}); }
  void sendBend(std::optional<double> at, unsigned s, double semis, double vib) override {
    sim_->onMessage(StringBendMsg{s, semis, vib, at, std::nullopt});
  }

 private:
  StringSim *sim_ = nullptr;
};

}  // namespace

/* ------------------------------- Session ------------------------------- */

Session::Session(Mixer &mixer, std::uint32_t seed, GpuHost *gpu)
    : mixer_(mixer), shared_(std::make_shared<Settings>()), gpu_(gpu), random_(seed) {
  // SHARED_DEFAULTS, with the offline renderer's backend (the CPU)
  shared_->set("backend", std::string("cpu"));
  shared_->set("simRate", 48000.0);
  shared_->set("vol", 0.6);
  shared_->set("room", 0.15);
  shared_->set("foot", 0.0);
}

Settings &Session::settingsFor(const std::string &piece) {
  auto &s = settings_[piece];
  if (!s) {
    const Piece *p = resonant::piece(piece);
    if (!p) throw std::invalid_argument("no piece " + piece + " in the kit");
    s = std::make_shared<Settings>(shared_);
    defaultsFor(*instrument(p->inst), *s);
    for (const auto &[k, v] : p->preset) s->set(k, v);
    mic_[piece] = p->mic.value_or(std::array<double, 2>{0.3, 0});
  }
  return *s;
}
std::array<double, 2> &Session::micOf(const std::string &piece) {
  settingsFor(piece);
  return mic_[piece];
}

std::string GridVoice::pieceOf() const {
  for (const std::string &p : session_.pieces())
    if (session_.voice(p) == this) return p;
  return {};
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

Voice *Session::build(const std::string &piece) {
  Settings &s = settingsFor(piece);
  // the offline renderer's placing (src/core/offline.js backendOf): the GPU only when asked for (auto: the CPU)
  const bool onGpu = s.word("backend", "cpu") == "gpu";
  if (onGpu && !gpu_) throw std::invalid_argument(piece + ": the GPU engine was asked for, but there is no GPU");
  const std::string backend = onGpu ? "gpu" : "cpu";
  const Piece &k = *resonant::piece(piece);
  const InstrumentDef &def = *instrument(k.inst);
  Voice *v = voice(piece);
  if (!v || v->backend != backend) {
    if (v) v->drop();
    std::unique_ptr<Voice> made;
    const std::string id = "v" + std::to_string(++vid_);
    if (onGpu) made = gpu_->make(id, def, *this);
    else if (def.kind == "grid") made = std::make_unique<GridVoice>(id, def, *this, *spec(def.id));
    else if (def.kind == "kick") made = std::make_unique<KickVoice>(id, def, *this);
    else if (def.kind == "strings") made = std::make_unique<StringVoice>(id, def, *this);
    else throw std::invalid_argument("no voice for " + def.kind);
    made->gain = k.gain;
    made->pan = k.pan;
    v = made.get();
    auto it = std::find_if(voices_.begin(), voices_.end(), [&](const auto &x) { return x.first == piece; });
    if (it != voices_.end()) it->second = std::move(made);   // in its place, as a Map keeps a key's
    else voices_.emplace_back(piece, std::move(made));
  }
  return v->configure(settings_.at(piece), mic_.at(piece)) ? v : nullptr;
}

void Session::buildAll(const std::string &first) {
  const std::vector<std::string> ps = pieces();
  if (!first.empty()) build(first);
  for (const std::string &p : ps)
    if (p != first) build(p);
}

void Session::settle() {
  for (auto &[p, v] : voices_)
    if (v->wantsModes()) v->loadModes();
  settled_ = true;
}

namespace {
std::string solveKey(const Spec &spec, const Grid &grid) {
  char key[96];
  std::snprintf(key, sizeof key, "%s:%u:%.17g", spec.id.c_str(), grid.G, grid.R);
  return key;
}
}  // namespace

bool Session::cached(const Spec &spec, const Grid &grid) const { return solved_.count(solveKey(spec, grid)) != 0; }

const Session::Solved &Session::solve(const Spec &spec, const Grid &grid) {
  // as src/modal/solver.js: cached by instrument and grid size (not shape)
  const std::string key = solveKey(spec, grid);
  auto it = solved_.find(key);
  if (it != solved_.end()) return it->second;
  Core core(spec);
  auto ops = std::make_shared<const Operators>(probeOperators(core, grid));
  auto modes = std::make_shared<const Modes>(solveModes(ops->at("B"), ops->at("L"), grid, lambdaBound(spec)));
  std::shared_ptr<const StressModes> airy;
  if (spec.airyModes) airy = std::make_shared<const StressModes>(airyModes(ops->at("L"), grid, spec.airyModes, spec.coupling));
  return solved_[key] = Solved{modes, ops, airy};
}

Voice *Session::voiceFor(const std::string &piece) {
  Voice *v = voice(piece);
  return v ? v : build(piece);
}

Voice *Session::perform(const std::string &piece, Gesture e) {
  Voice *v = voiceFor(piece);
  if (!v || v->busy) return nullptr;
  v->gesture(e);
  return v;
}

Voice *Session::play(const std::string &piece, double vel, std::optional<double> at, std::optional<std::array<double, 2>> where) {
  Voice *v = voiceFor(piece);
  if (!v) return nullptr;
  const auto [x, y] = where ? *where : resonant::piece(piece)->at.value_or(std::array<double, 2>{0.3, 0.1});
  constexpr double j = 0.04;
  for (int n = 0; n < 20; n++) {
    const double ux = x + j * (rand() * 2 - 1), uy = y + j * (rand() * 2 - 1);
    if (v->insideAt({ux, uy})) {
      Gesture g;
      g.gesture = "strike";
      g.u = {ux, uy};
      g.vel = vel;
      g.at = at;
      return perform(piece, g);
    }
  }
  return nullptr;
}

namespace {
Value valueOf(const Json &v) {
  if (v.isNumber()) return v.number();
  if (v.isString()) return v.string();
  if (v.isBool()) return v.boolean() ? 1.0 : 0.0;
  throw std::invalid_argument("a setting must be a number, a word or true/false");
}
}  // namespace

void Session::set(const std::string &piece, const Json &values, std::optional<double> at) {
  Settings &s = settingsFor(piece);
  const InstrumentDef &def = *instrument(resonant::piece(piece)->inst);
  std::vector<std::string> needs;   // in order, each once (the JavaScript's Set)
  const auto need = [&](std::string n) {
    if (std::find(needs.begin(), needs.end(), n) == needs.end()) needs.push_back(std::move(n));
  };
  for (const auto &[key, value] : values.object()) {
    if (key == "vol" || key == "room") {
      shared_->set(key, valueOf(value));
      postMaster();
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
    else s.set(key, valueOf(value));
    const ControlDef *c = nullptr;
    for (const ControlDef &x : def.controls)
      if (x.id == key) c = &x;
    if (key == "backend" || key == "mic" || key == "gridSize" || key == "shape") need(key == "mic" ? "mic" : "rebuild");
    else if (c) need(c->on == "rod" ? "rod:" + key : c->on);
  }
  if (std::find(needs.begin(), needs.end(), "all") != needs.end()) return buildAll(piece);
  Voice *v = voice(piece);
  if (!v) return;   // applied when it is built
  if (std::find(needs.begin(), needs.end(), "rebuild") != needs.end()) {
    build(piece);
    return;
  }
  for (const std::string &n : needs) {
    if (v->busy) break;
    if (n == "params") v->update();
    else if (n == "mic") v->setMic(mic_.at(piece));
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
}

void Session::postMaster() {
  mixer_.setGain(masterGain(shared_->num("vol", NAN)));
  mixer_.setRoom(shared_->num("room", NAN));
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

/* ------------------------------- Offline ------------------------------- */

namespace {
constexpr unsigned BLOCK = 128;           // samples the mixer renders at a time, as the worklet does
constexpr unsigned CHUNK = 8 * BLOCK;     // samples between event deliveries
constexpr unsigned MARGIN = 256;
constexpr unsigned LEAD = 2 * MARGIN;     // events go to the voices this many samples before their chunk
constexpr unsigned PASSES = 16;           // GPU ticks a chunk at most (each after the last's batches are delivered)
}  // namespace

Offline::Offline(double rate, std::uint32_t seed, GpuHost *gpu)
    : gpu_(gpu), rate_(rate), mixer_(rate, [this] { return double(n_) / rate_; }), session_(mixer_, seed, gpu) {}
Offline::~Offline() = default;

struct Offline::Run {
  std::vector<const Json *> events;
  std::vector<std::string> pieces;
  std::size_t total = 0, next = 0;
  unsigned pass = 0;   // GPU ticks this chunk, less one
  Result out;
};

Gesture gestureOf(const Json &e, std::optional<double> at) {
  Gesture g;
  g.gesture = e.str("gesture").value_or("");
  g.at = at;
  if (const Json *u = e.get("u"); u && u->isArray()) g.u = {u->array().at(0).number(), u->array().at(1).number()};
  g.vel = e.num("vel");
  g.on = e.truthy("on");   // as the JavaScript reads it: a note or press without `on` is an off
  g.rub = e.num("rub").value_or(0);
  g.value = e.num("value").value_or(NAN);
  g.fast = e.truthy("fast");
  g.follow = e.truthy("follow");
  g.down = e.truthy("down");
  if (auto p = e.num("pitch")) g.pitch = int(*p);
  if (auto s = e.num("s")) g.s = int(*s);
  if (auto f = e.num("fret")) g.fret = int(*f);
  g.slide = e.truthy("slide");
  g.semis = e.num("semis").value_or(0);
  g.vib = e.num("vib").value_or(0);
  if (const Json *fr = e.get("frets"); fr && fr->isArray())
    for (const Json &f : fr->array()) g.frets.push_back(f.isNumber() ? std::optional<int>(int(f.number())) : std::nullopt);
  g.up = e.truthy("up");
  g.name = e.str("name").value_or("");
  return g;
}

void Offline::apply(const Json &e) {
  const std::string piece = e.str("piece").value_or("");
  const std::optional<double> at = e.num("t");
  if (const Json *set = e.get("set")) return session_.set(piece, *set, at);
  if (e.str("gesture") == "strike" && !e.get("u")) {
    std::optional<std::array<double, 2>> where;
    if (const Json *w = e.get("where"); w && w->isArray()) where = std::array<double, 2>{w->array().at(0).number(), w->array().at(1).number()};
    session_.play(piece, e.num("vel").value_or(1), at, where);
    return;
  }
  session_.perform(piece, gestureOf(e, at));
}

Offline::Result Offline::render(const Json &score, bool stems) {
  start(score, stems);
  while (advance()) {
    while (gpu_ && gpu_->reading()) {
      if (!gpu_->settle()) throw std::runtime_error("the GPU did not finish a batch");
      if (!again()) break;
    }
    mix();
  }
  return finish();
}

void Offline::start(const Json &score, bool stems) {
  Session &s = session_;
  run_ = std::make_unique<Run>();
  Run &R = *run_;
  if (auto b = score.str("backend")) s.shared().set("backend", *b);
  if (const Json *m = score.get("master")) {
    if (auto v = m->num("volume")) s.shared().set("vol", *v);
    if (auto v = m->num("room")) s.shared().set("room", *v);
  }
  // events in time order (a stable sort: ties keep the score's order)
  std::vector<const Json *> events;
  if (const Json *ev = score.get("events"))
    for (const Json &e : ev->array()) events.push_back(&e);
  std::stable_sort(events.begin(), events.end(), [](const Json *a, const Json *b) { return a->num("t").value_or(0) < b->num("t").value_or(0); });
  std::vector<std::string> pieces;
  const auto addPiece = [&](const std::string &p) {
    if (std::find(pieces.begin(), pieces.end(), p) == pieces.end()) pieces.push_back(p);
  };
  const Json *kit = score.get("kit");
  if (kit)
    for (const auto &[p, v] : kit->object()) addPiece(p);
  for (const Json *e : events) addPiece(e->str("piece").value_or(""));
  for (const std::string &p : pieces)
    if (!piece(p)) throw std::invalid_argument("no piece " + p + " in the kit");
  for (const std::string &p : pieces) {
    Settings &st = s.settingsFor(p);
    if (const Json *k = kit ? kit->get(p) : nullptr)
      for (const auto &[key, v] : k->object()) {
        if (key == "mic") s.micOf(p) = {v.array().at(0).number(), v.array().at(1).number()};
        else if (key == "gridSize") {
          s.gridSizeOf(p) = v.num("cpu") ? std::optional<unsigned>(unsigned(*v.num("cpu"))) : std::nullopt;
          s.gridSizeOf(p, true) = v.num("gpu") ? std::optional<unsigned>(unsigned(*v.num("gpu"))) : std::nullopt;
        }
        else st.set(key, valueOf(v));
      }
  }
  for (const std::string &p : pieces)
    if (!s.build(p)) throw std::runtime_error(p + ": could not build its voice");
  s.settle();
  s.postMaster();
  const double last = events.empty() ? 0 : events.back()->num("t").value_or(0);
  const auto seconds = score.num("seconds");
  const std::size_t total = std::size_t(std::ceil((seconds ? *seconds : last + score.num("tail").value_or(2)) * rate_));
  R.total = total;
  R.events = std::move(events);
  R.pieces = pieces;
  R.out = Result{std::vector<float>(total), std::vector<float>(total), {}, rate_};
  Result &out = R.out;
  if (stems) {
    for (const std::string &p : pieces) out.stems[p].assign(total, 0.0f);
    mixer_.tap = [this, &s, &out, total](const std::string &id, const float *x, unsigned L) {
      for (const std::string &p : s.pieces())
        if (Voice *v = s.voice(p); v && v->id == id) {
          auto it = out.stems.find(p);
          if (it == out.stems.end()) return;
          const std::size_t m = std::min<std::size_t>(L, total - n_);
          std::copy_n(x, m, it->second.begin() + std::ptrdiff_t(n_));
          return;
        }
    };
  }
}

bool Offline::advance() {
  Run &R = *run_;
  if (n_ >= R.total) return false;
  // the events due by the end of this chunk (and a little beyond), with their times; then every GPU voice's batch
  while (R.next < R.events.size() && R.events[R.next]->num("t").value_or(0) * rate_ < double(n_ + CHUNK + LEAD)) apply(*R.events[R.next++]);
  R.pass = 0;
  if (gpu_) session_.tick(clock());
  return true;
}

Clock Offline::clock() const { return {true, double(n_) / rate_, rate_, (CHUNK + MARGIN) / rate_, 4096}; }

bool Offline::again() {
  // a batch cut short (at an event that must wait for the next) leaves its voice behind: tick again (a voice as
  // far ahead as it wants sends nothing), as src/core/offline.js does
  Run &R = *run_;
  if (!gpu_ || ++R.pass >= PASSES) return false;
  session_.tick(clock());
  return true;
}

void Offline::mix() {
  Run &R = *run_;
  if (gpu_ && !gpu_->errors().empty()) throw std::runtime_error("the engine failed: " + gpu_->errors().front());
  const std::size_t end = std::min<std::size_t>(R.total, n_ + CHUNK);
  while (n_ < end) {
    const auto [l, r] = mixer_.render(BLOCK);
    const std::size_t m = std::min<std::size_t>(BLOCK, R.total - n_);
    std::copy_n(l, m, R.out.left.begin() + std::ptrdiff_t(n_));
    std::copy_n(r, m, R.out.right.begin() + std::ptrdiff_t(n_));
    n_ += BLOCK;
  }
}

Offline::Result Offline::finish() {
  mixer_.tap = nullptr;
  Result out = std::move(run_->out);
  out.unders = mixer_.unders;
  run_.reset();
  return out;
}

}  // namespace resonant
