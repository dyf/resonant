// A piece's voice (resonant/session.hpp Voice), and those that simulate on the CPU: grids, drums, strings, the piano.
#include "voices.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "resonant/drum.hpp"
#include "resonant/geometry.hpp"
#include "resonant/params.hpp"
#include "resonant/pmath.hpp"
#include "grid_state.hpp"
#include "string_hands.hpp"

namespace resonant {

namespace {
inline double jsRound(double x) { return std::floor(x + 0.5); }
}  // namespace

void turnPicture(const Grid &grid, std::vector<float> &u, std::vector<float> &e, double a) {
  if (!a || u.empty()) return;
  const int q = ((int(std::floor((a / (2 * std::numbers::pi)) * 64 + 0.5)) % 64) + 64) % 64;
  if (!q) return;
  const unsigned G = grid.G;
  const double c = G / 2.0, t = (-q / 64.0) * 2 * std::numbers::pi, cs = std::cos(t), sn = std::sin(t);
  std::vector<std::int32_t> map(grid.NN, -1);
  for (const auto k : grid.ix) {
    const double x = (k % G) + 0.5 - c, y = std::floor(double(k) / G) + 0.5 - c;
    const double sx = std::floor(c + cs * x - sn * y), sy = std::floor(c + sn * x + cs * y);
    if (sx >= 0 && sy >= 0 && sx < G && sy < G) map[k] = std::int32_t(sy * G + sx);
  }
  for (std::vector<float> *src : {&u, &e}) {
    if (src->size() != map.size()) continue;
    std::vector<float> d(src->size(), 0.0f);
    for (std::size_t k = 0; k < map.size(); k++)
      if (map[k] >= 0) d[k] = (*src)[std::size_t(map[k])];
    *src = std::move(d);
  }
}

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
Audio &Voice::audio() { return session_.audio(); }
double Voice::rand() { return session_.rand(); }
void Voice::postMix() { audio().mix(id, gain * std::pow(10, ui_->num("level", 0) / 20), ui_->num("pan", 0)); }
void Voice::drop() { audio().drop(id); }
void Voice::onReport(const Report &r) {
  // the engine, the surface (zeros asleep), the strings
  view.engine = r.engine;
  view.asleep = r.asleep;
  view.load = r.load;
  if (r.modes) view.modes = r.modes;
  if (r.beater) view.beater = r.beater;
  if (r.asleep) {
    if (!view.u.empty()) std::fill(view.u.begin(), view.u.end(), 0.0f);
    if (!view.e.empty()) std::fill(view.e.begin(), view.e.end(), 0.0f);
    view.fresh = true;
    return;
  }
  if (!r.u.empty()) {
    view.u = r.u;
    view.e = r.e;
    view.fresh = true;
  }
  if (!r.strings.empty()) view.strings = r.strings;
}

std::optional<std::pair<double, double>> Voice::rodAt(double rate) const {
  const Spec *of = spec(def.id);
  if (!of || !of->rod) return std::nullopt;
  const double p = foot_.value_or(false) ? 1 : pedal_ ? *pedal_ : ui_ ? ui_->num("pedal", 0) : 0;
  const auto [open, press] = *of->rod;
  return std::pair{open * (1 - p) * (1 - p) - p * press, rate};
}
void Voice::keepAhead(const Gesture &e, double now) {
  std::erase_if(ahead_, [&](const Gesture &g) { return *g.at <= now; });
  if (e.at && *e.at > now) ahead_.push_back(e);
}

std::vector<Gesture> Voice::takeAhead(double now) {
  std::vector<Gesture> out;
  for (Gesture &g : ahead_)
    if (*g.at > now) out.push_back(std::move(g));
  ahead_.clear();
  return out;
}

void Voice::moveRod(double rate) {
  const auto r = rodAt(rate);
  if (r && !busy) setRod(r->first, r->second);
}

void Voice::gesture(const Gesture &e) {
  if (std::find(def.gestures.begin(), def.gestures.end(), e.gesture) == def.gestures.end()) return;
  const PedalRates &R = pedalRates();
  if (e.gesture == "strike") return e.buzz ? buzz(e.u, e.vel, e.at) : strike(e.u, e.vel, e.at);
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
std::string Voice::pieceOf() const {
  for (const std::string &p : session_.pieces())
    if (session_.voice(p) == this) return p;
  return {};
}

DrumAsked drumAsked(const InstrumentDef &def, const Settings &ui, std::optional<unsigned> chosen, bool offline) {
  DrumAsked d{drumPhysics(def.id, ui), 0, def.id == "kick" ? 500.0 : 900.0};
  if (def.detail) {
    const auto [live, fine, least, most] = *def.detail;
    d.detail = std::clamp(chosen.value_or(offline ? fine : live), least, most);
    d.drum.P.fmaxR = std::min(d.drum.P.fmaxR, 1000.0 * d.detail);
  }
  return d;
}

namespace {

/* A grid instrument (drum, cymbal, hi-hat, snare) on the CPU, in its sim. */
class GridVoice : public Voice {
 public:
  GridVoice(std::string id, const InstrumentDef &d, Session &s, const Spec &spec) : Voice(std::move(id), d, s), spec_(spec) {}

  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2> mic) override {
    ++cfg;
    busy = true;
    setup(std::move(ui), mic);
    GridSetup d;
    d.inst = spec_.id;
    d.fs = fs_;
    d.G = grid_.G;
    d.R = grid_.R;
    d.shape = ui_->word("shape", "");
    d.own = ownValues(spec_, ui_->setting(def));
    d.K = K_;
    d.frad = frad_;
    d.mk = mk_;
    d.again = audio().now();
    if (act_) {
      // a pedal already down presses the cymbals from where they just touch (0): begun pressed, at rest and so
      // through each other, they sprang apart with a bang louder than any stroke
      d.actZ = std::max(0.0, act_->first);
      d.actV = 0;
      d.actT = act_->first;
      d.actW = act_->second;
    }
    audio().voice(id, d);
    postMix();
    sendParams();
    busy = false;
    return true;
  }
  void update() override {
    K_ = longStepsFor(spec_, ui_->setting(def), fs_, grid_.R);
    P_ = paramsFor(spec_, ui_->setting(def), fs_, K_, grid_.R);
    sendParams();
  }
  void setMic(std::array<double, 2> u) override {
    mic_ = u;
    mk_ = micCell();
    send(GridMic{mk_});
  }
  void clear() override { send(Clear{}); }
  unsigned stepsAt(double fs) const override { return longStepsFor(spec_, ui_->setting(def), fs, grid_.R); }
  unsigned maxGrid() const override { return unsigned(GRID_MOST); }

 protected:
  void strike(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    const auto [x, y] = gridPos(u);
    const HitShape &s = spec_.hit;
    const double soft = 1 - ui_->num("hard", NAN), R = grid_.R;
    Hit h{x, y, (s.w0 + s.w1 * soft) * R, s.amp * vel.value_or(NAN), std::max(3.0, jsRound(fs_ * (s.d0 + s.d1 * soft))), 0};
    send(GridHit{h, at});
  }
  void setFinger(bool on, std::array<double, 2> u, double rub) override {
    if (on) fpos_ = gridPos(u);
    GridFinger f{on, {0, 0}, rub};
    if (fpos_) { f.pos[0] = (*fpos_)[0]; f.pos[1] = (*fpos_)[1]; }
    send(f);
  }
  void setRod(double T, double w) override { send(GridAct{std::nullopt, std::nullopt, T, w}); }

 private:
  void setup(std::shared_ptr<Settings> ui, std::array<double, 2> mic) {
    ui_ = std::move(ui);
    // the grid: the piece's own size, if it chose one, within what the engine holds
    const unsigned max = unsigned(GRID_MOST);
    const auto chosen = session_.gridSizeOf(pieceOf());
    const unsigned G = std::max(spec_.coarsest, std::min(max, chosen.value_or(session_.fine ? spec_.fine : spec_.cpu.G))) / (spec_.plate > 0 ? 4 : 1) * (spec_.plate > 0 ? 4 : 1);   // (two plates: each on an even half)
    const double R = (spec_.cpu.R * G) / spec_.cpu.G;
    grid_ = buildGrid(spec_, G, R, ui_->word("shape", ""), ownValues(spec_, ui_->setting(def)));
    fs_ = ui_->num("simRate", NAN);
    K_ = longStepsFor(spec_, ui_->setting(def), fs_, R);
    P_ = paramsFor(spec_, ui_->setting(def), fs_, K_, R);
    mic_ = mic;
    frad_ = engine::fingerRadius * R;
    mk_ = micCell();
    if (!pedal_) pedal_ = ui_->num("pedal");
    act_ = rodAt(pedalRates().calm);
  }
  void send(GridMsg m) { audio().to(id, VoiceMsg{std::move(m)}); }
  void sendParams() { send(GridParams{K_, P_}); }

  const Spec &spec_;
  std::vector<double> P_;
  double frad_ = 2;
  std::uint32_t mk_ = 0;
  std::optional<std::pair<double, double>> act_;
  std::optional<std::array<double, 2>> fpos_;
};

/* The two-head drums (the kick, the toms and the snare): their modal engine in its sim; the page draws the batter. */
class DrumVoice : public Voice {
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
  std::shared_ptr<const DrumModel> drumModel() const override { return model_; }
  void onReport(const Report &r) override {
    Voice::onReport(r);
    if (!r.asleep && !r.u.empty()) turnPicture(grid_, view.u, view.e, view.turn);   // the stroke's angle
  }
  void call(std::string_view method) override {
    if (method == "setBeater") send(DrumBeater{drumPhysics(def.id, *ui_).beater});
    else if (method == "setKickMic") {
      if (model_->lugs) sendModel(false);   // a tom's two mics over the head are the model's (how each mode reaches them)
      sendMic();
    }
  }
  void clear() override { send(Clear{}); }

 protected:
  void strike(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    DrumStroke s{drumPhysics(def.id, *ui_).speed * vel.value_or(NAN), 0, nullptr, nullptr, at};
    landing(u, s);
    send(s);
  }
  void buzz(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    const DrumPhysics d = drumPhysics(def.id, *ui_);
    if (d.P.buzz[0] <= 0) return strike(u, vel, at);
    DrumStroke s{d.speed * d.P.buzz[0] * vel.value_or(NAN), 0, nullptr, nullptr, at, true};
    landing(u, s);
    send(s);
  }
  /** A buried stroke: the foot keeps the beater on the head while the finger is down. */
  void setFinger(bool on, std::array<double, 2> u, double rub) override {
    if (on && !rub) {
      DrumStroke s{drumPhysics(def.id, *ui_).speed * 0.8, drumHold(def.id), nullptr, nullptr, std::nullopt};
      landing(u, s);
      send(s);
    } else if (!on) {
      send(DrumRelease{});
    }
  }

 private:
  void send(DrumMsg m) { audio().to(id, VoiceMsg{std::move(m)}); }
  std::string micName() const { return ui_->word("kmic", drumMicDefault(def.id)); }
  Outside outside() const { return micName() == "front" ? Outside{1, 0} : Outside{0, 1}; }
  void sendMic() {
    const std::string mic = micName();
    send(DrumMic{mic, drumOutGain(def.id, mic), outside()});
  }
  /** Build the model for the settings and send it (the sim keeps the motion). */
  void sendModel(bool first) {
    const auto [drum, detail, fmax] = drumAsked(def, *ui_, session_.gridSizeOf(pieceOf()), session_.fine);
    if (def.detail) view.detail = detail;
    const DrumMade made = drumMade(drum.P, fs_, grid_, fmax);
    model_ = made.model;
    constexpr double dmax = 2e-3;   // draw 2 mm of head motion as full scale
    const std::string mic = micName();
    DrumModelMsg m{model_, drum.beater, drumOutGain(def.id, mic),
                   DrumShow{*made.display, grid_.ix, 1 / (30 * dmax), unsigned(grid_.NN)}, audio().now()};
    if (first) {
      audio().voice(id, m);
      postMix();
      sendMic();
    } else {
      send(m);
    }
  }
  /** Where a stroke at u lands: the modes' weights for its distance from the centre, and its angle's close mic. */
  void landing(std::array<double, 2> u, DrumStroke &s) {
    const double turn = std::atan2(u[1], u[0]);
    view.turn = model_->lugs ? 0 : turn;   // (with uneven lugs the picture is the drum's own)
    s.kin = strikeWeights(*model_, hypot(u[0], u[1]), turn);
    s.top = micWeights(*model_, turn);
  }
  std::shared_ptr<const DrumModel> model_;
};

/* The bass and the guitar: the hands (string_hands.hpp), the strings in a sim. */
class StringVoice : public StringHands {
 public:
  using StringHands::StringHands;
  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2>) override {
    const int c = ++cfg;
    const bool again = !busy;   // the strings ring on (StringSim::rebuild), so the hands stay where they are
    if (again) restart(std::move(ui));
    else start(std::move(ui));
    const StringsDef &d = stringsDef(def.id);
    StringSetup st{def.id, fs_, stringTablesFor(def.id, *ui_), d.outGain, d.amp, stringAmpFor(def.id, *ui_), audio().now(),
                   stringPhysics(def.id, *ui_).P};
    audio().voice(id, st);
    postMix();
    if (again) bendAgain();
    busy = false;
    return c == cfg;
  }
  void call(std::string_view method) override {
    if (method == "setStrings") send(StringTablesMsg{stringTablesFor(def.id, *ui_), std::nullopt, std::nullopt});
    else if (method == "setAmp") send(StringAmpMsg{stringAmpFor(def.id, *ui_)});
  }
  void clear() override { send(Clear{}); }

 protected:
  void sendNote(std::optional<double> at, unsigned s, int fret, std::optional<Pluck> how, std::optional<double> hold, double later) override {
    send(StringNote{s, fret, how, hold, at, later});
  }
  void sendOff(std::optional<double> at, unsigned s, double damp) override { send(StringOff{s, damp, at, std::nullopt}); }
  void sendBend(std::optional<double> at, unsigned s, double semis, double vib) override {
    send(StringBendMsg{s, semis, vib, at, std::nullopt});
  }

 private:
  void send(StringMsg m) { audio().to(id, VoiceMsg{std::move(m)}); }
};

/* The piano: keys and pedals; its board is worked out here, its strings in its sim. */
class PianoVoice : public Voice {
 public:
  using Voice::Voice;
  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2>) override {
    const int c = ++cfg;
    ui_ = std::move(ui);
    fs_ = ui_->num("simRate", NAN);
    setup();
    postMix();
    busy = false;
    return c == cfg;
  }
  void call(std::string_view method) override {
    if (method == "setPiano") setup();
  }
  void clear() override { audio().to(id, VoiceMsg{PianoMsg{Clear{}}}); }
  void gesture(const Gesture &e) override {
    if (e.gesture == "note" && e.pitch) {
      const double speed = e.on ? std::max(1e-3, pianoPhysics(def.id, *ui_).speed * e.vel.value_or(0.8)) : 0;
      audio().to(id, VoiceMsg{PianoMsg{PianoKeyMsg{*e.pitch, speed, e.at}}});
    } else if (e.gesture == "pedal") {
      const PianoPedal which = e.which == "sostenuto" ? PianoPedal::sostenuto : e.which == "soft" ? PianoPedal::soft : PianoPedal::sustain;
      audio().to(id, VoiceMsg{PianoMsg{PianoPedalMsg{which, e.value, e.at}}});
    }
  }

 private:
  void setup() {
    const PianoParams P = pianoPhysics(def.id, *ui_);
    audio().voice(id, PianoSetup{fs_, PIANO_GAIN, P, pianoBoard(P)});
  }
};

}  // namespace

std::unique_ptr<Voice> cpuVoice(std::string id, const InstrumentDef &def, Session &session) {
  if (def.kind == "grid") return std::make_unique<GridVoice>(std::move(id), def, session, *spec(def.id));
  if (def.kind == "kick") return std::make_unique<DrumVoice>(std::move(id), def, session);
  if (def.kind == "strings") return std::make_unique<StringVoice>(std::move(id), def, session);
  if (def.kind == "piano") return std::make_unique<PianoVoice>(std::move(id), def, session);
  throw std::invalid_argument("no voice for " + def.kind);
}

}  // namespace resonant
