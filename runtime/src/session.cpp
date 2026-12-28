#include "resonant/floatmode.hpp"
#include "resonant/session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "resonant/geometry.hpp"
#include "resonant/kick.hpp"
#include "resonant/params.hpp"
#include "resonant/physics.hpp"
#include "resonant/pmath.hpp"
#include "voices.hpp"

namespace resonant {

namespace {
inline double jsRound(double x) { return std::floor(x + 0.5); }
template <class... F>
struct overloaded : F... {
  using F::operator()...;
};
template <class... F>
overloaded(F...) -> overloaded<F...>;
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
// a voice's entry, in its place (a voice replaced keeps it), or a new one at the end
Mixer::Entry &Mixer::entry(const std::string &id) {
  for (auto &e : voices_)
    if (e->id == id) return *e;
  voices_.push_back(std::make_unique<Entry>());
  voices_.back()->id = id;
  return *voices_.back();
}
Source *Mixer::add(const std::string &id, std::unique_ptr<Source> sim) {
  Entry &e = entry(id);
  e.src = std::move(sim);
  return e.src.get();
}
Source *Mixer::source(const std::string &id) {
  for (auto &e : voices_)
    if (e->id == id) return e->src.get();
  return nullptr;
}
void Mixer::drop(const std::string &id) {
  std::erase_if(voices_, [&](const auto &e) { return e->id == id; });
  levels_.erase(id);
}
void Mixer::threads(unsigned n) {
  if (n > 1024) throw std::invalid_argument("threads: 1024 at most (0: one per hardware thread)");
  const unsigned want = n ? n : Pool::hardware();
  if (want <= 1) pool_.reset();
  else if (!pool_ || pool_->size() != want) pool_ = std::make_unique<Pool>(want);
}
unsigned Mixer::threads() const { return pool_ ? pool_->size() : 1; }
void Mixer::beside(const std::vector<std::function<void()>> &jobs) {
  if (pool_) return pool_->run(unsigned(jobs.size()), [&](unsigned i) { jobs[i](); });
  for (const auto &f : jobs) f();
}

void Mixer::voice(const std::string &id, const VoiceSetup &d) {
  Entry *e = &entry(id);
  // while the voices render (on any thread), what they report waits in their entries, passed on in order after
  const Post post = [this, e](const Report &r) {
    if (running_) e->reports.push_back(r);
    else if (onReport) onReport(e->id, r);
  };
  std::visit(overloaded{
                 [&](const RingSetup &s) {
                   Ring::Setup r{s.pickup.empty() ? nullptr : spec(s.pickup), s.amp, s.knobs, s.gain};
                   add(id, std::make_unique<Ring>(host(), r, [this, e] {
                     if (running_) { e->unders++; return; }
                     unders++;
                     if (onUnder) onUnder(e->id);
                   }));
                 },
                 [&](const GridSetup &s) {   // built again: the plate or head there rings on, if its grid is the same
                   auto *was = dynamic_cast<GridSim *>(e->src.get());
                   if (was && was->spec().id == s.inst) was->rebuild(s);
                   else add(id, std::make_unique<GridSim>(post, s, host()));
                 },
                 [&](const KickModelMsg &s) {   // built again: the drum there rings on
                   if (auto *was = dynamic_cast<KickSim *>(e->src.get())) was->rebuild(s);
                   else add(id, std::make_unique<KickSim>(post, s, host()));
                 },
                 [&](const StringSetup &s) {   // built again: the strings there ring on
                   if (auto *was = dynamic_cast<StringSim *>(e->src.get())) was->rebuild(s);
                   else add(id, std::make_unique<StringSim>(post, s, host()));
                 },
                 [&](const PianoSetup &s) {
                   if (auto *was = dynamic_cast<PianoSim *>(e->src.get())) was->rebuild(s);
                   else add(id, std::make_unique<PianoSim>(post, s, host()));
                 },
             },
             d);
}

void Mixer::to(const std::string &id, const VoiceMsg &m) {
  Source *s = source(id);
  if (!s) return;
  std::visit(overloaded{
                 [&](const GridMsg &g) {
                   if (auto *x = dynamic_cast<GridSim *>(s)) x->onMessage(g);
                 },
                 [&](const KickMsg &g) {
                   if (auto *x = dynamic_cast<KickSim *>(s)) x->onMessage(g);
                 },
                 [&](const StringMsg &g) {
                   if (auto *x = dynamic_cast<StringSim *>(s)) x->onMessage(g);
                 },
                 [&](const PianoMsg &g) {
                   if (auto *x = dynamic_cast<PianoSim *>(s)) x->onMessage(g);
                 },
                 [&](const RingMsg &g) {
                   auto *r = dynamic_cast<Ring *>(s);
                   if (!r) return;
                   std::visit(overloaded{
                                  [&](const RingSamples &x) { r->samples(x.s, x.fs); },
                                  [&](const RingIdle &) { r->idle(); },
                                  [&](const RingAmp &a) { r->amp(a.knobs); },
                                  [&](const RingGain &a) { r->gain(a.g); },
                                  [&](const Clear &) { r->clear(); },
                              },
                              g);
                 },
             },
             m);
}

// A block takes as long as its slowest voice. So whichever voice is slowest gets one more core, again and again, until it
// can take no more or the cores run out: each split voice's parts on one cache domain, with a core to each, and enough of
// the rest left for the voices on one thread, which take turns. (More parts than cores is worse than fewer: two on one
// core hardly run faster than one, and every other part waits for them at each barrier.)
void Mixer::plan() {
  for (const auto &e : voices_) e->parts = 1, e->domain = -1;
  if (!pool_) return;
  const std::vector<unsigned> &seats = pool_->seats();
  const unsigned most = std::min(SPLIT_MOST, *std::max_element(seats.begin(), seats.end()));
  // the voices onto the domains, the largest first, each where most is free; whether there was room
  std::vector<double> room;
  const auto fits = [&](double pace) {
    room.assign(seats.begin(), seats.end());
    double free = 0;
    for (const bool split : {true, false})
      for (unsigned n = most; n; n--)   // (order_: the costliest first)
        for (const unsigned v : order_) {
          Entry &e = *voices_[v];
          if (e.parts != n || (n > 1) != split) continue;
          const auto at = std::max_element(room.begin(), room.end());
          e.domain = int(at - room.begin());
          if (split && *at < n) return false;
          *at -= split ? n : pace > 0 ? e.cost / pace : 0;
        }
    for (const double r : room) free += r;
    return free > -1e-9;
  };
  const auto slowest = [&] {
    Entry *s = nullptr;
    for (const unsigned v : order_)
      if (Entry &e = *voices_[v]; !s || e.cost / e.parts > s->cost / s->parts) s = &e;
    return s;
  };
  for (Entry *e; (e = slowest()) && e->parts < most && e->cost > SPLIT_LEAST && dynamic_cast<GridSim *>(e->src.get());) {
    e->parts++;
    const Entry *s = slowest();
    if (fits(s->cost / s->parts)) continue;
    e->parts--;
    break;
  }
  const Entry *s = slowest();
  fits(s ? s->cost / s->parts : 0);
}

std::pair<const float *, const float *> Mixer::render(unsigned L) {
  if (L > 1024) throw std::invalid_argument("dsp: block too long");
  l_.assign(L, 0.0f);
  r_.assign(L, 0.0f);
  wet_.assign(L, 0.0f);
  // the voices, side by side, each into its own block: the costliest (last block) started first
  order_.resize(voices_.size());
  for (unsigned i = 0; i < order_.size(); i++) order_[i] = i;
  std::stable_sort(order_.begin(), order_.end(), [&](unsigned a, unsigned b) { return voices_[a]->cost > voices_[b]->cost; });
  plan();
  for (const auto &e : voices_) {
    e->begun.store(false, std::memory_order_relaxed);
    e->asked.store(0, std::memory_order_relaxed);
    if (e->parts > 1) {
      if (!e->crew) e->crew = std::make_unique<Crew>();
      e->crew->open(e->parts - 1);
    }
  }
  running_ = true;
  try {
    std::atomic<unsigned> played{0};
    const auto over = [&] { return played.load(std::memory_order_acquire) == voices_.size(); };
    const auto play = [&](Entry &e) {
      e.out.assign(L, 0.0f);
      Crew *const was = Crew::own(e.parts > 1 ? e.crew.get() : nullptr);
      const auto t0 = std::chrono::steady_clock::now();
      const auto done = [&] {
        Crew::own(was);
        if (e.parts > 1) e.crew->close();   // its helpers go on to the other voices
        played.fetch_add(1, std::memory_order_acq_rel);
        if (pool_ && over()) pool_->stir();
      };
      try {
        const auto run = [&] {
          if (e.parts > 1) {
            e.domain.store(int(Pool::here()), std::memory_order_relaxed);   // (where it could not be seated as planned)
            e.crew->home(Pool::here());
          }
          if (e.src) e.src->mixInto(e.out.data(), L);
          e.side.assign(e.src && e.src->wide() ? L : 0, 0.0f);
          if (!e.side.empty()) e.src->sideInto(e.side.data(), L);
        };
        // on a core of its own, on the domain planned (and each of a split voice's helpers beside it: Crew::help)
        if (pool_) Pool::onOwnCore(run, false, e.parts > 1 ? e.domain.load(std::memory_order_relaxed) : -1);
        else run();
      } catch (...) {
        done();
        throw;
      }
      // its threads' time: the wall time by the threads it took (so it stays split, rather than flipping each block)
      e.cost = (e.parts > 1 ? e.crew->most() : 1) * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      done();
    };
    // Each thread looks for what it can do till nothing is left: a split voice to play (its own domain's first), then a
    // helper's place on its domain, then a voice on one thread, the costliest first. No more threads of a domain at once
    // than it has cores (seats): the rest would only slow those down, and the ones at work go on till all is done. The
    // bits are the same whoever does what (resonant/crew.hpp)
    std::vector<std::atomic<unsigned>> busy(pool_ ? pool_->seats().size() : 0);
    const auto enter = [&](int d) {
      if (busy[d].fetch_add(1, std::memory_order_acq_rel) < pool_->seats()[d]) return true;
      busy[d].fetch_sub(1, std::memory_order_acq_rel);
      return false;
    };
    const auto leave = [&](int d) { busy[d].fetch_sub(1, std::memory_order_acq_rel); };
    const std::function<void()> work = [&] {
      const int here = int(Pool::here());
      const auto next = [&](bool split, bool mine) -> Entry * {
        for (const unsigned v : order_) {
          Entry &e = *voices_[v];
          if ((e.parts > 1) == split && (!mine || e.domain.load(std::memory_order_relaxed) == here) &&
              !e.begun.load(std::memory_order_relaxed) && !e.begun.exchange(true, std::memory_order_acq_rel)) return &e;
        }
        return nullptr;
      };
      const auto help = [&] {
        for (const unsigned v : order_) {
          Entry &e = *voices_[v];
          if (e.parts > 1 && e.domain.load(std::memory_order_relaxed) == here && e.asked.load(std::memory_order_relaxed) < e.parts - 1 &&
              e.asked.fetch_add(1, std::memory_order_acq_rel) < e.parts - 1) {
            e.crew->help();
            return true;
          }
        }
        return false;
      };
      if (!pool_) {
        while (Entry *e = next(false, false)) play(*e);
        return;
      }
      Entry *e;
      while ((e = next(true, true)) || (e = next(true, false))) {   // (the plan left it cores: it need not ask)
        const int d = e->domain.load(std::memory_order_relaxed);
        busy[d].fetch_add(1, std::memory_order_acq_rel);
        play(*e);
        leave(d);
      }
      while (enter(here)) {
        const bool did = help() || ((e = next(false, false)) && (play(*e), true));
        leave(here);
        if (!did) return;
      }
    };
    if (pool_) pool_->each(work, over);
    else work();
  } catch (...) {
    running_ = false;
    throw;
  }
  running_ = false;
  // then mixed in their order, here
  for (auto &ep : voices_) {
    const std::string &id = ep->id;
    const std::vector<float> &out = ep->out;
    if (tap) tap(id, out.data(), L);
    // constant-power pan; the sums are float stores, as the JavaScript's Float32Arrays
    const auto it = levels_.find(id);
    Level lv = it == levels_.end() ? Level{} : it->second;
    const auto [gl, gr] = panGains(lv.gain, lv.pan);
    const double g0s = lv.was ? lv.was->first : lv.gain;   // two microphones' difference: the pan moves what they share
    for (unsigned i = 0; i < ep->side.size(); i++) {
      const double x = ep->side[i] * (g0s + (lv.gain - g0s) * double(i + 1) / L);
      l_[i] = float(double(l_[i]) + x);
      r_[i] = float(double(r_[i]) - x);
    }
    if (lv.was && *lv.was != std::pair{lv.gain, lv.pan}) {   // a fader moved: over this block, so that it doesn't click
      const auto [g0, p0] = *lv.was;
      const auto [l0, r0] = panGains(g0, p0);
      for (unsigned i = 0; i < L; i++) {
        const double x = out[i], f = double(i + 1) / L;
        l_[i] = float(double(l_[i]) + x * (l0 + (gl - l0) * f));
        r_[i] = float(double(r_[i]) + x * (r0 + (gr - r0) * f));
        wet_[i] = float(double(wet_[i]) + x * (g0 + (lv.gain - g0) * f));
      }
      it->second.was = {lv.gain, lv.pan};
      continue;
    }
    if (it != levels_.end()) it->second.was = {lv.gain, lv.pan};
    for (unsigned i = 0; i < L; i++) {
      const double x = out[i];
      l_[i] = float(double(l_[i]) + x * gl);
      r_[i] = float(double(r_[i]) + x * gr);
      wet_[i] = float(double(wet_[i]) + x * lv.gain);
    }
  }
  bus_.run(l_.data(), r_.data(), wet_.data(), L);   // the room, the DC blocker, the gain, the limiter
  // what the voices reported meanwhile, in their order (a report may change what is mixed next: not this block)
  std::vector<std::pair<std::string, std::vector<Report>>> reports;
  for (auto &e : voices_) {
    for (; e->unders; e->unders--) {
      unders++;
      if (onUnder) onUnder(e->id);
    }
    if (!e->reports.empty()) reports.emplace_back(e->id, std::exchange(e->reports, {}));
  }
  if (onReport)
    for (const auto &[id, rs] : reports)
      for (const Report &r : rs) onReport(id, r);
  return {l_.data(), r_.data()};
}

/* -------------------------------- Voice -------------------------------- */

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
  if (!def.rod) return std::nullopt;
  const double p = foot_.value_or(false) ? 1 : pedal_ ? *pedal_ : ui_ ? ui_->num("pedal", 0) : 0;
  const auto [open, press] = *def.rod;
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
    K_ = stepsFor(spec_, ui_->setting(def), fs_, grid_.R);
    P_ = paramsFor(spec_, ui_->setting(def), fs_, K_, grid_.R);
    sendParams();
  }
  void setMic(std::array<double, 2> u) override {
    mic_ = u;
    mk_ = micCell();
    send(GridMic{mk_});
  }
  void clear() override { send(Clear{}); }
  std::vector<double> controlParams() const override { return {P_.begin(), P_.begin() + std::ptrdiff_t(spec_.params.size())}; }
  unsigned maxGrid() const override { return spec_.kernels.gmax(); }

 protected:
  void strike(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    const auto [x, y] = gridPos(u);
    const HitShape &s = *def.hit;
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
    const unsigned max = spec_.kernels.gmax();
    const auto chosen = session_.gridSizeOf(pieceOf());
    const unsigned G = std::max(spec_.coarsest, std::min(max, chosen.value_or(session_.fine ? spec_.fine : spec_.cpu.G))) / (spec_.plate > 0 ? 4 : 1) * (spec_.plate > 0 ? 4 : 1);   // (two plates: each on an even half)
    const double R = (spec_.cpu.R * G) / spec_.cpu.G;
    grid_ = buildGrid(spec_, G, R, ui_->word("shape", ""), ownValues(spec_, ui_->setting(def)));
    fs_ = ui_->num("simRate", NAN);
    K_ = stepsFor(spec_, ui_->setting(def), fs_, R);
    P_ = paramsFor(spec_, ui_->setting(def), fs_, K_, R);
    mic_ = mic;
    frad_ = engine::fingerRadius * R;
    mk_ = micCell();
    if (!pedal_) pedal_ = ui_->num("pedal");
    act_ = rodAt(pedalRates().calm);
  }
  void send(GridMsg m) { audio().to(id, VoiceMsg{std::move(m)}); }
  void sendParams() { send(GridParams{K_, std::vector<double>(P_.begin(), P_.begin() + std::ptrdiff_t(spec_.params.size()))}); }

  const Spec &spec_;
  std::vector<double> P_;
  double frad_ = 2;
  std::uint32_t mk_ = 0;
  std::optional<std::pair<double, double>> act_;
  std::optional<std::array<double, 2>> fpos_;
};

/** A two-head drum by its settings, its head shapes as high as its detail reaches (kHz; 0: it has no such setting). */
struct DrumAsked {
  DrumPhysics drum;
  unsigned detail = 0;
  double fmax;   // of the shapes the page draws
};
DrumAsked drumAsked(const InstrumentDef &def, const Settings &ui, std::optional<unsigned> chosen, bool offline) {
  DrumAsked d{drumPhysics(def.id, ui), 0, def.id == "kick" ? 500.0 : 900.0};
  if (def.detail) {
    const auto [live, fine, least, most] = *def.detail;
    d.detail = std::clamp(chosen.value_or(offline ? fine : live), least, most);
    d.drum.P.fmaxR = std::min(d.drum.P.fmaxR, 1000.0 * d.detail);
  }
  return d;
}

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
  std::shared_ptr<const KickModel> drumModel() const override { return model_; }
  void onReport(const Report &r) override {
    Voice::onReport(r);
    if (!r.asleep && !r.u.empty()) turnPicture(grid_, view.u, view.e, view.turn);   // the stroke's angle
  }
  void call(std::string_view method) override {
    if (method == "setBeater") send(KickBeater{drumPhysics(def.id, *ui_).beater});
    else if (method == "setKickMic") {
      if (model_->lugs) sendModel(false);   // a tom's two mics over the head are the model's (how each mode reaches them)
      sendMic();
    }
  }
  void clear() override { send(Clear{}); }

 protected:
  void strike(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    KickStroke s{drumPhysics(def.id, *ui_).speed * vel.value_or(NAN), 0, nullptr, nullptr, at};
    landing(u, s);
    send(s);
  }
  /** A buried stroke: the foot keeps the beater on the head while the finger is down. */
  void setFinger(bool on, std::array<double, 2> u, double rub) override {
    if (on && !rub) {
      KickStroke s{drumPhysics(def.id, *ui_).speed * 0.8, kickHold(def.id), nullptr, nullptr, std::nullopt};
      landing(u, s);
      send(s);
    } else if (!on) {
      send(KickRelease{});
    }
  }

 private:
  void send(KickMsg m) { audio().to(id, VoiceMsg{std::move(m)}); }
  std::string micName() const { return ui_->word("kmic", kickMicDefault(def.id)); }
  Outside outside() const { return micName() == "front" ? Outside{1, 0} : Outside{0, 1}; }
  void sendMic() {
    const std::string mic = micName();
    send(KickMic{mic, kickOutGain(def.id, mic), outside()});
  }
  /** Build the model for the settings and send it (the sim keeps the motion). */
  void sendModel(bool first) {
    const auto [drum, detail, fmax] = drumAsked(def, *ui_, session_.gridSizeOf(pieceOf()), session_.fine);
    if (def.detail) view.detail = detail;
    const DrumMade made = drumMade(drum.P, fs_, grid_, fmax);
    model_ = made.model;
    constexpr double dmax = 2e-3;   // draw 2 mm of head motion as full scale
    const std::string mic = micName();
    KickModelMsg m{model_, drum.beater, kickOutGain(def.id, mic),
                   KickShow{*made.display, grid_.ix, 1 / (30 * dmax), unsigned(grid_.NN)}, audio().now()};
    if (first) {
      audio().voice(id, m);
      postMix();
      sendMic();
    } else {
      send(m);
    }
  }
  /** Where a stroke at u lands: the modes' weights for its distance from the centre, and its angle's close mic. */
  void landing(std::array<double, 2> u, KickStroke &s) {
    const double turn = std::atan2(u[1], u[0]);
    view.turn = model_->lugs ? 0 : turn;   // (with uneven lugs the picture is the drum's own)
    s.kin = strikeWeights(*model_, hypot(u[0], u[1]), turn);
    s.top = micWeights(*model_, turn);
  }
  std::shared_ptr<const KickModel> model_;
};

/* The bass and the guitar: the hands (voices.hpp), the strings in a sim. */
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
    setup(audio().now());
    postMix();
    busy = false;
    return c == cfg;
  }
  void call(std::string_view method) override {
    if (method == "setPiano") setup(std::nullopt);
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
  void setup(std::optional<double> again) {
    const PianoParams P = pianoPhysics(def.id, *ui_);
    audio().voice(id, PianoSetup{fs_, PIANO_GAIN, P, pianoBoard(P), again});
  }
};

}  // namespace

/* ------------------------------- Session ------------------------------- */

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

std::string Voice::pieceOf() const {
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

Voice *Session::build(const std::string &piece, std::optional<std::string> placed) {
  Settings &s = settingsFor(piece);
  // the offline renderer's placing: the GPU only when asked for (auto: the CPU);
  // the page places by its own Auto
  const bool onGpu = placed ? *placed == "gpu" : s.word("backend", "cpu") == "gpu";
  if (onGpu && !gpu_) throw std::invalid_argument(piece + ": the GPU engine was asked for, but there is no GPU");
  const Piece &k = *resonant::piece(piece);
  const InstrumentDef &def = *instrument(k.inst);
  const bool there = onGpu && !def.cpuOnly;   // (the snare plays on the CPU wherever the rest does)
  const std::string backend = there ? "gpu" : "cpu";
  Voice *v = voice(piece);
  // every build starts a new simulation: the gestures sent ahead that are not due yet are played again on it, in
  // their order, or they would never sound (the page's Auto rebuilds a voice at any time; a slow machine's strokes
  // and notes wait seconds). One whose start came before the build (a note's release) finds nothing to end; but
  // what is on the CPU rings on through it (StringSim::rebuild, KickSim::rebuild, GridSim::rebuild).
  std::vector<Gesture> ahead = v ? v->takeAhead(audio_.now()) : std::vector<Gesture>{};
  if (!v || v->backend != backend) {
    if (v) v->drop();
    std::unique_ptr<Voice> made;
    const std::string id = "v" + std::to_string(++vid_);
    if (there) made = gpu_->make(id, def, *this);
    else if (def.kind == "grid") made = std::make_unique<GridVoice>(id, def, *this, *spec(def.id));
    else if (def.kind == "kick") made = std::make_unique<KickVoice>(id, def, *this);
    else if (def.kind == "strings") made = std::make_unique<StringVoice>(id, def, *this);
    else if (def.kind == "piano") made = std::make_unique<PianoVoice>(id, def, *this);
    else throw std::invalid_argument("no voice for " + def.kind);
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
      if (d.model->wires) KickEngine().setModel(d.model);   // (its wires stilled: KickEngine::settle)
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

Voice *Session::play(const std::string &piece, double vel, std::optional<double> at, std::optional<std::array<double, 2>> where) {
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

/** A piece's physical values kept, each number under its own name (resonant/physics.hpp). */
static void putPhysics(const InstrumentDef &def, Settings &s, const Json &values) {
  for (const auto &[k, v] : values.object()) {
    const PhysicsField &f = *physicsField(def, k);
    if (f.count == 1) s.set(physicsKey(f, 0), v.number());
    else
      for (std::size_t i = 0; i < f.count; i++) s.set(physicsKey(f, i), v.array().at(i).number());
  }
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

/* ------------------------------- Offline ------------------------------- */

namespace {
constexpr unsigned BLOCK = 128;           // samples the mixer renders at a time, as the worklet does
constexpr unsigned CHUNK = 8 * BLOCK;     // samples between event deliveries
constexpr unsigned MARGIN = 256;
constexpr unsigned LEAD = 2 * MARGIN;     // events go to the voices this many samples before their chunk
constexpr unsigned PASSES = 16;           // GPU ticks a chunk at most (each after the last's batches are delivered)
}  // namespace

Offline::Offline(double rate, std::uint32_t seed, GpuHost *gpu, bool wire)
    : gpu_(gpu),
      rate_(rate),
      mixer_(rate, [this] { return double(n_) / rate_; }),
      wire_(wire ? loopback(mixer_) : nullptr),
      session_(wire_ ? *wire_ : static_cast<Audio &>(mixer_), seed, gpu) {
  session_.fine = true;
}
Offline::~Offline() = default;

struct Offline::Run {
  Json score;                  // kept: events points into it
  std::deque<Json> added;      // events put in while stepping
  std::vector<const Json *> events;
  std::vector<std::string> pieces;
  std::size_t total = 0, next = 0;
  std::size_t chunkEnd = 0;    // where the chunk advance() last handed out events for ends
  std::size_t base = 0;        // the output's first sample (a step's: where it began)
  bool open = false;           // stepping: no end
  unsigned pass = 0;   // GPU ticks this chunk, less one
  Result out;
  std::vector<double> watch;   // observe's times (s), sorted, and the next to take
  std::size_t watched = 0;
  std::vector<std::string> watchPieces;
  struct Wanted {
    double t;
    std::string piece;
  };
  std::vector<Wanted> inspect;        // inspect's, not yet sent to their sims (in time order)
  std::vector<std::string> inspecting;   // the pieces whose sims have some
};

void Offline::observe(std::vector<double> times, std::vector<std::string> pieces) {
  for (double t : times)
    if (!(t >= 0)) throw std::invalid_argument("observe: a time is a number of seconds, 0 or more");
  std::sort(times.begin(), times.end());
  watchTimes_ = std::move(times);
  watchPieces_ = std::move(pieces);
}

void Offline::inspect(std::vector<double> times, std::vector<std::string> pieces) {
  for (double t : times)
    if (!(t >= 0)) throw std::invalid_argument("inspect: a time is a number of seconds, 0 or more");
  for (double t : times) inspectTimes_.emplace_back(t, pieces);
}

// the states wanted before `before` (s) to their pieces' sims (a chunk ahead: a sim works at most a few blocks ahead)
void Offline::sendInspections(double before) {
  Run &R = *run_;
  while (!R.inspect.empty() && R.inspect.front().t < before) {
    const Run::Wanted w = R.inspect.front();
    R.inspect.erase(R.inspect.begin());
    Voice *v = session_.voice(w.piece);
    if (!v) continue;
    auto *sim = dynamic_cast<Sim *>(mixer_.source(v->id));
    if (!sim) continue;   // on the GPU now (rebuilt there): none to take
    sim->inspect(w.t);
    if (std::find(R.inspecting.begin(), R.inspecting.end(), w.piece) == R.inspecting.end()) R.inspecting.push_back(w.piece);
  }
}

void Offline::collectInspections() {
  Run &R = *run_;
  for (const std::string &p : R.inspecting) {
    Voice *v = session_.voice(p);
    auto *sim = v ? dynamic_cast<Sim *>(mixer_.source(v->id)) : nullptr;
    if (!sim) continue;
    for (Inspection &s : sim->taken()) R.out.inspections.push_back({p, std::move(s)});
  }
}

void Offline::inspectMore(std::vector<double> times, std::vector<std::string> pieces) {
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  Run &R = *run_;
  for (const std::string &p : pieces)
    if (std::find(R.pieces.begin(), R.pieces.end(), p) == R.pieces.end()) throw std::invalid_argument("inspect: " + p + " is not in the score");
  for (double t : times)
    if (!(t >= now())) throw std::invalid_argument("inspect: a time is now or later");
  for (const std::string &p : pieces.empty() ? R.pieces : pieces) {
    Voice *v = session_.voice(p);
    if (!v || !dynamic_cast<Sim *>(mixer_.source(v->id)))
      throw std::invalid_argument("inspect: " + p + " is not simulating on the CPU here (its own state is the CPU's voices')");
    for (double t : times) R.inspect.push_back({t, p});
  }
  std::stable_sort(R.inspect.begin(), R.inspect.end(), [](const Run::Wanted &a, const Run::Wanted &b) { return a.t < b.t; });
  sendInspections(double(std::max(R.chunkEnd, std::size_t(n_)) + CHUNK + LEAD) / rate_);
}

// the pictures due by the end of the block just mixed (a time in a block: taken at its end), or all left (end)
void Offline::snap(bool end) {
  Run &R = *run_;
  while (R.watched < R.watch.size() && (end || R.watch[R.watched] * rate_ < double(n_))) {
    const double t = R.watch[R.watched++];
    for (const std::string &p : R.watchPieces.empty() ? R.pieces : R.watchPieces) {
      Voice *v = session_.voice(p);
      if (!v) continue;
      R.out.snapshots.push_back({t, p, v->grid().NN ? v->grid().G : 0u, v->view, v->backend});
    }
  }
}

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
  if (auto f = e.num("from")) g.from = int(*f);
  g.slide = e.truthy("slide");
  g.semis = e.num("semis").value_or(0);
  g.vib = e.num("vib").value_or(0);
  if (const Json *fr = e.get("frets"); fr && fr->isArray())
    for (const Json &f : fr->array()) g.frets.push_back(f.isNumber() ? std::optional<int>(int(f.number())) : std::nullopt);
  g.up = e.truthy("up");
  g.mute = e.truthy("mute");
  g.name = e.str("name").value_or("");
  g.which = e.str("which").value_or("");
  return g;
}

void Offline::apply(const Json &e) {
  const std::string piece = e.str("piece").value_or("");
  const std::optional<double> at = e.num("t");
  if (const Json *set = e.get("set")) return session_.set(piece, *set, at);
  const auto off = [&](std::array<double, 2> u) {   // nothing would sound: the spot misses the instrument (as it is shaped now)
    char why[160];
    std::snprintf(why, sizeof why, "the %s at %g s lands off the %s: [%g, %g] (the centre is [0, 0], the rim 1 from it)",
                  e.str("gesture").value_or("").c_str(), at.value_or(0), piece.c_str(), u[0], u[1]);
    throw std::invalid_argument(why);
  };
  if (e.str("gesture") == "strike" && !e.get("u")) {
    std::optional<std::array<double, 2>> where;
    if (const Json *w = e.get("where"); w && w->isArray()) where = std::array<double, 2>{w->array().at(0).number(), w->array().at(1).number()};
    if (!session_.play(piece, e.num("vel").value_or(1), at, where) && where) off(*where);
    return;
  }
  Gesture g = gestureOf(e, at);
  if (g.gesture == "strike" && !g.vel) g.vel = 1;   // as without u
  // an exact spot may be a little over the edge (a stick still catches it), but not off the instrument
  if (g.gesture == "strike" || (g.gesture == "press" && g.on)) {
    const Voice *v = session_.voice(piece);
    if (v && !v->busy && !v->insideAt(g.u) && !v->insideAt({0.95 * g.u[0], 0.95 * g.u[1]})) off(g.u);
  }
  session_.perform(piece, g);
}

Offline::Result Offline::render(const Json &score, bool stems) {
  const FloatMode mode;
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

void Offline::start(const Json &scoreIn, bool stems) {
  const FloatMode mode;
  Session &s = session_;
  run_ = std::make_unique<Run>();
  Run &R = *run_;
  R.score = scoreIn;
  const Json &score = R.score;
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
        else if (key == "physics") putPhysics(*instrument(piece(p)->inst), st, v);
        else st.set(key, valueOf(v));
      }
  }
  if (mixer_.threads() > 1) mixer_.beside(s.drumsAhead(pieces));
  for (const std::string &p : pieces)
    if (!s.build(p)) throw std::runtime_error(p + ": could not build its voice");
  s.postMaster();
  const double last = events.empty() ? 0 : events.back()->num("t").value_or(0);
  const auto seconds = score.num("seconds");
  const double length = seconds ? *seconds : last + score.num("tail").value_or(2);
  if (!(length >= 0 && length <= 2 * 86400.0)) throw std::invalid_argument("the score is too long: " + std::to_string(length) + " s");
  const std::size_t total = std::size_t(std::ceil(length * rate_));
  R.total = total;
  R.events = std::move(events);
  R.pieces = pieces;
  for (const std::string &p : watchPieces_)
    if (std::find(pieces.begin(), pieces.end(), p) == pieces.end()) throw std::invalid_argument("observe: " + p + " is not in the score");
  R.watch = std::exchange(watchTimes_, {});
  R.watchPieces = std::exchange(watchPieces_, {});
  for (auto &[t, which] : std::exchange(inspectTimes_, {}))
    for (const std::string &p : which.empty() ? pieces : which) {
      if (std::find(pieces.begin(), pieces.end(), p) == pieces.end()) throw std::invalid_argument("inspect: " + p + " is not in the score");
      Voice *v = s.voice(p);
      if (!v || !dynamic_cast<Sim *>(mixer_.source(v->id)))
        throw std::invalid_argument("inspect: " + p + " is not simulating on the CPU here (its own state is the CPU's voices')");
      R.inspect.push_back({t, p});
    }
  std::stable_sort(R.inspect.begin(), R.inspect.end(), [](const Run::Wanted &a, const Run::Wanted &b) { return a.t < b.t; });
  R.out = Result{std::vector<float>(total), std::vector<float>(total), {}, rate_, 0, {}, {}};
  Result &out = R.out;
  R.base = n_;
  if (stems) {
    for (const std::string &p : pieces) out.stems[p].assign(total, 0.0f);
    // each voice's samples into its piece's stem, where the output's block is (n_, from the output's start)
    mixer_.tap = [this, &s, &R](const std::string &id, const float *x, unsigned L) {
      for (const std::string &p : s.pieces())
        if (Voice *v = s.voice(p); v && v->id == id) {
          auto it = R.out.stems.find(p);
          const std::size_t at = n_ - R.base;
          if (it == R.out.stems.end() || at >= it->second.size()) return;
          const std::size_t m = std::min<std::size_t>(L, it->second.size() - at);
          std::copy_n(x, m, it->second.begin() + std::ptrdiff_t(at));
          return;
        }
    };
  }
}

bool Offline::advance() {
  const FloatMode mode;
  Run &R = *run_;
  if (n_ >= R.total) return false;
  // the events due by the end of this chunk (and a little beyond), with their times; then every GPU voice's batch
  R.chunkEnd = n_ + CHUNK;
  sendInspections(double(n_ + 2 * CHUNK + LEAD) / rate_);   // a chunk ahead of the sims
  while (R.next < R.events.size() && R.events[R.next]->num("t").value_or(0) * rate_ < double(n_ + CHUNK + LEAD)) apply(*R.events[R.next++]);
  R.pass = 0;
  if (gpu_) session_.tick(clock());
  return true;
}

void Offline::open(const Json &score, bool stems) {
  const FloatMode mode;
  start(score, stems);
  Run &R = *run_;
  R.open = true;
  R.total = std::numeric_limits<std::size_t>::max();
  R.out.left.clear();
  R.out.right.clear();
  for (auto &[p, x] : R.out.stems) x.clear();
}

bool Offline::stepping() const { return run_ && run_->open; }

double Offline::horizon() const {
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  // past the chunk handed out (its events were due before its end and a lead beyond)
  return double(std::max<std::size_t>(run_->chunkEnd, n_) + LEAD) / rate_;
}

Offline::Result Offline::step(std::size_t samples) {
  const FloatMode mode;
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  Run &R = *run_;
  const std::size_t L = (samples + BLOCK - 1) / BLOCK * BLOCK;
  R.base = n_;
  R.out.left.assign(L, 0.0f);
  R.out.right.assign(L, 0.0f);
  for (auto &[p, x] : R.out.stems) x.assign(L, 0.0f);
  const std::size_t end = n_ + L;
  while (n_ < end) {
    if (n_ >= R.chunkEnd) {   // a chunk starts: its events, the GPU's batches (as render)
      advance();
      while (gpu_ && gpu_->reading()) {
        if (!gpu_->settle()) throw std::runtime_error("the GPU did not finish a batch");
        if (!again()) break;
      }
    }
    if (gpu_ && !gpu_->errors().empty()) throw std::runtime_error("the engine failed: " + gpu_->errors().front());
    const std::size_t stop = std::min(end, R.chunkEnd);
    while (n_ < stop) {
      const auto [l, r] = mixer_.render(BLOCK);
      std::copy_n(l, BLOCK, R.out.left.begin() + std::ptrdiff_t(n_ - R.base));
      std::copy_n(r, BLOCK, R.out.right.begin() + std::ptrdiff_t(n_ - R.base));
      n_ += BLOCK;
      snap();
      collectInspections();
    }
  }
  const auto order = [&](const std::string &p) { return std::find(R.pieces.begin(), R.pieces.end(), p) - R.pieces.begin(); };
  std::stable_sort(R.out.inspections.begin(), R.out.inspections.end(), [&](const Inspected &a, const Inspected &b) {
    return a.state.t != b.state.t ? a.state.t < b.state.t : order(a.piece) < order(b.piece);
  });
  Result out = R.out;   // the step's samples, the pictures and states it passed; the stems' buffers stay
  R.out.snapshots.clear();
  R.out.inspections.clear();
  out.unders = mixer_.unders;
  return out;
}

void Offline::add(Json e) {
  const FloatMode mode;
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  Run &R = *run_;
  const std::string piece = e.str("piece").value_or("");
  if (std::find(R.pieces.begin(), R.pieces.end(), piece) == R.pieces.end())
    throw std::invalid_argument("no piece " + piece + " in this render (pieces come from the score it opened with)");
  const double t = e.num("t").value_or(now());
  if (t < now()) throw std::invalid_argument("an event at " + std::to_string(t) + " s is in the past (now " + std::to_string(now()) + " s)");
  if (!e.num("t")) {   // no time: now
    Json::Object o = e.object();
    o.emplace_back("t", t);
    e = Json(std::move(o));
  }
  R.added.push_back(std::move(e));
  const Json *p = &R.added.back();
  // handed out already for its chunk: to its voice now, with its time; else in its place among those to come
  if (t * rate_ < double(R.chunkEnd + LEAD)) return apply(*p);
  const auto at = std::upper_bound(R.events.begin() + std::ptrdiff_t(R.next), R.events.end(), t,
                                   [](double x, const Json *ev) { return x < ev->num("t").value_or(0); });
  R.events.insert(at, p);
}

void Offline::observeMore(std::vector<double> times, std::vector<std::string> pieces) {
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  Run &R = *run_;
  for (const std::string &p : pieces)
    if (std::find(R.pieces.begin(), R.pieces.end(), p) == R.pieces.end()) throw std::invalid_argument("observe: " + p + " is not in the score");
  for (double t : times)
    if (!(t >= now())) throw std::invalid_argument("observe: a time is now or later");
  if (R.watched < R.watch.size() && R.watchPieces != pieces)
    throw std::invalid_argument("observe: other pieces while earlier times are still to come");
  R.watchPieces = std::move(pieces);
  R.watch.insert(R.watch.end(), times.begin(), times.end());
  std::sort(R.watch.begin() + std::ptrdiff_t(R.watched), R.watch.end());
}

std::optional<Offline::Snapshot> Offline::look(const std::string &piece) {
  Voice *v = session_.voice(piece);
  if (!v) return std::nullopt;
  return Snapshot{now(), piece, v->grid().NN ? v->grid().G : 0u, v->view, v->backend};
}

Clock Offline::clock() const { return {true, double(n_) / rate_, rate_, (CHUNK + MARGIN) / rate_, 4096}; }

bool Offline::again() {
  const FloatMode mode;
  // a batch cut short (at an event that must wait for the next) leaves its voice behind: tick again (a voice as
  // far ahead as it wants sends nothing)
  Run &R = *run_;
  if (!gpu_ || ++R.pass >= PASSES) return false;
  session_.tick(clock());
  return true;
}

void Offline::mix() {
  const FloatMode mode;
  Run &R = *run_;
  if (gpu_ && !gpu_->errors().empty()) throw std::runtime_error("the engine failed: " + gpu_->errors().front());
  const std::size_t end = std::min<std::size_t>(R.total, n_ + CHUNK);
  while (n_ < end) {
    const auto [l, r] = mixer_.render(BLOCK);
    const std::size_t m = std::min<std::size_t>(BLOCK, R.total - n_);
    std::copy_n(l, m, R.out.left.begin() + std::ptrdiff_t(n_));
    std::copy_n(r, m, R.out.right.begin() + std::ptrdiff_t(n_));
    n_ += BLOCK;
    snap();
    collectInspections();
  }
}

Offline::Result Offline::finish() {
  const FloatMode mode;
  snap(true);   // times at or past the end: the pictures as the render ends
  collectInspections();
  {   // in time order, then the pieces' order
    Run &R = *run_;
    const auto order = [&](const std::string &p) { return std::find(R.pieces.begin(), R.pieces.end(), p) - R.pieces.begin(); };
    std::stable_sort(R.out.inspections.begin(), R.out.inspections.end(), [&](const Inspected &a, const Inspected &b) {
      return a.state.t != b.state.t ? a.state.t < b.state.t : order(a.piece) < order(b.piece);
    });
  }
  mixer_.tap = nullptr;
  Result out = std::move(run_->out);
  out.unders = mixer_.unders;
  run_.reset();
  return out;
}

}  // namespace resonant
