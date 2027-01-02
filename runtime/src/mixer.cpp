// The mix (resonant/session.hpp Mixer).
#include "resonant/floatmode.hpp"
#include "resonant/session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "resonant/pmath.hpp"

namespace resonant {

namespace {
template <class... F>
struct overloaded : F... {
  using F::operator()...;
};
template <class... F>
overloaded(F...) -> overloaded<F...>;
}  // namespace

double masterGain(double vol) { return 0.4 + 4 * pm::pow(vol, 2); }

std::pair<double, double> panGains(double gain, double pan) {
  const double a = ((pan + 1) * std::numbers::pi) / 4;
  return {gain * pm::cos(a) * std::numbers::sqrt2, gain * pm::sin(a) * std::numbers::sqrt2};
}

Mixer::Mixer(double rate, std::function<double()> now) : rate_(rate), now_(std::move(now)), bus_(rate) {}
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
void Mixer::room(const std::optional<RoomSpec> &r) {
  before_ = std::move(room_);
  if (r) room_ = std::make_unique<Room>(*r, rate_);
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
                   const Spec *pickup = spec(s.pickup);
                   if (!pickup) throw std::invalid_argument("no instrument " + s.pickup);
                   add(id, std::make_unique<Ring>(host(), *pickup, [this, e] {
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
                 [&](const DrumModelMsg &s) {   // built again: the drum there rings on
                   if (auto *was = dynamic_cast<DrumSim *>(e->src.get())) was->rebuild(s);
                   else add(id, std::make_unique<DrumSim>(post, s, host()));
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
                 [&](const DrumMsg &g) {
                   if (auto *x = dynamic_cast<DrumSim *>(s)) x->onMessage(g);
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
    if (room_) {   // (a piece that moves: out of where it was and into where it is)
      const auto [g0, p0] = lv.was.value_or(std::pair{lv.gain, lv.pan});
      if (p0 == lv.pan) room_->hear(out.data(), g0, lv.gain, lv.pan, L);
      else room_->hear(out.data(), g0, 0, p0, L), room_->hear(out.data(), 0, lv.gain, lv.pan, L);
    }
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
      }
      it->second.was = {lv.gain, lv.pan};
      continue;
    }
    if (it != levels_.end()) it->second.was = {lv.gain, lv.pan};
    for (unsigned i = 0; i < L; i++) {
      const double x = out[i];
      l_[i] = float(double(l_[i]) + x * gl);
      r_[i] = float(double(r_[i]) + x * gr);
    }
  }
  if (room_) room_->run(l_.data(), r_.data(), L);
  if (before_) {
    std::vector<float> l(L), r(L);
    before_->run(l.data(), r.data(), L);
    for (unsigned i = 0; i < L; i++) {
      const double f = 1 - double(i + 1) / L;
      l_[i] = float(double(l_[i]) + l[i] * f), r_[i] = float(double(r_[i]) + r[i] * f);
    }
    before_.reset();
  }
  bus_.run(l_.data(), r_.data(), L);   // the DC blocker, the gain, the limiter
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

}  // namespace resonant
