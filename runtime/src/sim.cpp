// The simulating voices (src/cpu/sim.js, src/engine/sleep.js), in the JavaScript's order of operations.
#include "resonant/sim.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "resonant/grid.hpp"
#include "resonant/pmath.hpp"

namespace resonant {

namespace {
double jsRound(double x) { return std::floor(x + 0.5); }
double nowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
template <class... F>
struct Visit : F... {
  using F::operator()...;
};
template <class... F>
Visit(F...) -> Visit<F...>;
}  // namespace

double peakOf(std::span<const float> x) {
  double p = 0;
  for (float v : x) p = std::max(p, double(std::fabs(v)));
  return p;
}

/* ------------------------------ Sim ------------------------------ */

Sim::Sim(Post post, double fs, Host host)
    : post_(std::move(post)), fs_(fs), host_(std::move(host)), rs_(fs, host_.rate), fifo_(FIFO, 0.0f) {}

void Sim::setRate(double fs) {
  if (fs == fs_) return;
  fs_ = fs;
  rs_.setRates(fs, host_.rate);
  fn_ = 0;
  rated(fs);
}

int Sim::delayFor(std::optional<double> at) const {
  if (!at) return 0;
  return int(std::max(0.0, jsRound((*at - host_.now() - fn_ / host_.rate) * fs_)));
}

/* ------------------------------ Ring ------------------------------ */

Ring::Ring(Host host, Setup d, std::function<void()> under)
    : host_(std::move(host)), d_(std::move(d)), under_(std::move(under)), gain_(d_.gain) {}

void Ring::amp(const AmpKnobs &k) {
  if (k.tone) d_.knobs.tone = k.tone;
  if (k.drive) d_.knobs.drive = k.drive;
  if (k.mid) d_.knobs.mid = k.mid;
  if (k.inGain) d_.knobs.inGain = k.inGain;
  if (amp_) amp_->set(k);
}

void Ring::gain(double g) {
  gain_ = g;
  if (pick_) pick_->set(d_.pickup->pickup, float(pickupGain(d_.pickup->pickup, d_.pickup->gain, REF_RATE, fs_) * gain_));
  if (amp_) amp_->set({}, gain_);
}

void Ring::samples(std::span<const float> s, double fs) {
  fed_ = true;
  // pickup or amp, gain, to the output rate
  if (fs != fs_) {
    const double rate = host_.rate;
    fs_ = fs;
    if (rs_) rs_->setRates(fs, rate);
    else rs_ = std::make_unique<Resampler>(fs, rate);
    if (d_.pickup) {
      const float g = float(pickupGain(d_.pickup->pickup, d_.pickup->gain, REF_RATE, fs) * gain_);
      if (pick_) pick_->set(d_.pickup->pickup, g);
      else pick_ = std::make_unique<Pickup>(d_.pickup->pickup, g);
    }
    if (d_.amp) {
      if (!amp_ || ampFs_ != fs) {
        amp_ = std::make_unique<StringAmp>(fs, *d_.amp);
        ampFs_ = fs;
      }
      amp_->set(d_.knobs, gain_);
    }
  }
  x_.assign(s.begin(), s.end());
  if (pick_) pick_->run(x_.data(), unsigned(x_.size()));
  else if (amp_) amp_->run(x_.data(), unsigned(x_.size()));
  else if (gain_ != 1)
    for (float &v : x_) v = float(double(v) * gain_);
  y_.clear();
  rs_->push(x_.data(), x_.size(), y_);
  for (float v : y_) {
    ring_[w_] = v;
    w_ = (w_ + 1) & (RING - 1);
  }
  n_ = std::min<unsigned>(RING, n_ + unsigned(y_.size()));
}

void Ring::mixInto(float *mix, unsigned L) {
  // the samples ran out mid-stream (not just before the first): the sender should work further ahead
  const double now = host_.now();
  if (fed_ && n_ < L && now - underAt_ > 0.25) {
    underAt_ = now;
    if (under_) under_();
  }
  const unsigned m = std::min(L, n_);
  for (unsigned i = 0; i < m; i++) {
    mix[i] += ring_[r_];
    r_ = (r_ + 1) & (RING - 1);
  }
  n_ -= m;
}

/* ------------------------------ Sim ------------------------------ */

void Sim::mixInto(float *mix, unsigned L) {
  if (!ready()) return;
  const double t0 = nowMs();
  if (asleep_ && fn_ == 0) {   // costs nothing
    audioMs_ += (L / host_.rate) * 1000;
    if (++blocks_ % VIS_BLOCKS == 0) {
      report(L);
      busyMs_ = audioMs_ = 0;
    }
    return;
  }
  // asleep (now or within this block): nothing more is simulated; what is queued plays out, the rest is silence
  while (fn_ < L && !asleep_) {
    const unsigned n = unsigned(std::max(16.0, std::ceil(((L - fn_) * fs_) / host_.rate) + 4));
    const std::span<const float> x = produce(n);
    // silent for a while and nothing pushing it: stop simulating until a message wakes it
    quiet_ = quietAfter(quiet_, peakOf(x.first(n)), n / fs_, pushing());
    if (quiet_ > SLEEP_AFTER) asleep_ = true;
    y_.clear();
    rs_.push(x.data(), n, y_);
    for (std::size_t i = 0; i < y_.size(); i++) fifo_[(fr_ + fn_ + i) & (FIFO - 1)] = y_[i];
    fn_ += unsigned(y_.size());
  }
  const unsigned m = std::min(L, fn_);
  for (unsigned i = 0; i < m; i++) mix[i] += fifo_[(fr_ + i) & (FIFO - 1)];
  fr_ = (fr_ + m) & (FIFO - 1);
  fn_ -= m;
  busyMs_ += nowMs() - t0;
  audioMs_ += (L / host_.rate) * 1000;
  if (++blocks_ % VIS_BLOCKS == 0) {
    report(L);
    busyMs_ = audioMs_ = 0;
  }
}

/* ------------------------------ GridSim ------------------------------ */

namespace {
const Spec &specOf(const std::string &id) {
  const Spec *s = spec(id);
  if (!s) throw std::invalid_argument("no instrument " + id);
  return *s;
}
float gainAt(const Spec &spec, double fs) { return float(pickupGain(spec.pickup, spec.gain, REF_RATE, fs)); }
}  // namespace

GridSim::GridSim(Post post, const GridSetup &d, Host host)
    : Sim(std::move(post), d.fs, std::move(host)),
      spec_(specOf(d.inst)),
      core_(spec_),
      K_(d.K),
      pickup_(spec_.pickup, gainAt(spec_, d.fs)),
      obuf_(1024),
      cfg_(d.cfg) {
  core_.setup(buildGrid(spec_, d.G, d.R, d.shape));
  // a plate coupling with no modes to wait for (the hi-hat): the stretching crash needs only the mask
  if (spec_.coupling == CouplingKind::stretch && !spec_.modal.on) core_.setStress(nullptr);
  ex_.frad = d.frad;
  ex_.mk = d.mk;
  if (d.actZ) ex_.act.z = *d.actZ;
  if (d.actV) ex_.act.v = *d.actV;
  if (d.actT) ex_.act.T = *d.actT;
  if (d.actW) ex_.act.w = *d.actW;
}

void GridSim::rated(double fs) { pickup_.set(spec_.pickup, gainAt(spec_, fs)); }

bool GridSim::pushing() const {
  const Actuator &a = ex_.act;
  return !ex_.hits.empty() || ex_.finger || ex_.rub > 1e-3 || std::fabs(a.z - a.T) > 1e-6 || std::fabs(a.v) > 1e-6;
}

void GridSim::onMessage(const GridMsg &msg) {
  if (!std::holds_alternative<GridModes>(msg) && !std::holds_alternative<GridParams>(msg)) wake();
  std::visit(
      Visit{
          [&](const GridModes &d) {
            if (d.cfg != cfg_) return;   // for an older configuration
            auto m = std::make_unique<ModalEngine>(spec_);
            m->setModes(d.modes, core_.grid(), d.ops, d.airy);
            core_.setStress(d.airy.get());
            if (!P_.empty()) m->setParams(P_.data(), K_, fs_);
            m->setMic(int(ex_.mk));
            modal_ = std::move(m);
            airy_ = d.airy;
          },
          [&](const GridParams &d) {
            const bool stepsChanged = d.K != K_;
            if (stepsChanged) {   // step count changed: keep the motion of both engines
              const double ratio = double(d.K) / K_;
              const auto c = core_.cur(), p = core_.prev();
              const std::vector<float> cur(c.begin(), c.end());
              std::vector<float> prev(p.begin(), p.end());
              retime(cur.data(), prev.data(), prev.data(), cur.size(), ratio);
              std::map<std::string, std::vector<float>> carries;
              const Grid &g = core_.grid();
              for (const ModalCarry &mc : spec_.modal.carries) {
                if (mc.op != "L") continue;
                std::vector<float> out(g.NN);
                gridLaplacian(g.G, g.ix.data(), g.ix.size(), (mc.ofPrev ? prev : cur).data(), out.data(), g.NN);
                carries[mc.name] = std::move(out);
              }
              core_.setState(cur, prev, carries);
              if (modal_) modal_->retime(ratio);
              K_ = d.K;
            }
            rampTo(ex_, spec_, d.P.data(), P_.empty() ? nullptr : P_.data(), fs_, stepsChanged);
            P_ = d.P;
            if (modal_) modal_->setParams(P_.data(), K_, fs_);
          },
          [&](const GridHit &d) {
            Hit h = d.h;
            h.startS = ex_.samp + delayFor(d.at);
            addHit(ex_, h);
          },
          [&](const GridFinger &d) {
            ex_.finger = d.on;
            ex_.fpos[0] = d.pos[0];
            ex_.fpos[1] = d.pos[1];
            if (d.rub != 0) ex_.rub = std::max(ex_.rub, d.rub);
          },
          [&](const GridMic &d) {
            ex_.mk = d.mk;
            if (modal_) modal_->setMic(int(d.mk));
          },
          [&](const GridAct &d) {   // the hi-hat pedal: new target and rate
            if (d.z) ex_.act.z = *d.z;
            if (d.v) ex_.act.v = *d.v;
            if (d.T) ex_.act.T = *d.T;
            if (d.w) ex_.act.w = *d.w;
          },
          [&](const Clear &) {
            core_.reset();
            if (modal_) modal_->reset();
          },
      },
      msg);
}

std::span<const float> GridSim::produce(unsigned n) {
  const auto x = step(n);
  if (x.size() > obuf_.size()) obuf_.assign(2 * x.size(), 0.0f);
  std::copy(x.begin(), x.end(), obuf_.begin());
  pickup_.run(obuf_.data(), unsigned(x.size()));
  return {obuf_.data(), x.size()};
}

std::span<const float> GridSim::step(unsigned L) {
  ModalEngine *m = modal_ && modal_->ready() ? modal_.get() : nullptr;
  if (engine_ == "modal" && (!m || needsGrid(spec_, P_.data(), ex_, L))) {
    if (m) {
      const GridState s = m->toGrid();
      core_.setState(s.cur, s.prev, s.carries, s.e);
    }
    engine_ = "grid";
    since_ = 0;
  }
  if (engine_ == "grid") {
    const auto out = core_.run(L, P_.data(), ex_, K_, fs_);
    gridRan_ = true;
    since_ += L / fs_;
    if (m && canUseModes(spec_, P_.data(), core_.grid(), ex_, core_.cur().data(), core_.prev().data(), since_, L,
                         m->ctx())) {
      m->fromGrid(core_.cur().data(), core_.prev().data());
      m->setGlow(core_.energy().data());
      engine_ = "modal";
    }
    return out;
  }
  const auto out = m->run(L, ex_);
  advance(ex_, L, fs_);
  return out;
}

void GridSim::report(unsigned L) {
  Report r;
  r.load = load();
  if (asleep_) {
    r.asleep = true;
    r.engine = "asleep";
    post_(r);
    return;
  }
  if (engine_ == "modal") {
    const auto [u, e] = modal_->field(pm::exp((-double(VIS_BLOCKS) * L) / (engine::glowTime * host_.rate)));
    r.u.assign(u.begin(), u.end());
    r.e.assign(e.begin(), e.end());
  } else {
    const auto u = core_.cur(), e = core_.energy();
    r.u.assign(u.begin(), u.end());
    r.e.assign(e.begin(), e.end());
  }
  r.engine = gridRan_ ? "grid" : engine_;
  r.modes = modal_ ? modal_->count() : 0;
  gridRan_ = false;   // report the grid if it ran at all since the last report
  post_(r);
}

/* ------------------------------ KickSim ------------------------------ */

KickSim::KickSim(Post post, const KickModelMsg &d, Host host) : Sim(std::move(post), d.model->fs, std::move(host)) {
  onMessage(d);
}

bool KickSim::pushing() const { return kick_.beaterState().first > 0 || !due_.empty(); }

void KickSim::onMessage(const KickMsg &msg) {
  if (!std::holds_alternative<KickModelMsg>(msg)) wake();
  std::visit(Visit{
                 [&](const KickModelMsg &d) {
                   setRate(d.model->fs);
                   kick_.setModel(d.model);
                   if (d.beater) kick_.setBeater(*d.beater);
                   if (d.gain) gain_ = *d.gain;
                   display_ = d.display;
                   disp_.assign(d.display.NN, 0.0f);
                   glow_.assign(d.display.NN, 0.0f);
                   dispU_.assign(d.display.ix.size(), 0.0f);
                 },
                 [&](const KickStroke &d) {
                   if (d.at && delayFor(d.at) > 0) {
                     due_.push_back({delayFor(d.at), d});
                     return;
                   }
                   strike(d);
                 },
                 [&](const KickRelease &) { kick_.release(); },
                 [&](const KickBeater &d) { kick_.setBeater(d.beater); },
                 [&](const KickMic &d) {
                   mic_ = d.mic;
                   gain_ = d.gain;
                   if (d.outside) kick_.setOutside(*d.outside);
                 },
                 [&](const Clear &) { kick_.reset(); },
             },
             msg);
}

void KickSim::strike(const KickStroke &s) {
  if (s.kin) kick_.setKin(*s.kin);
  if (s.top) kick_.setTop(*s.top);
  kick_.stroke(s.v, s.hold);
}

std::span<const float> KickSim::produce(unsigned n) {
  if (buf_.size() < n) buf_.assign(std::max(n, 1024u), 0.0f);
  float *x = buf_.data();
  const double g = gain_;
  std::stable_sort(due_.begin(), due_.end(), [](const Due &a, const Due &b) { return a.n < b.n; });
  for (unsigned done = 0;;) {
    if (!due_.empty() && due_.front().n <= int(done)) {
      const KickStroke s = due_.front().s;
      due_.erase(due_.begin());
      strike(s);
      continue;
    }
    const unsigned until = due_.empty() ? n : unsigned(std::min<int>(int(n), due_.front().n));
    if (until > done) {
      const auto o = kick_.run(until - done);
      const auto y = mic_ == "inside" ? o.first : o.second;   // front and close mics share the outside channel
      for (unsigned i = 0; i < until - done; i++) x[done + i] = float(y[i] * g);
      done = until;
    }
    if (done >= n) break;
  }
  for (Due &s : due_) s.n -= int(n);
  return {x, n};
}

void KickSim::report(unsigned L) {
  Report r;
  r.load = load();
  if (asleep_) {
    r.asleep = true;
    r.engine = "asleep";
    post_(r);
    return;
  }
  // the batter from its low modes, scaled for drawing; glow = recent peak
  const KickShow &D = display_;
  kick_.field(D.display, dispU_);
  const double dec = pm::exp((-double(VIS_BLOCKS) * L) / (engine::glowTime * host_.rate));
  std::fill(disp_.begin(), disp_.end(), 0.0f);
  for (std::size_t n = 0; n < D.ix.size(); n++) {
    const std::uint32_t k = D.ix[n];
    const double v = dispU_[n] * D.scale;
    disp_[k] = float(v);
    glow_[k] = float(std::max(std::fabs(v), glow_[k] * dec));
  }
  r.u = disp_;
  r.e = glow_;
  r.engine = "modes";
  r.modes = kick_.count();
  r.beater = kick_.beaterState();
  post_(r);
}

/* ------------------------------ StringSim ------------------------------ */

namespace {
StringParams stringDefs(const std::string &inst) {
  if (inst == "bass") return bassDefaults();
  if (inst == "guitar") return guitarDefaults();
  throw std::invalid_argument("no string instrument " + inst);
}
}  // namespace

StringSim::StringSim(Post post, const StringSetup &d, Host host)
    : Sim(std::move(post), d.fs, std::move(host)), P_(stringDefs(d.inst)), gain_(d.gain), amp_(d.fs, d.ampKind) {
  e_.setModel(stringModel(P_, d.fs, {}, d.tables));
  amp_.set(d.amp, gain_);
}

void StringSim::onMessage(const StringMsg &msg) {
  wake();
  std::visit(Visit{
                 [&](const StringAmpMsg &d) { amp_.set(d.amp); },
                 [&](const Clear &) {
                   const StringModel &m = e_.model();
                   e_.setModel(stringModel(P_, fs_, m.frets, m.opts));
                   amp_.reset();
                 },
                 [&](const auto &d) {
                   const int n = delayFor(d.at) + int(jsRound(d.later.value_or(0) * fs_));
                   due_.push_back({n, Timed{d}});
                 },
             },
             msg);
}

void StringSim::apply(const Timed &msg, int at) {
  StringEngine &e = e_;
  std::visit(Visit{
                 [&](const StringNote &d) {
                   if (d.hold) e.damp(d.s, *d.hold, at);
                   if (d.fret != e.model().frets[d.s]) e.fret(d.s, d.fret, at);
                   if (d.how) e.pluck(d.s, *d.how, at);
                 },
                 [&](const StringOff &d) { e.damp(d.s, d.damp, at); },
                 [&](const StringBendMsg &d) { e.bend(d.s, d.semis, d.vib, at); },
                 [&](const StringTablesMsg &d) {
                   e.model().opts = d.tables;
                   for (unsigned s = 0; s < e.model().Ns.size(); s++) e.fret(s, e.model().frets[s], at);
                 },
             },
             msg);
}

std::span<const float> StringSim::produce(unsigned n) {
  if (!due_.empty()) {
    std::vector<Due> now, later;
    for (Due &x : due_) (x.n < int(n) ? now : later).push_back(std::move(x));
    std::stable_sort(now.begin(), now.end(), [](const Due &a, const Due &b) { return a.n < b.n; });
    for (Due &x : later) x.n -= int(n);
    due_ = std::move(later);
    for (const Due &x : now) apply(x.d, x.n);
  }
  const auto y = e_.run(n);
  buf_.assign(y.begin(), y.end());
  amp_.run(buf_.data(), n);   // the amp's out gain is the voice's
  return {buf_.data(), n};
}

void StringSim::report(unsigned) {
  Report r;
  r.load = load();
  if (asleep_) {
    r.asleep = true;
    r.engine = "asleep";
    post_(r);
    return;
  }
  const StringModel &m = e_.model();
  for (unsigned s = 0; s < m.Ns.size(); s++) {
    Report::String st{m.frets[s], std::vector<float>(48)};
    e_.shape(s, st.y);
    r.strings.push_back(std::move(st));
  }
  r.engine = "modes";
  r.modes = m.M;
  post_(r);
}

}  // namespace resonant
