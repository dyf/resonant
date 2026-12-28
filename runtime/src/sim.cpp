// The simulating voices: see resonant/sim.hpp.
#include "resonant/sim.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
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

namespace {
/** The sound `ago` samples before the last of x, between its samples too (Catmull-Rom). */
float before(const std::vector<float> &x, double ago) {
  const int n = int(x.size());
  const double p = std::clamp(n - 1 - ago, 0.0, double(n - 1));
  const int i = std::min(int(p), n - 2);
  const double f = p - i, a = x[std::max(i - 1, 0)], b = x[i], c = x[i + 1], d = x[std::min(i + 2, n - 1)];
  return float(b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a))));
}
}  // namespace

double peakOf(std::span<const float> x) {
  double p = 0;
  for (float v : x) p = std::max(p, double(std::fabs(v)));
  return p;
}

/* ------------------------------ Sim ------------------------------ */

Sim::Sim(Post post, double fs, Host host, bool wide)
    : post_(std::move(post)), fs_(fs), host_(std::move(host)), main_(fs, host_.rate), side_(wide ? std::make_unique<Channel>(fs, host_.rate) : nullptr) {}

void Sim::setRate(double fs) {
  if (fs == fs_) return;
  keepTime();
  // The sound goes on across the change: the resampler starts with the last samples as the new rate would have made
  // them, not with silence (a click), and its first output is the one that was next.
  const double was = fs_, next = lag();
  fs_ = fs;
  int over = 0;
  const unsigned waiting = fn_;
  for (Channel *c : {&main_, side_.get()}) {
    if (!c) continue;
    const auto past = [&](double ago) { return before(c->tail, ago * was); };
    c->rs.setRates(fs, host_.rate);
    std::vector<float> x(64);
    for (unsigned i = 0; i < x.size(); i++) x[i] = past(double(x.size() - 1 - i) / fs);
    c->y.clear();
    c->rs.push(x.data(), x.size(), c->y);
    in_ = x.size();
    out_ = c->y.size();
    over = int(jsRound((lag() - next) * host_.rate));   // outputs it would say again, or (< 0) leave out
    fn_ = waiting;
    for (int i = 0; i < -over; i++) c->fifo[(fr_ + fn_++) & (FIFO - 1)] = past(next - i / host_.rate);
    std::copy(x.begin(), x.end(), c->tail.end() - std::ptrdiff_t(x.size()));
    std::fill(c->tail.begin(), c->tail.end() - std::ptrdiff_t(x.size()), x.front());
  }
  skip_ = std::max(0, over);
  ahead_.reset();
  rated(fs);
}

/**
 * The clock and the samples made go together, but for a voice thread that fell behind: it gives up what it missed
 * and carries on from now (voice-worker.js: a gap). What waited, counted in samples, would come that much too late,
 * and a note let go after the gap would seem not to have begun. (Asleep, nothing waits.)
 */
void Sim::keepTime() {
  const double ahead = host_.now() + fn_ / host_.rate - double(produced_) / fs_;
  if (ahead_ && ahead <= *ahead_ + 0.005) {   // (a thread's clock stands still while it makes a few blocks)
    ahead_ = std::max(*ahead_, ahead);
    return;
  }
  if (ahead_) skipped(int(jsRound((ahead - *ahead_) * fs_)));
  ahead_ = ahead;
}

void Sim::resample(const float *x, const float *side, unsigned n) {
  in_ += n;
  unsigned from = 0;
  const unsigned waiting = fn_;
  for (Channel *c : {&main_, side_.get()}) {
    if (!c) continue;
    if (c != &main_) x = side;
    c->y.clear();
    c->rs.push(x, n, c->y);
    if (n >= TAIL) std::copy(x + n - TAIL, x + n, c->tail.begin());
    else {
      std::copy(c->tail.begin() + n, c->tail.end(), c->tail.begin());
      std::copy(x, x + n, c->tail.end() - n);
    }
    from = std::min(unsigned(skip_), unsigned(c->y.size()));
    fn_ = waiting;
    for (std::size_t i = from; i < c->y.size(); i++) c->fifo[(fr_ + fn_++) & (FIFO - 1)] = c->y[i];
  }
  out_ += main_.y.size();
  skip_ -= int(from);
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
  if (k.direct) d_.knobs.direct = k.direct;
  if (k.coilHz) d_.knobs.coilHz = k.coilHz;
  if (k.coilQ) d_.knobs.coilQ = k.coilQ;
  if (amp_) amp_->set(k);
}

void Ring::gain(double g) {
  gain_ = g;
  if (pick_) pick_->set(d_.pickup->pickup, float(pickupGain(d_.pickup->pickup, d_.pickup->gain, REF_RATE, fs_) * gain_), pickupNear(d_.pickup->nearHz, fs_));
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
      const float g = float(pickupGain(d_.pickup->pickup, d_.pickup->gain, REF_RATE, fs) * gain_), lows = pickupNear(d_.pickup->nearHz, fs);
      if (pick_) pick_->set(d_.pickup->pickup, g, lows);
      else pick_ = std::make_unique<Pickup>(d_.pickup->pickup, g, lows);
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
  if (side_) side_->block.assign(L, 0.0f);
  if (asleep_ && fn_ == 0) {   // costs nothing
    take(0, true, L);
    audioMs_ += (L / host_.rate) * 1000;
    if (++blocks_ % VIS_BLOCKS == 0) {
      report(L);
      busyMs_ = audioMs_ = 0;
    }
    return;
  }
  if (!asleep_) keepTime();
  // asleep (now or within this block): nothing more is simulated; what is queued plays out, the rest is silence
  while (fn_ < L && !asleep_) {
    const unsigned n = unsigned(std::max(16.0, std::ceil(((L - fn_) * fs_) / host_.rate) + 4));
    take(n, false, L);   // states wanted within this batch: taken on copies, before it runs
    const std::span<const float> x = produce(n);
    produced_ += n;
    // silent for a while and nothing pushing it: stop simulating until a message wakes it
    const std::span<const float> y = sides();
    quiet_ = quietAfter(quiet_, std::max(peakOf(x.first(n)), peakOf(y)), n / fs_, pushing(), silence());
    if (quiet_ > SLEEP_AFTER) asleep_ = true;
    resample(x.data(), y.data(), n);
  }
  const unsigned m = std::min(L, fn_);
  for (unsigned i = 0; i < m; i++) mix[i] += main_.fifo[(fr_ + i) & (FIFO - 1)];
  if (side_)
    for (unsigned i = 0; i < m; i++) side_->block[i] = side_->fifo[(fr_ + i) & (FIFO - 1)];
  fr_ = (fr_ + m) & (FIFO - 1);
  fn_ -= m;
  busyMs_ += nowMs() - t0;
  audioMs_ += (L / host_.rate) * 1000;
  if (++blocks_ % VIS_BLOCKS == 0) {
    report(L);
    busyMs_ = audioMs_ = 0;
  }
}

// the states wanted within the batch of n about to be produced (asleep: none is; those due by this block's end)
void Sim::take(unsigned n, bool asleep, unsigned L) {
  for (auto it = wanted_.begin(); it != wanted_.end();) {
    const double t = *it;
    Inspection s;
    if (asleep) {
      if (t >= host_.now() + L / host_.rate) { ++it; continue; }
      s = stateAt(0, 0);
      s.engine = "asleep";
      s.sample = produced_;
      s.taken = std::max(t, host_.now());
    } else {
      const int d = delayFor(t);   // samples from this batch's start, as a stroke at t would start
      if (d >= int(n)) { ++it; continue; }
      s = stateAt(unsigned(d), n);
      s.sample = produced_ + unsigned(d);
      s.taken = host_.now() + fn_ / host_.rate + d / fs_;
    }
    s.t = t;
    s.fs = fs_;
    taken_.push_back(std::move(s));
    it = wanted_.erase(it);
  }
}

namespace {
// an assembly's state, by name
void assemblyState(Assembly &c, Inspection &s) {
  for (const AsmArray &a : c.def().arrays)
    if (a.kind == ArrayKind::state) {
      const auto v = c.array(a.name);
      s.arrays[a.name].assign(v.begin(), v.end());
    }
  for (const std::string &n : c.def().states) s.values[n] = c.get(n);
}
}  // namespace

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
      pickup_(spec_.pickup, gainAt(spec_, d.fs), pickupNear(spec_.nearHz, d.fs)),
      obuf_(1024),
      R_(d.R),
      shape_(d.shape) {
  core_.setup(buildGrid(spec_, d.G, d.R, d.shape, d.own));
  ex_.frad = d.frad;
  ex_.mk = d.mk;
  if (d.actZ) ex_.act.z = *d.actZ;
  if (d.actV) ex_.act.v = *d.actV;
  if (d.actT) ex_.act.T = *d.actT;
  if (d.actW) ex_.act.w = *d.actW;
}

void GridSim::rated(double fs) { pickup_.set(spec_.pickup, gainAt(spec_, fs), pickupNear(spec_.nearHz, fs)); }

void GridSim::skipped(int n) {
  for (Hit &h : ex_.hits)
    if (h.startS > ex_.samp) h.startS = std::max<double>(double(ex_.samp), double(h.startS) - n);
}

bool GridSim::pushing() const {
  const Actuator &a = ex_.act;
  return !ex_.hits.empty() || ex_.finger || ex_.rub > 1e-3 || std::fabs(a.z - a.T) > 1e-6 || std::fabs(a.v) > 1e-6;
}

void GridSim::onMessage(const GridMsg &msg) {
  if (!std::holds_alternative<GridParams>(msg)) wake();
  std::visit(
      Visit{
          [&](const GridParams &d) {
            const bool stepsChanged = d.K != K_;
            if (stepsChanged) {   // step count changed: keep the motion
              const double ratio = double(d.K) / K_;
              const auto c = core_.cur(), p = core_.prev();
              const std::vector<float> cur(c.begin(), c.end());
              std::vector<float> prev(p.begin(), p.end());
              retime(cur.data(), prev.data(), prev.data(), cur.size(), ratio);
              core_.setState(cur, prev, lastLaplacian(prev));
              core_.retimeSticks(ratio);
              K_ = d.K;
            }
            rampTo(ex_, spec_, d.P.data(), P_.empty() ? nullptr : P_.data(), fs_, stepsChanged);
            P_ = d.P;
          },
          [&](const GridHit &d) {
            Hit h = d.h;
            h.startS = ex_.samp + delayFor(d.at);
            h.at = d.at;
            addHit(ex_, h);
          },
          [&](const GridFinger &d) {
            ex_.finger = d.on;
            ex_.fpos[0] = d.pos[0];
            ex_.fpos[1] = d.pos[1];
            if (d.rub != 0) ex_.rub = std::max(ex_.rub, d.rub);
          },
          [&](const GridMic &d) { ex_.mk = d.mk; },
          [&](const GridAct &d) {   // the hi-hat pedal: new target and rate
            if (d.z) ex_.act.z = *d.z;
            if (d.v) ex_.act.v = *d.v;
            if (d.T) ex_.act.T = *d.T;
            if (d.w) ex_.act.w = *d.w;
          },
          [&](const Clear &) {
            core_.reset();
            bridge_.clear();
            bridged_ = 0;
          },
      },
      msg);
}

namespace {
constexpr std::size_t BRIDGE_FADE = 32;   // samples
constexpr int SINC = 16;
/** The i-th sample of what goes on from the old rate, faded into the new rate's x over its last BRIDGE_FADE. */
float bridgeAt(const std::vector<float> &b, std::size_t i, float x) {
  const std::size_t left = b.size() - i;
  if (left > BRIDGE_FADE) return b[i];
  const float w = float(left) / float(BRIDGE_FADE + 1);
  return x + w * (b[i] - x);
}
}  // namespace

float GridSim::nextRaw() {
  if (asleep_ || P_.empty()) return raw_.back();
  Excitation ex = ex_;
  if (!scratch_) scratch_ = std::make_unique<Core>(spec_);
  scratch_->copyFrom(core_);
  const float x = scratch_->run(1, P_.data(), ex, K_, fs_)[0];
  return bridged_ < bridge_.size() ? bridgeAt(bridge_, bridged_, x) : x;
}

std::vector<float> GridSim::goesOn(double fs) const {
  const unsigned reach = core_.reach();
  const std::size_t n = std::size_t(std::ceil(reach * std::max(1.0, fs / fs_))) + BRIDGE_FADE;
  const unsigned want = unsigned(std::ceil(double(n) * fs_ / fs)) + SINC + 1;
  Core plate(spec_);
  plate.copyFrom(core_);
  Excitation ex = ex_;
  std::vector<float> x = raw_;
  const std::size_t from = x.size();   // the next sample's place
  while (x.size() < from + want) {
    const auto y = plate.run(std::min(128u, unsigned(from + want - x.size())), P_.data(), ex, K_, fs_);
    x.insert(x.end(), y.begin(), y.end());
  }
  for (std::size_t i = bridged_; i < bridge_.size() && from + i - bridged_ < x.size(); i++) x[from + i - bridged_] = bridgeAt(bridge_, i, x[from + i - bridged_]);
  std::vector<float> out(n);
  const double cut = std::min(1.0, fs / fs_);
  for (std::size_t i = 0; i < n; i++) {   // between its samples: a windowed sinc
    const double q = double(from) + double(i) * fs_ / fs;
    const int mid = int(q);
    double s = 0, sum = 0;
    for (int k = mid - SINC + 1; k <= mid + SINC; k++) {
      if (k < 0 || k >= int(x.size())) continue;
      const double d = q - k, a = 3.141592653589793 * d * cut, w = 0.5 + 0.5 * pm::cos(3.141592653589793 * d / (SINC + 1));
      const double h = (std::fabs(a) < 1e-9 ? 1.0 : pm::sin(a) / a) * w;
      s += h * x[std::size_t(k)];
      sum += h;
    }
    out[i] = float(s / sum);
  }
  return out;
}

void GridSim::overlay(float *x, std::size_t n) {
  for (std::size_t i = 0; i < n && bridged_ < bridge_.size(); i++, bridged_++) x[i] = bridgeAt(bridge_, bridged_, x[i]);
  if (bridged_ >= bridge_.size()) { bridge_.clear(); bridged_ = 0; }
}

/** The carried Laplacian of a step ago (lp), for a state whose previous step was moved to `prev`. */
std::map<std::string, std::vector<float>> GridSim::lastLaplacian(const std::vector<float> &prev) const {
  if (std::find(spec_.carries.begin(), spec_.carries.end(), "lp") == spec_.carries.end()) return {};
  const Grid &g = core_.grid();
  std::vector<float> out(g.NN);
  gridLaplacian(g.G, g.ix.data(), g.ix.size(), prev.data(), out.data(), g.NN);
  return {{"lp", std::move(out)}};
}

/** Another rate and step count on the same grid: all of its motion goes on. */
void GridSim::newStep(double fs, unsigned K) {
  const double ratio = (fs * K) / (fs_ * K_), was = fs_;   // the old step over the new
  // the pickup takes differences between samples: the two before the next one, as far apart as they are to be
  std::vector<float> line = raw_;
  line.push_back(nextRaw());
  float two[2] = {before(line, 2 * was / fs), before(line, was / fs)};
  if (spec_.stick && fs != was) {   // what is in the air is laid out by the old samples: the old rate plays it out
    std::vector<float> on;
    if (!asleep_ && !P_.empty()) on = goesOn(fs);
    bridge_ = std::move(on);
    bridged_ = 0;
    core_.hush();
  }
  if (ratio != 1) {
    const auto cur = core_.cur(), prev = core_.prev();
    std::vector<float> c(cur.begin(), cur.end()), p(cur.size());
    retime(c.data(), prev.data(), p.data(), p.size(), ratio);
    core_.setState(c, p, lastLaplacian(p));
  }
  core_.retimeSticks(ratio);
  const double k = fs / was;   // the hits, in samples
  for (Hit &h : ex_.hits) {
    h.startS = ex_.samp + (h.startS - ex_.samp) * k;
    h.durS *= k;
  }
  ex_.lastHit = ex_.samp + (ex_.lastHit - ex_.samp) * k;
  ex_.ramps.clear();   // the parameters are per step: the new ones come next, and are not glided to
  P_.clear();
  K_ = K;
  if (fs != was) {
    setRate(fs);
    pickup_.past(two[0], two[1]);
  }
}

void GridSim::rebuild(const GridSetup &d) {
  keepTime();
  // a late hit: the session does not send it again (as StringSim::rebuild)
  std::erase_if(ex_.hits, [&](const Hit &h) { return d.again && h.at && *h.at > *d.again; });
  const unsigned G = core_.grid().G;
  Grid grid = buildGrid(spec_, d.G, d.R, d.shape, d.own);
  if (d.G == G && d.R == R_ && d.shape == shape_ && grid.inside == core_.grid().inside && grid.fields == core_.grid().fields) {
    newStep(d.fs, d.K);
    if (d.actT && *d.actT != ex_.act.T) {   // the rod goes there from where it is
      wake();
      ex_.act.T = *d.actT;
      if (d.actW) ex_.act.w = *d.actW;
    }
    ex_.mk = d.mk;
    return;
  }
  // another grid: at rest, with the hits not yet begun and the finger where they were on the instrument
  std::erase_if(ex_.hits, [&](const Hit &h) { return h.startS < ex_.samp; });
  newStep(d.fs, d.K);
  bridge_.clear();
  bridged_ = 0;
  const double z = d.R / R_;
  const auto to = [&](double x) { return (x - G / 2.0) * z + d.G / 2.0; };
  for (Hit &h : ex_.hits) {
    h.x = to(h.x);
    h.y = to(h.y);
    h.w *= z;
  }
  for (double &x : ex_.fpos) x = to(x);
  R_ = d.R;
  shape_ = d.shape;
  core_.setup(std::move(grid));
  std::fill(raw_.begin(), raw_.end(), 0.0f);
  rated(fs_);
  ex_.frad = d.frad;
  ex_.mk = d.mk;
  if (d.actZ) ex_.act = Actuator{*d.actZ, d.actV.value_or(0), d.actT.value_or(*d.actZ), d.actW.value_or(0)};
  wake();
}

std::span<const float> GridSim::produce(unsigned n) {
  const auto x = core_.run(n, P_.data(), ex_, K_, fs_);
  if (x.size() > obuf_.size()) obuf_.assign(2 * x.size(), 0.0f);
  std::copy(x.begin(), x.end(), obuf_.begin());
  overlay(obuf_.data(), x.size());
  const std::size_t old = raw_.size(), k = std::min(old, x.size());
  std::copy(raw_.begin() + std::ptrdiff_t(k), raw_.end(), raw_.begin());
  std::copy(obuf_.begin() + std::ptrdiff_t(x.size() - k), obuf_.begin() + std::ptrdiff_t(x.size()), raw_.end() - std::ptrdiff_t(k));
  pickup_.run(obuf_.data(), unsigned(x.size()));
  return {obuf_.data(), x.size()};
}

void GridSim::report(unsigned) {
  Report r;
  r.load = load();
  if (asleep_) {
    r.asleep = true;
    r.engine = "asleep";
    post_(r);
    return;
  }
  const auto u = core_.cur(), e = core_.energy();
  r.u.assign(u.begin(), u.end());
  r.e.assign(e.begin(), e.end());
  r.engine = "grid";
  post_(r);
}

Inspection GridSim::stateAt(unsigned a, unsigned) {
  Inspection s;
  s.G = core_.grid().G;
  s.engine = "grid";
  if (!scratch_) scratch_ = std::make_unique<Core>(spec_);
  scratch_->copyFrom(core_);
  Excitation ex = ex_;
  if (a) scratch_->run(a, P_.data(), ex, K_, fs_);
  const auto u = scratch_->cur(), up = scratch_->prev(), e = scratch_->energy();
  s.u.assign(u.begin(), u.end());
  s.up.assign(up.begin(), up.end());
  s.e.assign(e.begin(), e.end());
  return s;
}

/* ------------------------------ KickSim ------------------------------ */

KickSim::KickSim(Post post, const KickModelMsg &d, Host host) : Sim(std::move(post), d.model->fs, std::move(host)) {
  onMessage(d);
}

bool KickSim::pushing() const { return kick_.beaterState().first > kick_.leaning() || !due_.empty(); }

void KickSim::onMessage(const KickMsg &msg) {
  if (!std::holds_alternative<KickModelMsg>(msg)) wake();
  std::visit(Visit{
                 [&](const KickModelMsg &d) {
                   setRate(d.model->fs);
                   kick_.setModel(d.model);
                   show(d);
                 },
                 [&](const KickStroke &d) {
                   if (d.at && delayFor(d.at) > 0) {
                     due_.push_back({delayFor(d.at), d});
                     return;
                   }
                   strike(d, kick_);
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

void KickSim::show(const KickModelMsg &d) {
  if (d.beater) kick_.setBeater(*d.beater);
  if (d.gain) gain_ = *d.gain;
  display_ = d.display;
  disp_.assign(d.display.NN, 0.0f);
  glow_.assign(d.display.NN, 0.0f);
  dispU_.assign(d.display.ix.size(), 0.0f);
}

void KickSim::rebuild(const KickModelMsg &d) {
  keepTime();
  // a late stroke: the session does not send it again (as StringSim::rebuild)
  std::erase_if(due_, [&](const Due &x) { return d.again && x.s.at && *x.s.at > *d.again; });
  for (Due &x : due_) x.n = int(jsRound(x.n * d.model->fs / fs_));
  setRate(d.model->fs);
  kick_.rebuild(d.model);
  show(d);
}

void KickSim::strike(const KickStroke &s, KickEngine &k) {
  if (s.kin) k.setKin(*s.kin);
  if (s.top) k.setTop(*s.top);
  k.stroke(s.v, s.hold);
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
      strike(s, kick_);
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

Inspection KickSim::stateAt(unsigned a, unsigned) {
  KickEngine k(kick_);
  // as produce() runs the batch: the strokes due on the way, up to sample a
  std::vector<Due> due = due_;
  std::stable_sort(due.begin(), due.end(), [](const Due &x, const Due &y) { return x.n < y.n; });
  for (unsigned done = 0; done < a;) {
    if (!due.empty() && due.front().n <= int(done)) {
      strike(due.front().s, k);
      due.erase(due.begin());
      continue;
    }
    const unsigned until = due.empty() ? a : unsigned(std::min<int>(int(a), due.front().n));
    k.run(until - done);
    done = until;
  }
  Inspection s;
  s.engine = "modes";
  assemblyState(k.assembly(), s);
  const auto [force, pos] = k.beaterState();
  s.values["beater.force"] = force;
  s.values["beater.position"] = pos;
  // the batter on the drawing grid
  const KickShow &D = display_;
  std::vector<float> f(D.ix.size());
  k.field(D.display, f);
  s.G = unsigned(std::lround(std::sqrt(double(D.NN))));
  s.u.assign(D.NN, 0.0f);
  for (std::size_t i = 0; i < D.ix.size(); i++) s.u[D.ix[i]] = f[i];
  return s;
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
    : Sim(std::move(post), d.fs, std::move(host)), P_(d.P.strings.empty() ? stringDefs(d.inst) : d.P), gain_(d.gain), amp_(d.fs, d.ampKind) {
  e_.setModel(stringModel(P_, d.fs, {}, d.tables));
  amp_.set(d.amp, gain_);
}

void StringSim::rebuild(const StringSetup &d) {
  keepTime();
  // On a machine too slow for real time a note waits here past its time: the session, by whose clock it has been
  // played, does not send it again. (New tables waiting are older than the setup's.)
  std::erase_if(due_, [&](const Due &x) {
    if (std::holds_alternative<StringTablesMsg>(x.d)) return true;
    const auto at = std::visit([](const auto &m) { return m.at; }, x.d);
    return d.again && at && *at > *d.again;
  });
  for (Due &x : due_) x.n = int(jsRound(x.n * d.fs / fs_));
  gain_ = d.gain;
  if (d.fs != fs_) {   // the amp settles on the last of the strings' sound, or its filters would start with a click
    amp_ = StringAmp(d.fs, d.ampKind);
    amp_.set(d.amp, gain_);
    if (past_.size() > 1) {
      std::vector<float> x(std::size_t(double(past_.size()) * d.fs / fs_));
      for (std::size_t i = 0; i < x.size(); i++) x[i] = before(past_, double(x.size() - 1 - i) * fs_ / d.fs);
      past_ = x;
      amp_.run(x.data(), unsigned(x.size()));
    }
  } else amp_.set(d.amp, gain_);
  setRate(d.fs);
  if (!d.P.strings.empty()) P_ = d.P;
  e_.rebuild(d.fs, d.tables, P_);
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
                   // a string let go before the strum reaches it isn't played: by the times they were played, since
                   // the samples were counted from a clock that may have gone on since (keepTime), and a click's
                   // release, a few ms after its note, would come out before it
                   if constexpr (std::is_same_v<std::decay_t<decltype(d)>, StringOff>)
                     std::erase_if(due_, [&](const Due &x) {
                       const auto *note = std::get_if<StringNote>(&x.d);
                       if (!note || !note->how || note->s != d.s) return false;
                       const auto on = timeOf(x.d), off = timeOf(d);
                       return on && off ? (*on - *off) * fs_ > 0.5 : x.n > n;
                     });
                   due_.push_back({n, Timed{d}});
                   keepLengths();
                 },
             },
             msg);
}

std::optional<double> StringSim::timeOf(const Timed &d) {
  return std::visit([](const auto &m) { return m.at ? std::optional(*m.at + m.later.value_or(0)) : std::nullopt; }, d);
}

void StringSim::keepLengths() {
  for (std::size_t i = 0; i < due_.size(); i++) {
    const auto *off = std::get_if<StringOff>(&due_[i].d);
    const auto let = timeOf(due_[i].d);
    if (!off || !let) continue;
    int &n = due_[i].n;
    for (std::size_t k = 0; k < due_.size(); k++) {
      const auto *note = std::get_if<StringNote>(&due_[k].d);
      const auto on = timeOf(due_[k].d);
      if (!note || !note->how || note->s != off->s || !on) continue;
      if (k < i) {   // its note (more than a sample out: not their rounding)
        const int least = due_[k].n + int(jsRound((*let - *on) * fs_));
        if (n < least - 1) n = least;
      } else n = std::min(n, due_[k].n);   // the string's next note: not damped by the last one's release
    }
  }
}

void StringSim::apply(const Timed &msg, int at, StringEngine &e) {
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
    for (const Due &x : now) apply(x.d, x.n, e_);
  }
  const auto y = e_.run(n);
  buf_.assign(y.begin(), y.end());
  past_.insert(past_.end(), y.begin(), y.end());
  if (past_.size() > 2 * PAST) past_.erase(past_.begin(), past_.end() - PAST);
  amp_.run(buf_.data(), n);   // the amp's out gain is the voice's
  return {buf_.data(), n};
}

Inspection StringSim::stateAt(unsigned a, unsigned n) {
  StringEngine e(e_);
  // as produce() starts the batch: the changes due within it, at their samples
  std::vector<Due> now;
  for (const Due &x : due_)
    if (x.n < int(n)) now.push_back(x);
  std::stable_sort(now.begin(), now.end(), [](const Due &x, const Due &y) { return x.n < y.n; });
  for (const Due &x : now) apply(x.d, x.n, e);
  if (a) e.run(a);
  Inspection s;
  s.engine = "modes";
  assemblyState(e.assembly(), s);
  for (unsigned k = 0; k < e.model().Ns.size(); k++) {
    std::vector<float> y(48);
    e.shape(k, y);
    s.strings.push_back(std::move(y));
  }
  return s;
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

/* ------------------------------ PianoSim ------------------------------ */

PianoSim::PianoSim(Post post, const PianoSetup &d, Host host) : Sim(std::move(post), d.fs, std::move(host), true), gain_(d.gain) {
  e_.setModel(d.P, d.board, d.fs);
}

void PianoSim::rebuild(const PianoSetup &d) {
  keepTime();
  for (Due &x : due_) x.n = int(jsRound(x.n * d.fs / fs_));
  if (d.fs != fs_ || asleep_) was_.clear();
  else {   // the strings' motion goes on, but another board or other mics would make its sound jump
    if (was_.size() == 4) was_.erase(was_.begin());
    was_.push_back({e_, 0});
  }
  gain_ = d.gain;
  setRate(d.fs);
  e_.setModel(d.P, d.board, d.fs);
}

void PianoSim::onMessage(const PianoMsg &msg) {
  wake();
  std::visit(Visit{
                 [&](const Clear &) {
                   e_.reset();
                   was_.clear();
                 },
                 [&](const auto &d) { due_.push_back({delayFor(d.at), Timed{d}}); },
             },
             msg);
}

void PianoSim::apply(const Timed &msg, PianoEngine &e) {
  std::visit(Visit{
                 [&](const PianoKeyMsg &d) { d.speed > 0 ? e.strike(d.pitch, d.speed) : e.release(d.pitch); },
                 [&](const PianoPedalMsg &d) {
                   if (d.which == PianoPedal::sustain) e.sustain(d.value);
                   else if (d.which == PianoPedal::sostenuto) e.sostenuto(d.value >= 0.5);
                   else e.soft(d.value >= 0.5);
                 },
             },
             msg);
}

std::vector<PianoSim::Due> PianoSim::dueBy(unsigned n) const {
  std::vector<Due> now;
  for (const Due &x : due_)
    if (x.n < int(n)) now.push_back(x);
  std::stable_sort(now.begin(), now.end(), [](const Due &a, const Due &b) { return a.n < b.n; });
  return now;
}

void PianoSim::play(PianoEngine &e, const std::vector<Due> &now, unsigned n, std::vector<float> *mid, std::vector<float> *side) const {
  std::size_t i = 0;
  for (unsigned t = 0; t < n;) {
    for (; i < now.size() && now[i].n <= int(t); i++) apply(now[i].d, e);
    const unsigned to = i < now.size() ? std::min(n, unsigned(now[i].n)) : n;
    const auto [m, s] = e.run(to - t);
    if (mid)
      for (unsigned k = 0; k < to - t; k++) {
        mid->push_back(float(m[k] * gain_));
        side->push_back(float(s[k] * gain_));
      }
    t = to;
  }
}

std::span<const float> PianoSim::produce(unsigned n) {
  const std::vector<Due> now = dueBy(n);
  std::erase_if(due_, [&](const Due &x) { return x.n < int(n); });
  for (Due &x : due_) x.n -= int(n);
  out_.clear();
  sideOut_.clear();
  play(e_, now, n, &out_, &sideOut_);
  // just rebuilt: each of what it was fades into the next, the last of them into what it is
  std::vector<float> mid, side, nextMid, nextSide;
  for (std::size_t i = 0; i < was_.size(); i++) {
    nextMid.clear();
    nextSide.clear();
    if (i + 1 < was_.size()) play(was_[i + 1].e, now, n, &nextMid, &nextSide);
    else nextMid = out_, nextSide = sideOut_;
    if (i == 0) play(was_[0].e, now, n, &mid, &side);
    for (unsigned k = 0; k < n; k++) {
      const unsigned at = std::min(was_[i].at + k + 1, FADE);
      const float w = float(0.5 + 0.5 * pm::cos(std::numbers::pi * at / FADE));
      mid[k] = nextMid[k] + w * (mid[k] - nextMid[k]);
      side[k] = nextSide[k] + w * (side[k] - nextSide[k]);
    }
    was_[i].at += n;
  }
  if (!was_.empty()) out_ = mid, sideOut_ = side;
  while (!was_.empty() && was_.front().at >= FADE) was_.erase(was_.begin());
  return out_;
}

Inspection PianoSim::stateAt(unsigned a, unsigned n) {
  PianoEngine e(e_);
  std::vector<Due> now = dueBy(n);
  std::erase_if(now, [&](const Due &x) { return x.n > int(a); });
  play(e, now, a, nullptr, nullptr);
  for (const Due &x : now)
    if (x.n == int(a)) apply(x.d, e);
  Inspection s;
  s.engine = "modes";
  auto &pull = s.arrays["pull"], &down = s.arrays["down"];
  pull.resize(PIANO_KEYS);
  down.resize(PIANO_KEYS);
  e.keys(pull, down);
  s.values["modes"] = e.modes();
  return s;
}

void PianoSim::report(unsigned) {
  Report r;
  r.load = load();
  r.asleep = asleep_;
  r.engine = asleep_ ? "asleep" : "modes";
  if (!asleep_) {
    r.modes = e_.modes();
    r.u.resize(PIANO_KEYS);   // each key: whether it is down, and how hard its strings pull
    r.e.resize(PIANO_KEYS);
    e_.keys(r.e, r.u);
  }
  post_(r);
}

}  // namespace resonant
