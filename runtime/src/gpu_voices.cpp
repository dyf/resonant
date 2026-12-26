// A port of the GPU half of src/core/voices.js (GpuTimed, GpuVoice, GpuModal, GpuKickVoice, GpuStringVoice) and the
// hi-hat's batch schedule (src/instruments/hihat.js schedule): see resonant/gpu_voices.hpp.
#include "resonant/gpu_voices.hpp"

#include <algorithm>
#include <cmath>
#include <set>

#include "resonant/coupling.hpp"
#include "resonant/geometry.hpp"
#include "resonant/gpu_layout.hpp"
#include "resonant/kick.hpp"
#include "resonant/modal.hpp"
#include "resonant/params.hpp"
#include "resonant/sim.hpp"
#include "voices.hpp"

namespace resonant {

namespace {

inline double jsRound(double x) { return std::floor(x + 0.5); }

/** A voice's ring in the mix, wherever the mix is: its messages. */
struct RingLink {
  Audio *a;
  std::string id;
  void samples(std::span<const float> s, double fs) { a->to(id, RingMsg{RingSamples{{s.begin(), s.end()}, fs}}); }
  void idle() { a->to(id, RingMsg{RingIdle{}}); }
  void amp(const AmpKnobs &k) { a->to(id, RingMsg{RingAmp{k}}); }
  void gain(double g) { a->to(id, RingMsg{RingGain{g}}); }
  void clear() { a->to(id, RingMsg{Clear{}}); }
};

/** What every GPU voice shares: where it runs, its ring voice in the mix, and the clock of what it has produced
 * (sound-card samples sent so far; none until the first batch or after sleeping). */
template <class Base>
class GpuTimed : public Base {
 protected:
  GpuTimed(std::string id, const InstrumentDef &d, Session &s, GpuEngine &g) : Base(std::move(id), d, s), gpu_(g) {
    this->backend = "gpu";
  }
  /** Asleep: the picture still (src/core/voices.js: zeros on the grid, no strings). */
  void slept() {
    this->view.asleep = true;
    std::fill(this->view.u.begin(), this->view.u.end(), 0.0f);
    std::fill(this->view.e.begin(), this->view.e.end(), 0.0f);
    this->view.strings.clear();
    this->view.fresh = true;
  }
  /** A batch's timings, into the view: the GPU's share of its audio time (wall, and the kit's own). */
  std::function<void(double, std::optional<double>, double)> timed() {
    return [this](double wallMs, std::optional<double> gpuMs, double audioMs) {
      this->view.load = wallMs / audioMs;
      this->view.gpuLoad = gpuMs ? *gpuMs / audioMs : -1;
      this->view.timings++;
    };
  }
  /** Sim samples from now until audio time at (1: as soon as possible). */
  int delayFor(std::optional<double> at) {
    // from what it has produced, or (asleep, or before its first batch) from now: its next batch starts there
    // (asleep: what it produced before it slept is stale, and an event is lowered before queue() wakes it)
    const double rate = this->audio().rate(), from = produced_ && !asleep_ ? *produced_ : this->audio().now() * rate;
    if (!at) return 1;
    return int(std::max(1.0, jsRound(((*at * rate - from) * this->fs_) / rate)));
  }
  void wake() {
    if (asleep_) {
      asleep_ = false;
      this->view.asleep = false;
      produced_.reset();
    }
    quiet_ = 0;
  }
  void ringFor(RingSetup d) {
    this->audio().voice(this->id, d);
    ring_ = RingLink{&this->audio(), this->id};
    this->postMix();
  }
  /** Sound-card samples a batch of k simulation samples sends. */
  void sent(unsigned k, const Clock &clock) { *produced_ += (double(k) * clock.rate) / this->fs_; }
  /** The batch's size: keep clock.ahead seconds ahead of the audio clock (without audio yet, a frame's worth). */
  int batchFor(const Clock &clock) {
    if (!clock.running) return int(jsRound(this->fs_ / 60));
    const double out = clock.rate, t = clock.now * out;
    if (!produced_ || *produced_ < t) produced_ = t;
    return int(std::min(double(clock.maxBatch), jsRound(((t + clock.ahead * out - *produced_) * this->fs_) / out)));
  }

  GpuEngine &gpu_;
  GpuKernel *kernel_ = nullptr;
  std::optional<RingLink> ring_;
  bool asleep_ = false;
  std::optional<double> produced_;
  double quiet_ = 0;
  unsigned frames_ = 0;
};

/* ------------------------------ the hi-hat's schedule ------------------------------ */

constexpr double MM = 0.14;   // the hi-hat's displacement units per millimetre

/** The run's memory (src/instruments/hihat.js schedule's mem): the facing pairs, the running average. */
struct HatMemory {
  const Grid *grid = nullptr;
  unsigned off = 0;
  std::vector<std::uint32_t> pairs;
  double gapMin = INFINITY;
  std::vector<float> mean;
  std::uint64_t vis = 0;
  bool off_ = false;
};

int paramIndex(const Spec &spec, std::string_view name) {
  const auto it = std::find(spec.params.begin(), spec.params.end(), name);
  return it == spec.params.end() ? -1 : int(it - spec.params.begin());
}

/**
 * GPU work the hi-hat can skip for the next batch: cx 0 (no edge exchange) while the cymbals can't meet during it;
 * vk 0 (no crash) while the vibration's stretching is small and no hit is starting. v: the latest state read back.
 */
void hatSchedule(const Spec &spec, std::vector<double> &P, const Grid &grid, const Excitation &ex, const float *u,
                 std::uint64_t visSeq, double fs, HatMemory &c) {
  if (!u) return;
  if (c.grid != &grid) {
    c = HatMemory{};
    c.grid = &grid;
    c.off = grid.G / 2;
    const auto gi = std::find(spec.fields.begin(), spec.fields.end(), "gap") - spec.fields.begin();
    const std::vector<float> &gap = grid.fields[std::size_t(gi)];
    for (std::uint32_t k : grid.ix)
      if (gap[k] < 1e8 && grid.inside[k + c.off]) {
        c.pairs.push_back(k);
        c.gapMin = std::min(c.gapMin, double(gap[k]));
      }
  }
  const double since = (ex.samp - ex.lastHit) / fs;
  const double hitBound = since < 0.3 ? 0.6 : 0;
  const Actuator &a = ex.act;
  const bool moving = std::abs(a.v) > 0.05 || std::abs(a.T - a.z) > 0.01;
  double At = 0, Ab = 0;
  for (std::uint32_t k : c.pairs) {
    At = std::max(At, double(std::abs(u[k])));
    Ab = std::max(Ab, double(std::abs(u[k + c.off])));
  }
  const bool open = !moving && c.gapMin + std::min(a.z, a.T) - (At + Ab + hitBound) > 1 * MM;
  // the crash is only dropped while the cymbals are apart and quiet; once dropped it stays off until the next hit
  // or until they come together
  if (!open || since < 0.05) c.off_ = false;
  bool crash = !open || since < 0.05;
  const int vk = paramIndex(spec, "vk"), mu2 = paramIndex(spec, "mu2"), cx = paramIndex(spec, "cx");
  // the running average follows every state read back, not only those the test below sees: started from the state
  // it was tested against and moved only there, the vibration read nothing at the first test
  if (c.mean.empty()) c.mean.assign(u, u + grid.NN);
  if (c.vis != visSeq) {
    c.vis = visSeq;
    for (std::uint32_t k : grid.ix) c.mean[k] = float(0.8 * c.mean[k] + 0.2 * u[k]);
  }
  if (!crash && !c.off_ && P[std::size_t(vk)] > 0) {
    const long G = long(grid.G);
    // under 0.1% of the bending stiffness (as src/instruments/hihat.js: the reasons there)
    // (slopes per cell: a coarser grid's are larger for the same motion, by its cells' size against the tuned
    // grid's: src/instruments/hihat.js R_TUNED, not the GPU's default since that is a smaller grid than the tuned)
    const double cell = spec.tunedR / grid.R;
    const double lim = (0.001 * P[std::size_t(mu2)]) / P[std::size_t(vk)] * cell * cell;
    const auto d = [&](long k) { return double(u[k]) - double(c.mean[std::size_t(k)]); };
    for (std::uint32_t k : grid.ix) {
      const long q = long(k);
      const double gx = 0.5 * (d(q + 1) - d(q - 1)), gy = 0.5 * (d(q + G) - d(q - G));
      if (0.5 * (gx * gx + gy * gy) > lim) {
        crash = true;
        break;
      }
    }
    if (!crash) c.off_ = true;
  }
  P[std::size_t(cx)] = open ? 0 : 1;
  if (!crash) P[std::size_t(vk)] = 0;
}

/* ------------------------------ a grid instrument ------------------------------ */

/** Grid on the GPU, modes beside it; both send their samples to the ring voice (which applies the pickup). */
class GpuGridVoice : public GpuTimed<Voice> {
 public:
  GpuGridVoice(std::string id, const InstrumentDef &d, Session &s, const Spec &spec, GpuEngine &g)
      : GpuTimed(std::move(id), d, s, g), spec_(spec), lay_(layout(spec)) {}

  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2> mic) override {
    const int c = ++cfg;
    busy = true;
    setup(std::move(ui), mic);
    draining_ = false;
    lastVis_.reset();
    hat_ = HatMemory{};
    produced_.reset();
    frames_ = 0;
    GpuKernel *k = gpu_.addVoice(spec_, grid_);   // part of the kit: one dispatch for every GPU voice
    if (kernel_) gpu_.release(kernel_);
    kernel_ = k;
    if (spec_.coupling == CouplingKind::stretch && !spec_.modal.on) gpu_.setAiry(kernel_);
    ringFor({spec_.id, std::nullopt, {}, 1});
    wake();
    busy = false;
    // the modes: before the render starts (settle), or at once if they are cached (as the CPU's voices)
    modesFor_ = spec_.modal.on ? c : 0;
    if (modesFor_) session_.need(spec_, grid_, ui_->word("shape", ""));
    if (modesFor_ && session_.settled() && session_.cached(spec_, grid_)) loadModes();
    return true;
  }
  bool wantsModes() const override { return modesFor_ != 0; }
  bool modesReady() const override { return session_.cached(spec_, grid_); }
  std::vector<double> controlParams() const override { return {P_.begin(), P_.begin() + std::ptrdiff_t(spec_.params.size())}; }
  unsigned maxGrid() const override { return gpu_.maxGrid(spec_); }
  void loadModes() override {
    const int c = modesFor_;
    modesFor_ = 0;
    if (c != cfg) return;
    const Session::Solved &m = session_.solve(spec_, grid_);
    modal_ = std::make_unique<ModalEngine>(spec_);
    modal_->setModes(m.modes, grid_, m.ops, m.airy);
    view.modes = m.modes->count;
    modal_->setParams(P_.data(), K_, fs_);
    modal_->setMic(int(ex_.mk));
    if (m.airy) gpu_.setAiry(kernel_, m.airy->psi.data(), m.airy->psi.size(), m.airy->na);
    else gpu_.setAiry(kernel_);
  }
  void update() override {
    const unsigned K = stepsFor(spec_, ui_->setting(def), fs_, grid_.R);
    if (K != K_ && !busy) {
      // the step length changes: retime the modes and (queued between batches) the GPU grid, keeping the motion
      if (modal_) modal_->retime(double(K) / K_);
      gpu_.retime(double(K) / K_, kernel_);
    }
    const bool stepsChanged = K != K_;
    const std::vector<double> prev = P_;
    K_ = K;
    P_ = paramsFor(spec_, ui_->setting(def), fs_, K_, grid_.R);
    rampTo(ex_, spec_, P_.data(), prev.data(), fs_, stepsChanged);   // the ramped parameters glide there
    if (modal_) modal_->setParams(P_.data(), K_, fs_);
    wake();
  }
  void setMic(std::array<double, 2> u) override {
    mic_ = u;
    ex_.mk = micCell();
    if (modal_) modal_->setMic(int(ex_.mk));
  }
  void clear() override {
    gpu_.clear(kernel_);
    if (modal_) modal_->reset();
  }
  void drop() override {
    Voice::drop();
    cfg++;
    if (kernel_) gpu_.release(kernel_);
    kernel_ = nullptr;
  }

  void tick(const Clock &clock) override {
    if (busy || asleep_) return;
    const int k = batchFor(clock);
    if (k <= 0) return;
    if (engine_ == Engine::modal) playModes(unsigned(k), clock);
    else playGrid(unsigned(k), clock);
  }

 protected:
  void strike(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    wake();
    const auto [x, y] = gridPos(u);
    const HitShape &s = *def.hit;
    const double soft = 1 - ui_->num("hard", NAN), R = grid_.R;
    Hit h{x, y, (s.w0 + s.w1 * soft) * R, s.amp * vel.value_or(NAN), std::max(3.0, jsRound(fs_ * (s.d0 + s.d1 * soft))), 0};
    h.startS = ex_.samp + delayFor(at);
    addHit(ex_, h);
  }
  void setFinger(bool on, std::array<double, 2> u, double rub) override {
    wake();
    ex_.finger = on;
    if (on) {
      const auto p = gridPos(u);
      ex_.fpos[0] = p[0];
      ex_.fpos[1] = p[1];
    }
    if (rub) ex_.rub = std::max(ex_.rub, rub);
  }
  void setRod(double T, double w) override {
    wake();
    ex_.act.T = T;
    ex_.act.w = w;
  }

 private:
  enum class Engine { grid, modal };
  /** A state read back: u | prev | e (NN each), and the step count it was simulated with. */
  struct Vis {
    std::vector<float> v;
    unsigned K;
    std::uint64_t seq;
  };

  void setup(std::shared_ptr<Settings> ui, std::array<double, 2> mic) {
    ui_ = std::move(ui);
    // the grid: the piece's own size on the GPU, if it chose one, within what the GPU holds
    const unsigned max = gpu_.maxGrid(spec_);
    std::string piece;
    for (const std::string &p : session_.pieces())
      if (session_.voice(p) == this) piece = p;
    const auto chosen = session_.gridSizeOf(piece, true);
    const unsigned G = std::max(spec_.coarsest, std::min(max, chosen.value_or(spec_.gpu.G)));
    const double R = (spec_.gpu.R * G) / spec_.gpu.G;
    grid_ = buildGrid(spec_, G, R, ui_->word("shape", ""));
    fs_ = ui_->num("simRate", NAN);
    pickup_.set(spec_.pickup, float(pickupGain(spec_.pickup, spec_.gain, REF_RATE, fs_)), pickupNear(spec_.nearHz, fs_), pickupCancel(spec_.cancelHz, fs_));
    K_ = stepsFor(spec_, ui_->setting(def), fs_, R);
    P_ = paramsFor(spec_, ui_->setting(def), fs_, K_, R);
    mic_ = mic;
    ex_ = Excitation{};
    ex_.frad = engine::fingerRadius * R;
    ex_.mk = micCell();
    if (!pedal_) pedal_ = ui_->num("pedal");
    if (const auto rod = rodAt(pedalRates().calm)) ex_.act = Actuator{std::max(0.0, rod->first), 0, rod->first, rod->second};   // (as GridVoice::configure)
    engine_ = Engine::grid;
    modal_.reset();
    gridSince_.reset();
  }
  /** Something is still driving the plate: a hit, the finger, the rod on its way. */
  bool pushing() const {
    const Actuator &a = ex_.act;
    return !ex_.hits.empty() || ex_.finger || ex_.rub > 1e-3 || std::abs(a.z - a.T) > 1e-6 || std::abs(a.v) > 1e-6;
  }
  /** After a batch's samples: count silence as the pickup sends it (GridSim's), and sleep once there has been enough. */
  void listen(std::span<const float> s) {
    heard_.assign(s.begin(), s.end());
    pickup_.run(heard_.data(), unsigned(heard_.size()));
    quiet_ = quietAfter(quiet_, peakOf(heard_), double(s.size()) / fs_, pushing());
    if (quiet_ > SLEEP_AFTER && !asleep_) {
      asleep_ = true;
      ring_->idle();
      slept();
    }
  }
  /** A read-back state's previous step, retimed if the step count has changed since it was simulated. */
  std::vector<float> prevAtK(const Vis &v) const {
    const std::size_t NN = grid_.NN;
    std::vector<float> out(v.v.begin() + std::ptrdiff_t(NN), v.v.begin() + std::ptrdiff_t(2 * NN));
    if (v.K != K_) retime(v.v.data(), out.data(), out.data(), NN, double(K_) / v.K);
    return out;
  }
  /** Modes sounding: run them here; hand over to the GPU grid when needed. */
  void playModes(unsigned k, const Clock &clock) {
    ModalEngine *m = modal_.get();
    if (!m || !m->ready() || needsGrid(spec_, P_.data(), ex_, k)) {
      if (m && m->ready()) {
        const GridState s = m->toGrid();
        std::map<std::string, const float *> carries;
        for (const auto &[n, v] : s.carries) carries[n] = v.data();
        gpu_.writeState(kernel_, s.cur.data(), s.prev.data(), carries, s.e.empty() ? nullptr : s.e.data(), float(s.r));
      }
      engine_ = Engine::grid;
      gridSince_ = ex_.samp;
      return playGrid(k, clock);
    }
    const auto run = m->run(k, ex_);
    const std::vector<float> s(run.begin(), run.end());
    advance(ex_, k, fs_);
    if (clock.running) {
      ring_->samples(s, fs_);
      sent(k, clock);
    }
    listen(s);   // after sending: a batch that puts the voice to sleep idles the ring after its samples, not before
    view.engine = "modal";
    if (++frames_ % 3 == 0) {   // the picture, with its glow
      const auto [u, e] = m->field(std::exp(-0.05 / engine::glowTime));
      view.u.assign(u.begin(), u.end());
      view.e.assign(e.begin(), e.end());
      view.fresh = true;
    }
  }
  /** Grid sounding. Once the crash has faded, stop submitting, let the GPU finish, and hand its state to the modes. */
  void playGrid(unsigned k, const Clock &clock) {
    if (draining_) {
      if (kernel_->inFlight || !lastVis_) return;
      const Vis &v = *lastVis_;
      const std::size_t NN = grid_.NN;
      modal_->fromGrid(v.v.data(), prevAtK(v).data());
      modal_->setGlow(v.v.data() + 2 * NN);
      engine_ = Engine::modal;
      draining_ = false;
      return playModes(k, clock);
    }
    const unsigned Kd = K_;
    const bool send = clock.running;
    // instruments that know when parts of the GPU work don't matter (the hi-hat) say so per batch
    std::vector<double> P = P_;
    if (spec_.id == "hihat") hatSchedule(spec_, P, grid_, ex_, lastVis_ ? lastVis_->v.data() : nullptr, lastVis_ ? lastVis_->seq : 0, fs_, hat_);
    Excitation ex = ex_;
    std::vector<std::uint8_t> block(lay_.size);
    packParams(spec_, lay_, ex, P.data(), K_, k, fs_, block.data());
    GpuOn on;
    on.samples = [this, send](std::vector<float> &&s) {
      if (send) ring_->samples(s, fs_);
      listen(s);
    };
    view.engine = "grid";
    on.timing = timed();
    on.vis = [this, Kd](std::vector<float> &&v) {
      lastVis_ = Vis{std::move(v), Kd, ++visSeq_};
      const Vis &x = *lastVis_;
      if (!asleep_) {   // the picture: the displacement and the glow
        const std::size_t NN = grid_.NN;
        view.u.assign(x.v.begin(), x.v.begin() + std::ptrdiff_t(NN));
        view.e.assign(x.v.begin() + std::ptrdiff_t(2 * NN), x.v.begin() + std::ptrdiff_t(3 * NN));
        view.fresh = true;
      }
      if (modal_ && modal_->ready() && engine_ == Engine::grid && !draining_ &&
          canUseModes(spec_, P_.data(), grid_, ex_, x.v.data(), prevAtK(x).data(), (ex_.samp - gridSince_.value_or(0)) / fs_, 128,
                      modal_->ctx()))
        draining_ = true;
    };
    if (!gpu_.dispatch(kernel_, k, block.data(), block.size(), fs_, std::move(on))) return;
    ex_ = std::move(ex);
    if (send) sent(k, clock);
  }

  const Spec &spec_;
  const Layout lay_;
  std::vector<double> P_;
  Excitation ex_;
  std::unique_ptr<ModalEngine> modal_;
  Engine engine_ = Engine::grid;
  bool draining_ = false;
  std::optional<Vis> lastVis_;
  std::uint64_t visSeq_ = 0;
  std::optional<double> gridSince_;
  HatMemory hat_;
  Pickup pickup_{0, 1};         // for telling silence: the ring has its own
  std::vector<float> heard_;
  int modesFor_ = 0;
};

/* ------------------------------ the modal kernels ------------------------------ */

/** A voice's event, at its simulation sample (seq: the order it came in). */
struct ModalEvent {
  double at = 0;
  std::optional<double> time;   // the audio time a note or its release was played for
  std::string kind;   // stroke, release; note, off, bend, strings
  unsigned seq = 0;
  double sV = 0, sHold = 0;
  std::shared_ptr<const std::vector<float>> kin, top;
  unsigned s = 0;
  int fret = 0;
  std::optional<Pluck> how;
  std::optional<double> hold;
  double damp = 0, semis = 0, vib = 0;
  TableOpts tables;
};
/** An event as the kernel's: its table writes (state arrays by name, from word `at` within them) and events. */
struct Lowered {
  std::vector<StringWrite> writes;
  std::vector<AsmEventAt> events;
};

/**
 * What the modal voices on the GPU share (the two-head drums, the strings): a kernel in the kit's one dispatch, run
 * batch by batch ahead of the audio clock; the voice's events lowered into table writes and kernel events within
 * a batch; the raw samples sent to its ring voice (which runs the gain, amp and rate conversion); sleep when silent.
 */
template <class Base>
class GpuModal : public GpuTimed<Base> {
 public:
  void drop() override {
    Voice::drop();
    this->cfg++;
    if (this->kernel_) this->gpu_.release(this->kernel_);
    this->kernel_ = nullptr;
  }
  void tick(const Clock &clock) override {
    if (this->busy || !loaded_) return;
    GpuKernel *K = this->kernel_;
    if (K->inFlight == 0) between();
    if (this->asleep_ || holding()) return;
    const bool send = clock.running;
    int k = this->batchFor(clock);
    if (k <= 0) return;
    // the events in this batch, in order; it ends before one that would write tables another has, or overflow
    std::stable_sort(events_.begin(), events_.end(), [](const ModalEvent &a, const ModalEvent &b) { return a.at < b.at || (a.at == b.at && a.seq < b.seq); });
    std::vector<const ModalEvent *> used;
    std::set<std::string> touched;
    unsigned count = 0;
    for (const ModalEvent &e : events_) {
      const double off = std::max(0.0, e.at - samp_);
      if (off >= k) break;
      const std::vector<std::string> t = touches(e);
      const unsigned n = cost(e);
      if (std::any_of(t.begin(), t.end(), [&](const std::string &x) { return touched.count(x) != 0; }) || count + n > EV_MAX) {
        k = int(std::max(1.0, off));
        break;
      }
      touched.insert(t.begin(), t.end());
      count += n;
      used.push_back(&e);
    }
    keep();
    const unsigned n = unsigned(k);
    std::vector<AsmEventAt> events;
    std::set<unsigned> gone;
    for (const ModalEvent *e : used) {
      const double off = std::max(0.0, e->at - samp_);
      if (off >= k) continue;
      gone.insert(e->seq);
      Lowered l = lower(*e, int(off));
      for (const StringWrite &w : l.writes) this->gpu_.writeModal(K, lay_.off.at(w.name) + w.at, w.data.data(), w.data.size());
      for (AsmEventAt &x : l.events) events.push_back(std::move(x));
    }
    const std::vector<std::uint8_t> block = params(n, events);
    GpuOn on;
    on.samples = [this, n, send](std::vector<float> &&s) {
      const std::vector<float> x = output(s, n);
      if (send) this->ring_->samples(x, this->fs_);
      listen(x);
    };
    on.vis = [this](std::vector<float> &&v) { onVis(std::move(v)); };
    on.timing = this->timed();
    if (!this->gpu_.dispatch(K, n, block.data(), block.size(), this->fs_, std::move(on))) {
      restore();   // as it was: the events go out again next time
      return;
    }
    std::erase_if(events_, [&](const ModalEvent &e) { return gone.count(e.seq) != 0; });
    samp_ += n;
    if (send) this->sent(n, clock);
  }

 protected:
  using GpuTimed<Base>::GpuTimed;
  /** After the kernel is loaded: start counting. */
  void begin() {
    events_.clear();
    samp_ = 0;
    this->produced_.reset();
    this->asleep_ = false;
    this->quiet_ = 0;
    this->frames_ = 0;
    loaded_ = true;
  }
  void queue(ModalEvent e) {
    this->wake();
    e.seq = ++seqN_;
    events_.push_back(std::move(e));
  }
  virtual bool pushing() const { return !events_.empty(); }
  virtual Lowered lower(const ModalEvent &e, int off) = 0;
  /** The next tables an event writes (a second event writing one of them waits for the next batch). */
  virtual std::vector<std::string> touches(const ModalEvent &) { return {}; }
  /** How many kernel events it takes (a batch has EV_MAX). */
  virtual unsigned cost(const ModalEvent &) { return 1; }
  /** With nothing in flight: anything that must wait for that (a new model, a clear). */
  virtual void between() {}
  virtual bool holding() const { return false; }
  virtual std::vector<std::uint8_t> params(unsigned n, const std::vector<AsmEventAt> &events) = 0;
  /** The samples to send, from the kernel's tapes. */
  virtual std::vector<float> output(const std::vector<float> &s, unsigned n) = 0;
  /** About the most the ring voice turns them up (for telling silence). */
  virtual double loudness() const { return 1; }
  virtual void onVis(std::vector<float> &&) {}
  /** State lower() moves on, put back if the batch is refused. */
  virtual void keep() {}
  virtual void restore() {}
  void listen(std::span<const float> s) {
    this->quiet_ = quietAfter(this->quiet_, peakOf(s) * loudness(), double(s.size()) / this->fs_, pushing());
    if (this->quiet_ > SLEEP_AFTER && !this->asleep_) {
      this->asleep_ = true;
      this->ring_->idle();
      this->slept();
    }
  }

  std::vector<ModalEvent> events_;
  double samp_ = 0;
  unsigned seqN_ = 0;
  bool loaded_ = false;
  GpuLayout lay_;
};

/** The two-head drums on the GPU: KickVoice's model in a modal kernel; a new tuning waits for the GPU to finish what
 * it has, then carries the motion across. */
class GpuKickVoice : public GpuModal<Voice> {
 public:
  GpuKickVoice(std::string id, const InstrumentDef &d, Session &s, GpuEngine &g) : GpuModal(std::move(id), d, s, g) {}
  std::shared_ptr<const KickModel> drumModel() const override { return model_; }

  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2> mic) override {
    const int c = ++cfg;
    busy = true;
    ui_ = std::move(ui);
    K_ = 1;
    fs_ = ui_->num("simRate", NAN);
    grid_ = roundGrid(def.grid.G, def.grid.R);
    mic_ = mic;
    GpuKernel *k = gpu_.addModalVoice(def.id, "drum2");   // part of the kit: one dispatch for every GPU voice
    if (kernel_) gpu_.release(kernel_);
    kernel_ = k;
    setModel(kickModel(kickModelParams(def.id, *ui_), fs_), nullptr);
    beater_ = kickBeater(def.id, ui_->num("hard", NAN));
    gain_ = kickOutGain(def.id, micName());
    begin();
    view.engine = "modes";
    view.modes = model_->M;
    pendingModel_.reset();
    pendingClear_ = false;
    ringFor({"", std::nullopt, {}, gain_});
    busy = false;
    return c == cfg;
  }
  void update() override {
    pendingModel_ = kickModel(kickModelParams(def.id, *ui_), fs_);
    wake();
  }
  void call(std::string_view method) override {
    if (method == "setBeater") beater_ = kickBeater(def.id, ui_->num("hard", NAN));
    else if (method == "setKickMic") {
      if (model_->lugs) update();   // a tom's two mics over the head are the model's (how each mode reaches them)
      gain_ = kickOutGain(def.id, micName());
      ring_->gain(gain_);
    }
  }
  void clear() override { pendingClear_ = true; }

 protected:
  void strike(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    ModalEvent e;
    e.at = samp_ + delayFor(at);
    e.kind = "stroke";
    e.sV = kickSpeed(def.id, vel.value_or(NAN));
    landing(u, e);
    queue(std::move(e));
  }
  /** A buried stroke: the foot keeps the beater on the head while the finger is down. */
  void setFinger(bool on, std::array<double, 2> u, double rub) override {
    ModalEvent e;
    e.at = samp_;   // the next batch's first sample, as the CPU's
    if (on && !rub) {
      e.kind = "stroke";
      e.sV = kickSpeed(def.id, 0.8);
      e.sHold = kickHold(def.id);
      landing(u, e);
      queue(std::move(e));
    } else if (!on) {
      e.kind = "release";
      queue(std::move(e));
    }
  }
  bool pushing() const override {
    const auto &KS = lay_.L.states;
    return !events_.empty() || (lastState_ && ((*lastState_)[KS.at("Fc")] > 2 * model_->P.foot || (*lastState_)[KS.at("hold")] > 0));
  }
  /** A stroke: where it lands (into the next tables, which the stroke switches to), then the stroke. */
  Lowered lower(const ModalEvent &e, int off) override {
    if (e.kind == "release") return {{}, {AsmEventAt{"release", double(off), {}}}};
    const unsigned M = model_->M;
    const bool land = e.kin && e.kin->size() == M;
    Lowered l;
    if (land) l.writes.push_back({"okinN", 0, *e.kin});
    if (land && e.top && e.top->size() == 2 * std::size_t(M)) {   // the close mic, turned with the stroke
      l.writes.push_back({"otopN", 0, {e.top->begin(), e.top->begin() + M}});
      l.writes.push_back({"otosN", 0, {e.top->begin() + M, e.top->end()}});
    }
    l.events.push_back(AsmEventAt{"stroke", double(off), {{"sV", e.sV}, {"sHold", e.sHold}, {"land", land ? 1.0 : 0.0}}});
    return l;
  }
  std::vector<std::string> touches(const ModalEvent &e) override {
    return e.kind == "stroke" ? std::vector<std::string>{"landing"} : std::vector<std::string>{};
  }
  // between batches only: a new tuning (keeping the motion) or a cleared drum
  void between() override {
    if (pendingModel_) {
      setModel(pendingModel_, lastState_ ? &*lastState_ : nullptr);
      pendingModel_.reset();
    }
    if (pendingClear_) {
      setModel(model_, nullptr);
      pendingClear_ = false;
    }
  }
  bool holding() const override { return pendingModel_ != nullptr || pendingClear_; }
  std::vector<std::uint8_t> params(unsigned n, const std::vector<AsmEventAt> &events) override {
    return kickParams(*model_, lay_, n, events, beater_, outside());
  }
  std::vector<float> output(const std::vector<float> &s, unsigned n) override {
    const std::size_t o = micName() == "inside" ? 0 : n;
    return {s.begin() + std::ptrdiff_t(o), s.begin() + std::ptrdiff_t(o + n)};
  }
  double loudness() const override { return gain_; }
  void onVis(std::vector<float> &&v) override {
    lastState_ = std::move(v);
    if (++frames_ % 2 == 0) field(*lastState_);
  }
  /** The batter for drawing, from its low modes (as the CPU engine draws it), turned to the last stroke. */
  void field(const std::vector<float> &v) {
    if (display_.model != model_.get()) {
      display_.d = kickDisplay(*model_, grid_, def.id == "tom" ? 900 : 500);
      display_.model = model_.get();
      glow_.assign(grid_.NN, 0.0f);
    }
    const KickDisplay &D = display_.d;
    const std::size_t NN = grid_.NN, nx = grid_.ix.size(), ou = lay_.off.at("ou");
    std::vector<float> disp(NN, 0.0f);
    const double dec = std::exp(-0.033 / engine::glowTime), scale = 1 / (30 * 2e-3);
    for (std::size_t q = 0; q < D.idx.size(); q++) {
      const float a = v[ou + std::size_t(D.idx[q])];
      if (a == 0) continue;
      for (std::size_t m = 0, o = q * nx; m < nx; m++) disp[grid_.ix[m]] = float(double(disp[grid_.ix[m]]) + double(a) * D.basis[o + m]);
    }
    for (std::size_t m = 0; m < nx; m++) {
      const auto c = grid_.ix[m];
      disp[c] = float(disp[c] * scale);
      glow_[c] = float(std::max(std::abs(double(disp[c])), glow_[c] * dec));
    }
    view.u = std::move(disp);
    view.e = glow_;
    turnPicture(grid_, view.u, view.e, view.turn);
    view.fresh = true;
  }

 private:
  std::string micName() const { return ui_->word("kmic", kickMicDefault(def.id)); }
  Outside outside() const { return micName() == "front" ? Outside{1, 0} : Outside{0, 1}; }
  void landing(std::array<double, 2> u, ModalEvent &e) {
    view.turn = model_->lugs ? 0 : std::atan2(u[1], u[0]);   // (with uneven lugs the picture is the drum's own)
    e.kin = strikeWeights(*model_, hypot(u[0], u[1]), std::atan2(u[1], u[0]));
    e.top = micWeights(*model_, std::atan2(u[1], u[0]));
  }
  /** Load a model into the kernel: at rest, or keeping the motion from the last state read back. */
  void setModel(std::shared_ptr<const KickModel> model, const std::vector<float> *from) {
    GpuLayout lay = kickLayout(*model);
    std::vector<float> st = from ? kickMoveState(*model_, lay_, *from, *model, lay) : kickRestState(lay);
    gpu_.loadModal(kernel_, lay.floats, lay.indices, st);
    model_ = std::move(model);
    lay_ = std::move(lay);
    lastState_ = std::move(st);
  }

  std::shared_ptr<const KickModel> model_;
  std::shared_ptr<const KickModel> pendingModel_;
  struct {
    const KickModel *model = nullptr;
    KickDisplay d;
  } display_;
  std::vector<float> glow_;
  bool pendingClear_ = false;
  std::optional<std::vector<float>> lastState_;
  Beater beater_{};
  double gain_ = 1;
};

/** A string instrument on the GPU: its kernel in the kit's dispatch, batch by batch like the kick's. Each batch
 * carries its events; their tables go into the kernel's next arrays just before it (in queue order). */
class GpuStringVoice : public GpuModal<StringHands> {
 public:
  GpuStringVoice(std::string id, const InstrumentDef &d, Session &s, GpuEngine &g) : GpuModal(std::move(id), d, s, g) {}

  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2>) override {
    const int c = ++cfg;
    busy = true;
    start(std::move(ui));
    const StringsDef &d = stringsDef(def.id);
    model_ = stringModel(*d.P, fs_, {}, stringTablesFor(def.id, *ui_));
    GpuKernel *k = gpu_.addModalVoice(def.id, assemblyFor(model_).id);
    if (kernel_) gpu_.release(kernel_);
    kernel_ = k;
    lay_ = stringLayout(model_);
    gpu_.loadModal(kernel_, lay_.floats, lay_.indices, stringRestState(lay_));
    const AmpKnobs amp = stringAmpFor(def.id, *ui_);
    loud_ = ampGain(d.amp, amp) * d.outGain;   // for telling silence before the amp
    begin();
    view.engine = "modes";
    view.modes = model_.M;
    pendingClear_ = false;
    ringFor({"", d.amp, amp, d.outGain});   // the ring voice runs the amp
    busy = false;
    return c == cfg;
  }
  void call(std::string_view method) override {
    if (method == "setStrings") {
      ModalEvent e;
      e.at = samp_ + 1;
      e.kind = "strings";
      e.tables = stringTablesFor(def.id, *ui_);
      queue(std::move(e));
    } else if (method == "setAmp") {
      const StringsDef &d = stringsDef(def.id);
      const AmpKnobs amp = stringAmpFor(def.id, *ui_);
      loud_ = ampGain(d.amp, amp) * d.outGain;
      ring_->amp(amp);
    }
  }
  void clear() override { pendingClear_ = true; }

 protected:
  void sendNote(std::optional<double> at, unsigned s, int fret, std::optional<Pluck> how, std::optional<double> hold, double later) override {
    ModalEvent e;
    e.at = samp_ + delayFor(at) + jsRound(later * fs_);
    if (at) e.time = *at + later;
    e.kind = "note";
    e.s = s;
    e.fret = fret;
    e.how = how;
    e.hold = hold;
    if (how)   // a late release of the string's last note doesn't damp this one (StringSim::keepLengths)
      for (ModalEvent &x : events_)
        if (x.kind == "off" && x.s == s && x.time && e.time) x.at = std::min(x.at, e.at);
    queue(std::move(e));
  }
  void sendOff(std::optional<double> at, unsigned s, double damp) override {
    ModalEvent e;
    e.at = samp_ + delayFor(at);
    e.time = at;
    e.kind = "off";
    e.s = s;
    e.damp = damp;
    // a string let go before the strum reaches it isn't played (as StringSim: by the times they were played, since the
    // clock may have gone on since the note was placed); a note still to come keeps its length
    std::erase_if(events_, [&](const ModalEvent &x) {
      if (x.kind != "note" || !x.how || x.s != s) return false;
      return x.time && e.time ? (*x.time - *e.time) * fs_ > 0.5 : x.at > e.at;
    });
    for (const ModalEvent &x : events_)
      if (x.kind == "note" && x.how && x.s == s && x.time && e.time) {
        const double least = x.at + jsRound((*e.time - *x.time) * fs_);
        if (e.at < least - 1) e.at = least;
      }
    queue(std::move(e));
  }
  void sendBend(std::optional<double> at, unsigned s, double semis, double vib) override {
    ModalEvent e;
    e.at = samp_ + delayFor(at);
    e.kind = "bend";
    e.s = s;
    e.semis = semis;
    e.vib = vib;
    queue(std::move(e));
  }
  /** One of the voice's events as the kernel's: its table writes and events, at offset off in the batch. */
  Lowered lower(const ModalEvent &e, int off) override {
    StringModel &m = model_;
    Lowered out;
    const auto add = [&](StringChange x) {
      for (StringWrite &w : x.writes) out.writes.push_back(std::move(w));
      x.event.at = off;
      out.events.push_back(std::move(x.event));
    };
    if (e.kind == "note") {
      if (e.hold) out.events.push_back(stringDamp(e.s, *e.hold, off));
      if (e.fret != m.frets[e.s]) add(stringFret(m, e.s, e.fret, off));
      if (e.how) add(stringPluck(m, e.s, *e.how, off));
    } else if (e.kind == "off") {
      out.events.push_back(stringDamp(e.s, e.damp, off));
    } else if (e.kind == "bend") {
      out.events.push_back(stringBend(m, e.s, e.semis, e.vib, off));
    } else if (e.kind == "strings") {
      m.opts = e.tables;
      for (unsigned s = 0; s < m.Ns.size(); s++) add(stringFret(m, s, m.frets[s], off));
    }
    return out;
  }
  /** The strings whose next tables an event writes. */
  std::vector<std::string> touches(const ModalEvent &e) override {
    std::vector<std::string> t;
    if (e.kind == "strings")
      for (unsigned s = 0; s < model_.Ns.size(); s++) t.push_back(std::to_string(s));
    else if (e.kind == "note") t.push_back(std::to_string(e.s));
    return t;
  }
  unsigned cost(const ModalEvent &e) override { return e.kind == "note" ? 3 : e.kind == "strings" ? unsigned(model_.Ns.size()) : 1; }
  void keep() override { kept_ = {model_.frets, model_.betas, model_.opts}; }   // lower() moves them on
  void restore() override {
    model_.frets = kept_.frets;
    model_.betas = kept_.betas;
    model_.opts = kept_.opts;
  }
  void between() override {
    if (!pendingClear_) return;
    model_ = stringModel(*stringsDef(def.id).P, fs_, model_.frets, model_.opts);
    lay_ = stringLayout(model_);
    gpu_.loadModal(kernel_, lay_.floats, lay_.indices, stringRestState(lay_));
    ring_->clear();
    pendingClear_ = false;
  }
  bool holding() const override { return pendingClear_; }
  std::vector<std::uint8_t> params(unsigned n, const std::vector<AsmEventAt> &events) override { return stringParams(model_, lay_, n, events); }
  std::vector<float> output(const std::vector<float> &s, unsigned n) override { return {s.begin(), s.begin() + n}; }
  double loudness() const override { return loud_; }
  void onVis(std::vector<float> &&v) override {
    if (++frames_ % 2 != 0) return;
    const StringModel &m = model_;
    const std::size_t ou = lay_.off.at("u");
    view.strings.resize(m.Ns.size());
    for (unsigned s = 0; s < m.Ns.size(); s++) {
      const unsigned N = m.Ns[s];
      auto &out = view.strings[s];
      out.fret = m.frets[s];
      out.y.assign(48, 0.0f);
      stringShape(m, s, std::span<const float>(v).subspan(ou + m.starts[s], 2 * N), N, fretLength(m.frets[s], m.P.scale), out.y);
    }
  }

 private:
  StringModel model_;
  struct {
    std::vector<int> frets;
    std::vector<double> betas;
    TableOpts opts;
  } kept_;
  double loud_ = 1;
  bool pendingClear_ = false;
};

}  // namespace

std::unique_ptr<Voice> GpuVoices::make(std::string id, const InstrumentDef &def, Session &session) {
  if (def.kind == "grid") return std::make_unique<GpuGridVoice>(std::move(id), def, session, *spec(def.id), gpu);
  if (def.kind == "kick") return std::make_unique<GpuKickVoice>(std::move(id), def, session, gpu);
  if (def.kind == "strings") return std::make_unique<GpuStringVoice>(std::move(id), def, session, gpu);
  throw std::invalid_argument("no GPU voice for " + def.kind);
}

}  // namespace resonant
