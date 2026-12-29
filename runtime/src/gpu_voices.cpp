// The GPU's voices: see resonant/gpu_voices.hpp.
#include "resonant/gpu_voices.hpp"

#include <algorithm>
#include <cmath>

#include "resonant/geometry.hpp"
#include "resonant/params.hpp"
#include "resonant/sim.hpp"

namespace resonant {

namespace {

inline double jsRound(double x) { return std::floor(x + 0.5); }

/** A grid instrument: its grid on the GPU; its samples go to its ring in the mix (which applies the pickup), wherever the mix is. */
class GpuGridVoice : public Voice {
 public:
  GpuGridVoice(std::string id, const InstrumentDef &d, Session &s, const Spec &spec, GpuEngine &g)
      : Voice(std::move(id), d, s), gpu_(g), spec_(spec), lay_(layout(spec)) {
    backend = "gpu";
  }

  bool configure(std::shared_ptr<Settings> ui, std::array<double, 2> mic) override {
    ++cfg;
    busy = true;
    setup(std::move(ui), mic);
    produced_.reset();
    GpuKernel *k = gpu_.addVoice(spec_, grid_);   // part of the kit: one dispatch for every GPU voice
    if (kernel_) gpu_.release(kernel_);
    kernel_ = k;
    audio().voice(this->id, RingSetup{spec_.id});
    postMix();
    wake();
    busy = false;
    return true;
  }
  std::vector<double> controlParams() const override { return {P_.begin(), P_.begin() + std::ptrdiff_t(spec_.params.size())}; }
  unsigned maxGrid() const override { return gpu_.maxGrid(spec_); }
  void update() override {
    const unsigned K = stepsFor(spec_, ui_->setting(def), fs_, grid_.R);
    // the step length changes: the grid is retimed (queued between batches), keeping the motion
    if (K != K_ && !busy) gpu_.retime(double(K) / K_, kernel_);
    const bool stepsChanged = K != K_;
    const std::vector<double> prev = P_;
    K_ = K;
    P_ = paramsFor(spec_, ui_->setting(def), fs_, K_, grid_.R);
    rampTo(ex_, spec_, P_.data(), prev.data(), fs_, stepsChanged);   // the ramped parameters glide there
    wake();
  }
  void setMic(std::array<double, 2> u) override {
    mic_ = u;
    ex_.mk = micCell();
  }
  void clear() override { gpu_.clear(kernel_); }
  void drop() override {
    Voice::drop();
    cfg++;
    if (kernel_) gpu_.release(kernel_);
    kernel_ = nullptr;
  }

  void tick(const Clock &clock) override {
    behind_ = false;
    if (busy || asleep_) return;
    // more than one may hold: equal parts (a short batch costs the GPU nearly as much as a long one: Auto would take it for overloaded)
    const int want = batchFor(clock), most = spec_.stick ? int(STICK_CAPACITY) : want, k = want > most ? want / ((want + most - 1) / most) : want;
    if (k <= 0) return;
    const std::optional<double> was = produced_;
    play(unsigned(k), clock);
    behind_ = k < want && !asleep_ && produced_ != was;   // (sent, not refused: too many in flight)
  }
  bool behind() const override { return behind_; }

 protected:
  void strike(std::array<double, 2> u, std::optional<double> vel, std::optional<double> at) override {
    wake();
    const auto [x, y] = gridPos(u);
    const HitShape &s = spec_.hit;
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
  void setup(std::shared_ptr<Settings> ui, std::array<double, 2> mic) {
    ui_ = std::move(ui);
    // the grid: the piece's own size on the GPU, if it chose one, within what the GPU holds
    const unsigned max = gpu_.maxGrid(spec_);
    std::string piece;
    for (const std::string &p : session_.pieces())
      if (session_.voice(p) == this) piece = p;
    const auto chosen = session_.gridSizeOf(piece, true);
    const unsigned step = spec_.plate > 0 ? 4 : 2;   // (the kernels and the microphone take its cells two by two; two plates: each on an even half)
    const unsigned G = std::max(spec_.coarsest, std::min(max, chosen.value_or(spec_.gpu.G))) / step * step;
    const double R = (spec_.gpu.R * G) / spec_.gpu.G;
    grid_ = buildGrid(spec_, G, R, ui_->word("shape", ""), ownValues(spec_, ui_->setting(def)));
    fs_ = ui_->num("simRate", NAN);
    pickup_.set(spec_.pickup, float(pickupGain(spec_.pickup, spec_.gain, REF_RATE, fs_)), pickupNear(spec_.nearHz, fs_));
    K_ = stepsFor(spec_, ui_->setting(def), fs_, R);
    P_ = paramsFor(spec_, ui_->setting(def), fs_, K_, R);
    mic_ = mic;
    ex_ = Excitation{};
    ex_.frad = engine::fingerRadius * R;
    ex_.mk = micCell();
    if (!pedal_) pedal_ = ui_->num("pedal");
    if (const auto rod = rodAt(pedalRates().calm)) ex_.act = Actuator{std::max(0.0, rod->first), 0, rod->first, rod->second};   // (as GridVoice::configure)
  }
  /** Asleep: the picture still. */
  void slept() {
    naps_++;
    view.asleep = true;
    std::fill(view.u.begin(), view.u.end(), 0.0f);
    std::fill(view.e.begin(), view.e.end(), 0.0f);
    view.fresh = true;
  }
  /** A batch's timings, into the view: the GPU's share of its audio time (wall, and the kit's own). */
  std::function<void(double, std::optional<double>, double)> timed() {
    return [this](double wallMs, std::optional<double> gpuMs, double audioMs) {
      view.load = wallMs / audioMs;
      view.gpuLoad = gpuMs ? *gpuMs / audioMs : -1;
      view.timings++;
    };
  }
  /** Sim samples from now until audio time at (1: as soon as possible). */
  int delayFor(std::optional<double> at) {
    // from what it has produced, or (asleep, or before its first batch) from now: its next batch starts there
    // (asleep: what it produced before it slept is stale, and an event is lowered before queue() wakes it)
    const double rate = audio().rate(), from = produced_ && !asleep_ ? *produced_ : audio().now() * rate;
    if (!at) return 1;
    return int(std::max(1.0, jsRound(((*at * rate - from) * fs_) / rate)));
  }
  void wake() {
    if (asleep_) {
      asleep_ = false;
      view.asleep = false;
      produced_.reset();
    }
    quiet_ = 0;
  }
  /** Sound-card samples a batch of k simulation samples sends. */
  void sent(unsigned k, const Clock &clock) { *produced_ += (double(k) * clock.rate) / fs_; }
  /** The batch's size: keep clock.ahead seconds ahead of the audio clock (without audio yet, a frame's worth). */
  int batchFor(const Clock &clock) {
    if (!clock.running) return int(jsRound(fs_ / 60));
    const double out = clock.rate, t = clock.now * out;
    if (!produced_ || *produced_ < t) produced_ = t;
    return int(std::min(double(clock.maxBatch), jsRound(((t + clock.ahead * out - *produced_) * fs_) / out)));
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
    quiet_ = quietAfter(quiet_, peakOf(heard_), double(s.size()) / fs_, pushing(), silenceAt(ex_.act.z));
    if (quiet_ > SLEEP_AFTER && !asleep_) {
      asleep_ = true;
      audio().to(id, RingMsg{RingIdle{}});
      slept();
    }
  }
  /** A batch of k samples on the GPU. */
  void play(unsigned k, const Clock &clock) {
    const bool send = clock.running;
    Excitation ex = ex_;
    std::vector<std::uint8_t> block(lay_.size);
    packParams(spec_, lay_, ex, P_.data(), K_, k, fs_, block.data());
    GpuOn on;
    on.samples = [this, send, nap = naps_](std::vector<float> &&s) {
      if (nap != naps_) return;
      if (send) audio().to(id, RingMsg{RingSamples{{s.begin(), s.end()}, fs_}});
      listen(s);
    };
    view.engine = "grid";
    on.timing = timed();
    on.vis = [this](std::vector<float> &&v) {   // the picture: the displacement and the glow (v: u | prev | e, NN each)
      if (asleep_) return;
      const std::size_t NN = grid_.NN;
      view.u.assign(v.begin(), v.begin() + std::ptrdiff_t(NN));
      view.e.assign(v.begin() + std::ptrdiff_t(2 * NN), v.begin() + std::ptrdiff_t(3 * NN));
      view.fresh = true;
    };
    if (!gpu_.dispatch(kernel_, k, block.data(), block.size(), fs_, std::move(on))) return;
    ex_ = std::move(ex);
    if (send) sent(k, clock);
  }

  GpuEngine &gpu_;
  GpuKernel *kernel_ = nullptr;
  bool asleep_ = false;
  // times it fell asleep: a batch still on its way then is dropped (silence, but the ring would take the voice for playing,
  // and dry until its next stroke, which keeps every voice's sound further ahead for nothing)
  unsigned naps_ = 0;
  std::optional<double> produced_;   // sound-card samples sent so far: none until the first batch or after sleeping
  double quiet_ = 0;
  const Spec &spec_;
  const Layout lay_;
  std::vector<double> P_;
  Excitation ex_;
  bool behind_ = false;
  Pickup pickup_{0, 1};         // for telling silence: the ring has its own
  std::vector<float> heard_;
};

}  // namespace

std::unique_ptr<Voice> GpuVoices::make(std::string id, const InstrumentDef &def, Session &session) {
  if (def.kind != "grid") throw std::invalid_argument("no GPU voice for " + def.kind);   // (def.cpuOnly: the session asks for none)
  return std::make_unique<GpuGridVoice>(std::move(id), def, session, *spec(def.id), gpu);
}

}  // namespace resonant
