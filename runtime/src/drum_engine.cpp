// The two-head drums played: the model and its state (resonant/drum.hpp). What runs every sample is in drum_step.cpp.
#include <algorithm>
#include <cmath>
#include <map>

#include "drum_parts.hpp"
#include "drum_state.hpp"

namespace resonant {

using namespace drumparts;

namespace {
/** The beater a little off the heads, and nothing moving. */
DrumState::Moving atRest() {
  DrumState::Moving o;
  o.zb = -0.02f;
  o.r[0] = o.r[1] = float(std::sqrt(2e-12));
  return o;
}

std::unique_ptr<DrumState> drumState(const DrumModel &m) {
  auto s = std::make_unique<DrumState>();
  s->now = atRest();
  for (auto *v : {&s->u, &s->up, &s->F}) v->assign(m.M, 0.0f);
  for (auto *v : {&s->q, &s->qp, &s->z}) v->assign(m.NC, 0.0f);
  s->KIN.assign(m.KIN.begin(), m.KIN.end());
  s->TOP.assign(m.TOP.begin(), m.TOP.end());
  s->TOS.assign(m.TOS.begin(), m.TOS.end());
  s->around.assign(std::size_t(std::max(1.0, m.front.delay)), 0.0f);
  s->floor.assign(std::size_t(std::max(1.0, m.floorDelay)), 0.0f);
  if (m.wires) {
    s->w0.assign(std::size_t(WIRES) * (POINTS + 2), 0);   // flat across the head, but for their ends
    for (unsigned l = 0; l < WIRES; l++) s->w0[l * (POINTS + 2)] = s->w0[l * (POINTS + 2) + POINTS + 1] = m.wires->wp[l];
    s->w1 = s->w0;
    s->wd.assign(std::size_t(WIRES) * POINTS, 0);
  }
  return s;
}
}  // namespace

DrumEngine::DrumEngine() = default;
DrumEngine::~DrumEngine() = default;
DrumEngine::DrumEngine(const DrumEngine &o)
    : still_(o.still_),
      model_(o.model_),
      s_(o.s_ ? std::make_unique<DrumState>(*o.s_) : nullptr),
      touches_(o.touches_),
      outside_(o.outside_),
      beater_(o.beater_),
      inside_(o.inside_),
      front_(o.front_) {}

void DrumEngine::setModel(std::shared_ptr<const DrumModel> m) {
  const std::shared_ptr<const DrumModel> was = std::move(model_);
  const std::unique_ptr<DrumState> old = std::move(s_);
  model_ = std::move(m);
  s_ = drumState(*model_);
  still_.reset();
  setBeater(beater_ ? *beater_ : Beater{3e8, 2.3, 0.3});
  if (!was) {
    if (model_->wires) settle();
    return;
  }
  // keep the motion: the same modes by identity, the air, the beater, the room and the stretch
  std::map<std::string, std::size_t> at;
  for (std::size_t i = 0; i < was->ids.size(); i++) at[was->ids[i]] = i;
  for (std::size_t i = 0; i < model_->ids.size(); i++) {
    const auto it = at.find(model_->ids[i]);
    if (it == at.end()) continue;
    s_->u[i] = old->u[it->second];
    s_->up[i] = old->up[it->second];
  }
  if (was->NC == model_->NC) {
    s_->q = old->q;
    s_->qp = old->qp;
  }
  s_->now = old->now;
  if (was->KIN == model_->KIN) s_->OTHER = old->OTHER;
  else s_->now.other = {};   // (its place on the new heads isn't known)
  if (was->wires && model_->wires) {   // the wires go on as they lie
    s_->w0 = old->w0;
    s_->w1 = old->w1;
    s_->wd = old->wd;
  }
  if (was->floorDelay == model_->floorDelay) {   // and what is on its way off the floor
    s_->floor = old->floor;
    s_->floorAt = old->floorAt;
  }
  setTop(mic());   // the close mic's history through the new weights
}

void DrumEngine::settle() {
  // laid flat across the head they pull it up and rattle on it for a moment: that moment, played ahead of time with a loss that stills them
  // (once for a model: the next engine to play it starts from there)
  const std::array<double, 5> with{beater_->K, beater_->p, beater_->lam, outside_.front, outside_.top};
  {
    std::lock_guard<std::mutex> g(model_->cacheLock);
    if (const auto &s = model_->settled; s && s->with == with) {
      still_ = s->state;
      *s_ = *still_;
      return;
    }
  }
  const unsigned n = unsigned(jsRound(0.075 * model_->fs));
  std::vector<float> inside(n), front(n);
  s_->still = float(300 * model_->h);
  drumSteps(*model_, *s_, n, inside.data(), front.data());
  s_->still = 0;
  std::fill(s_->floor.begin(), s_->floor.end(), 0.0f);
  std::fill(s_->around.begin(), s_->around.end(), 0.0f);
  setTop(mic());
  still_ = std::make_shared<const DrumState>(*s_);
  std::lock_guard<std::mutex> g(model_->cacheLock);
  model_->settled = std::make_shared<const DrumModel::Settled>(DrumModel::Settled{with, still_});
}

void DrumEngine::rebuild(std::shared_ptr<const DrumModel> m) {
  if (!model_) return setModel(std::move(m));
  const std::shared_ptr<const DrumModel> was = model_;
  const std::vector<float> kin(s_->KIN.begin(), s_->KIN.end()), top = mic(), line = s_->around, under = s_->floor;
  const unsigned pos = s_->aroundAt, upos = s_->floorAt;
  setModel(std::move(m));
  // one step back is as far back as the new step is long
  const double ratio = was->fs / model_->fs;   // the new step over the old
  if (ratio != 1) {
    const auto back = [&](const auto &now, auto &prev) { retime(now.data(), prev.data(), prev.data(), now.size(), 1 / ratio); };
    back(s_->u, s_->up);
    back(s_->q, s_->qp);
    if (was->wires && model_->wires) back(s_->w0, s_->w1);
    for (float &r : s_->now.r) r *= float(ratio);   // ~ G sqrt(2 beta), beta scaled by h^2
  }
  // what is on its way to the front mic, and off the floor: at the new spacing (oldest first)
  const auto onWay = [&](std::vector<float> &to, unsigned &at, const std::vector<float> &line, std::size_t pos) {
    const std::size_t D = line.size(), N = to.size();
    for (std::size_t j = 0; j < N; j++) {
      const double x = std::clamp((double(j) + 0.5) * double(D) / double(N) - 0.5, 0.0, double(D - 1)), f = x - std::floor(x);
      const std::size_t i = std::size_t(x);
      to[j] = float((1 - f) * line[(pos + i) % D] + f * line[(pos + std::min(i + 1, D - 1)) % D]);
    }
    at = 0;
  };
  onWay(s_->around, s_->aroundAt, line, pos);
  onWay(s_->floor, s_->floorAt, under, upos);
  // where the last stroke landed, and the close mic as it stands to it
  setKin(was->KIN == model_->KIN ? kin : model_->KIN);
  setTop(was->TOP0 == model_->TOP0 && was->TOS0 == model_->TOS0 ? top : mic());
}

std::vector<float> DrumEngine::mic() const {
  std::vector<float> w(s_->TOP.begin(), s_->TOP.end());
  w.insert(w.end(), s_->TOS.begin(), s_->TOS.end());
  return w;
}

void DrumEngine::setBeater(const Beater &b) {
  beater_ = b;
  if (!model_) return;
  s_->Kb = float(b.K);
  s_->pb = float(b.p);
  s_->lb = float(b.lam);
  s_->gFront = float(model_->front.gain * outside_.front);
  s_->gTop = float(outside_.top);
}

void DrumEngine::setKin(std::span<const float> w) {
  if (!model_ || w.size() != model_->M) return;
  if (s_->now.buzz != 0) s_->OTHER = s_->KIN;   // (a stick still bouncing stays where it is)
  s_->KIN.assign(w.begin(), w.end());
}

void DrumEngine::setTop(std::span<const float> w) {
  if (!model_ || w.size() != 2 * std::size_t(model_->M)) return;
  const std::size_t M = model_->M;
  s_->TOP.assign(w.begin(), w.begin() + std::ptrdiff_t(M));
  s_->TOS.assign(w.begin() + std::ptrdiff_t(M), w.end());
  // the mic's last two readings, as the new weights read the heads: else its acceleration jumps
  const auto reads = [&](const Floats &how, const Floats &u, std::size_t from, std::size_t to) {
    double a = 0;
    for (std::size_t i = from; i < to; i++) a += double(how[i]) * double(u[i]);
    return float(a);
  };
  const std::size_t Mb = model_->Mb;
  s_->wm1 = reads(s_->TOP, s_->u, 0, Mb);
  s_->wm2 = reads(s_->TOP, s_->up, 0, Mb);
  s_->xm1 = reads(s_->TOS, s_->u, 0, Mb);
  if (snare()) {   // the bottom head's, off the floor
    s_->fm1 = reads(s_->TOP, s_->u, Mb, M);
    s_->fm2 = reads(s_->TOP, s_->up, Mb, M);
    s_->fx1 = reads(s_->TOS, s_->u, Mb, M);
  }
}

void DrumEngine::setOutside(const Outside &o) {
  outside_ = o;
  if (model_) setBeater(*beater_);
}

void DrumEngine::stroke(double v, double hold, bool buzz) { touches_ = {{true, v, hold, buzz}}; }
void DrumEngine::release() { touches_.push_back({false}); }
bool DrumEngine::holding() const {
  if (!model_) return false;
  return touches_.empty() ? s_->now.hold > 0 : touches_.back().stroke && touches_.back().hold > 0;
}

void DrumEngine::reset() {
  if (!model_) return;
  touches_.clear();
  if (still_) {   // the snare's wires as they first lay
    *s_ = *still_;
    setBeater(*beater_);
    return;
  }
  if (snare()) {   // retuned since: its wires laid on it afresh
    const auto m = std::move(model_);
    model_.reset();
    return setModel(m);
  }
  for (Floats *v : {&s_->u, &s_->up, &s_->q, &s_->qp}) std::fill(v->begin(), v->end(), 0.0f);
  std::fill(s_->around.begin(), s_->around.end(), 0.0f);
  s_->now = atRest();
  s_->wm1 = s_->wm2 = s_->xm1 = 0;
}

std::pair<std::span<const float>, std::span<const float>> DrumEngine::run(unsigned n) {
  inside_.resize(n);
  front_.resize(n);
  for (const Touch &t : touches_) {
    if (t.stroke) drumStroke(*model_, *s_, float(t.v), float(t.hold), t.buzz);
    else s_->now.hold = 0;
  }
  touches_.clear();
  drumSteps(*model_, *s_, n, inside_.data(), front_.data());
  return {inside_, front_};
}

void DrumEngine::field(const DrumDisplay &display, std::span<float> out) const {
  const std::size_t NI = out.size();
  std::fill(out.begin(), out.end(), 0.0f);
  for (std::size_t q = 0; q < display.idx.size(); q++) {
    const double a = s_->u[std::size_t(display.idx[q])];
    if (a == 0) continue;
    for (std::size_t n = 0; n < NI; n++) out[n] = float(double(out[n]) + a * double(display.basis[q * NI + n]));
  }
}

std::pair<double, double> DrumEngine::beaterState() const { return {s_->now.Fc, s_->now.zb}; }

void DrumEngine::show(std::map<std::string, std::vector<float>> &arrays, std::map<std::string, double> &values) const {
  const DrumState &S = *s_;
  const DrumState::Moving &o = S.now;
  for (const auto &[name, v] : {std::pair{"u", &S.u}, {"up", &S.up}, {"KIN", &S.KIN}, {"TOP", &S.TOP}, {"TOS", &S.TOS}, {"q", &S.q}, {"qp", &S.qp}})
    arrays[name].assign(v->begin(), v->end());
  arrays["dbuf"] = S.around;
  for (const auto &[name, v] : std::initializer_list<std::pair<const char *, double>>{
           {"UMm", o.UMm}, {"UMf0", o.UMf[0]}, {"UMf1", o.UMf[1]}, {"Qf0", o.Qf[0]}, {"Qf1", o.Qf[1]}, {"zb", o.zb}, {"vb", o.vb}, {"hold", o.hold}, {"push", o.push},
           {"dprev", o.dprev}, {"Fc", o.Fc}, {"wm1", S.wm1}, {"wm2", S.wm2}, {"xm1", S.xm1}, {"mx", o.mx}, {"my1", o.my1}, {"my2", o.my2}, {"r_batter", o.r[0]},
           {"r_reso", o.r[1]}, {"UnPrev", o.UnPrev}, {"UfPrev", o.UfPrev}, {"round", o.round}, {"dpos", S.aroundAt}})
    values[name] = v;
  if (!snare()) return;
  for (const auto &[name, v] : {std::pair{"fbuf", &S.floor}, {"w0", &S.w0}, {"w1", &S.w1}, {"wd", &S.wd}}) arrays[name] = *v;
  for (const auto &[name, v] : std::initializer_list<std::pair<const char *, double>>{{"fm1", S.fm1}, {"fm2", S.fm2}, {"fx1", S.fx1}, {"fpos", S.floorAt}}) values[name] = v;
}

}  // namespace resonant
