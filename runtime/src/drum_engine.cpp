// The two-head drums played: the model on its assembly (resonant/drum.hpp).
#include <algorithm>
#include <cmath>
#include <map>

#include "drum_parts.hpp"

namespace resonant {

using namespace drumparts;

namespace {
/** The states that carry over when a drum is retuned (src/parts/drum2.js): all of them. */
const char *const DRUM2_CARRY[] = {"r_batter", "r_reso", "UMm", "UMf0", "UMf1", "Qf0", "Qf1", "zb",
                                   "vb", "hold", "push", "dprev", "UnPrev", "UfPrev", "wm1", "wm2", "xm1", "Fc", "mx", "my1", "my2", "round"};
}  // namespace

AsmModel drum2Model(const DrumModel &m) {
  const unsigned M = m.M, NC = m.NC, nnz = unsigned(m.val.size());
  const unsigned DLEN = unsigned(std::max(1.0, m.front.delay));
  const double h = m.h;
  AsmModel A;
  A.counts = {{"M", M}, {"e0", m.Mb}, {"e1", M}, {"NC", NC}, {"nnz", nnz}, {"DLEN", DLEN}};
  A.arrays = {{"K1", m.K1}, {"K2", m.K2}, {"UD", m.UD}, {"UDH", m.UDH}, {"LAM", m.LAM}, {"VOL", m.VOL}, {"KIN", m.KIN},
              {"TOP", m.TOP}, {"TOS", m.TOS}, {"KINn", m.KIN}, {"TOPn", m.TOP}, {"TOSn", m.TOS}, {"CW", m.CW}, {"B1", m.B1}, {"B2", m.B2},
              {"CUDH", m.CUDH}, {"OUT", m.OUT}, {"val", m.val}};
  A.indices = {{"rowPtr", std::vector<std::uint32_t>(m.rowPtr.begin(), m.rowPtr.end())},
               {"col", std::vector<std::uint32_t>(m.col.begin(), m.col.end())}};
  A.params = {{"h", h}, {"betaB", m.betaB * h * h}, {"betaR", m.betaR * h * h}, {"eps", 1e-12}, {"stretch", m.stretch},
              {"Mm", m.room.Mm}, {"Rm", m.room.Rm}, {"Mf", m.room.Mf}, {"Rf", m.room.Rf}, {"Cf", m.room.Cf},
              {"mb", m.beaterMass}, {"foot", m.P.foot}, {"leg", m.P.leg}, {"back", m.P.back}, {"micKeep", 1 / (1 + 2 * PI * m.P.micCut * h)}, {"gFront", m.front.gain}, {"shade", 1 / (1 + m.P.a / C_AIR / h)}, {"gTop", 0}};
  A.init = {{"r_batter", std::sqrt(2e-12)}, {"r_reso", std::sqrt(2e-12)}, {"zb", -0.02}};
  if (m.floorDelay > 0) A.counts["FDL"] = unsigned(m.floorDelay);
  if (m.wires) {
    const WireModel &W = *m.wires;
    A.counts.insert({{"QP", W.QP}, {"NV", W.NV}, {"ce0", W.ends[0]}, {"ce1", W.ends[1]}, {"ce2", W.ends[2]}, {"nFQ", unsigned(W.FQ.size())}, {"nGG", unsigned(W.GG.size())},
                     {"nWR", WIRES}, {"nWV", unsigned(W.WV.size())}, {"nWS", WIRES * (POINTS + 2)}, {"nWP", WIRES * POINTS}});
    A.arrays.insert({{"WV", W.WV}, {"FQ", W.FQ}, {"GG", W.GG}, {"GS", W.GS}, {"WC", W.wc}, {"WP", W.wp}});
    std::vector<float> w(std::size_t(WIRES) * (POINTS + 2), 0);   // flat across the head, but for their ends
    for (unsigned l = 0; l < WIRES; l++) w[l * (POINTS + 2)] = w[l * (POINTS + 2) + POINTS + 1] = W.wp[l];
    A.arrays["w0"] = A.arrays["w1"] = w;
    for (const auto &p : {std::pair{"wim", W.im}, {"wkc", W.kc}, {"wdck", W.dck}, {"wloss", W.wloss}, {"wbend", W.wbend}, {"wset", 0.0}}) A.params.push_back(p);
  }
  return A;
}

DrumEngine::DrumEngine(const DrumEngine &o)
    : model_(o.model_),
      c_(o.c_ ? std::make_unique<Assembly>(*o.c_) : nullptr),
      events_(o.events_),
      outside_(o.outside_),
      beater_(o.beater_),
      inside_(o.inside_),
      front_(o.front_) {}

void DrumEngine::setModel(std::shared_ptr<const DrumModel> m) {
  struct Old {
    std::vector<std::string> ids;
    unsigned NC;
    std::vector<float> u, up, q, qp;
    std::vector<std::pair<const char *, double>> s;
  };
  std::optional<Old> old;
  if (model_) {
    Old o{model_->ids, model_->NC, {}, {}, {}, {}, {}};
    for (auto [name, v] : {std::pair{"u", &o.u}, {"up", &o.up}, {"q", &o.q}, {"qp", &o.qp}}) {
      auto a = c_->array(name);
      v->assign(a.begin(), a.end());
    }
    for (const char *k : DRUM2_CARRY) o.s.emplace_back(k, c_->get(k));
    old = std::move(o);
  }
  static const AssemblyDef &DRUM2 = *resonant::assembly("drum2"), &SNARE2 = *resonant::assembly("snare2");
  const bool wired = old && model_->wires && m->wires;
  std::vector<float> w0, w1, wd, fbuf;   // the wires go on as they lie, and what is on its way off the floor
  const double fpos = old && snare() && model_->floorDelay == m->floorDelay ? c_->get("fpos") : -1;
  if (fpos >= 0) {
    const auto a = c_->array("fbuf");
    fbuf.assign(a.begin(), a.end());
  }
  if (wired)
    for (auto [name, v] : {std::pair{"w0", &w0}, {"w1", &w1}, {"wd", &wd}}) {
      const auto a = c_->array(name);
      v->assign(a.begin(), a.end());
    }
  c_ = std::make_unique<Assembly>(m->wires || m->floorDelay > 0 ? SNARE2 : DRUM2, drum2Model(*m));
  still_.clear();
  model_ = std::move(m);
  setBeater(beater_ ? *beater_ : Beater{3e8, 2.3, 0.3});
  if (old) {   // keep the motion: the same modes by identity, the air, the beater, the room and r
    std::map<std::string, std::size_t> at;
    for (std::size_t i = 0; i < old->ids.size(); i++) at[old->ids[i]] = i;
    auto u = c_->array("u"), up = c_->array("up");
    for (std::size_t i = 0; i < model_->ids.size(); i++) {
      auto it = at.find(model_->ids[i]);
      if (it == at.end()) continue;
      u[i] = old->u[it->second];
      up[i] = old->up[it->second];
    }
    if (old->NC == model_->NC) {
      std::copy(old->q.begin(), old->q.end(), c_->array("q").begin());
      std::copy(old->qp.begin(), old->qp.end(), c_->array("qp").begin());
    }
    for (const auto &[k, v] : old->s) c_->set(k, v);
    if (wired)
      for (auto [name, v] : {std::pair{"w0", &w0}, {"w1", &w1}, {"wd", &wd}}) std::copy(v->begin(), v->end(), c_->array(name).begin());
    if (fpos >= 0) {
      std::copy(fbuf.begin(), fbuf.end(), c_->array("fbuf").begin());
      c_->set("fpos", fpos);
    }
    setTop(mic());   // the close mic's history through the new weights
  } else if (model_->wires) {
    settle();
  }
}

void DrumEngine::settle() {
  // laid flat across the head they pull it up and rattle on it for a moment: that moment, played ahead of time with a loss that stills them
  // (once for a model: the next engine to play it starts from there)
  const std::array<double, 5> with{beater_->K, beater_->p, beater_->lam, outside_.front, outside_.top};
  {
    std::lock_guard<std::mutex> g(model_->cacheLock);
    if (const auto &s = model_->settled; s && s->with == with) {
      still_ = s->block;
      c_->restore(still_);
      return;
    }
  }
  c_->set("wset", 300 * model_->h);
  for (unsigned left = unsigned(jsRound(0.075 * model_->fs)); left;) {
    const unsigned n = std::min(OUT_MAX, left);
    c_->run(n);
    left -= n;
  }
  c_->set("wset", 0);
  auto buf = c_->array("fbuf"), line = c_->array("dbuf");
  std::fill(buf.begin(), buf.end(), 0.0f);
  std::fill(line.begin(), line.end(), 0.0f);
  setTop(mic());
  still_.assign(c_->block().begin(), c_->block().end());
  std::lock_guard<std::mutex> g(model_->cacheLock);
  model_->settled = std::make_shared<const DrumModel::Settled>(DrumModel::Settled{with, still_});
}

void DrumEngine::rebuild(std::shared_ptr<const DrumModel> m) {
  if (!model_) return setModel(std::move(m));
  const std::shared_ptr<const DrumModel> was = model_;
  const auto take = [&](const char *n) {
    const auto a = c_->array(n);
    return std::vector<float>(a.begin(), a.end());
  };
  const std::vector<float> kin = take("KIN"), top = mic(), line = take("dbuf"), under = snare() ? take("fbuf") : std::vector<float>{};
  const std::size_t pos = std::size_t(c_->get("dpos")), upos = snare() ? std::size_t(c_->get("fpos")) : 0;
  const bool wired = was->wires && m->wires;
  setModel(std::move(m));
  // one step back is as far back as the new step is long
  const double ratio = was->fs / model_->fs;   // the new step over the old
  const auto back = [&](const char *now, const char *prev) {
    const auto u = c_->array(now), up = c_->array(prev);
    retime(u.data(), up.data(), up.data(), u.size(), 1 / ratio);
  };
  if (ratio != 1) {
    back("u", "up");
    back("q", "qp");
    if (wired) back("w0", "w1");
    for (const char *r : {"r_batter", "r_reso"}) c_->set(r, c_->get(r) * ratio);   // ~ G sqrt(2 beta), beta scaled by h^2
  }
  // what is on its way to the front mic, and off the floor: at the new spacing (oldest first)
  const auto onWay = [&](const char *buf, const char *at, const std::vector<float> &line, std::size_t pos) {
    const auto to = c_->array(buf);
    const std::size_t D = line.size(), N = to.size();
    for (std::size_t j = 0; j < N; j++) {
      const double x = std::clamp((double(j) + 0.5) * double(D) / double(N) - 0.5, 0.0, double(D - 1)), f = x - std::floor(x);
      const std::size_t i = std::size_t(x);
      to[j] = float((1 - f) * line[(pos + i) % D] + f * line[(pos + std::min(i + 1, D - 1)) % D]);
    }
    c_->set(at, 0);
  };
  onWay("dbuf", "dpos", line, pos);
  if (!under.empty() && snare()) onWay("fbuf", "fpos", under, upos);
  // where the last stroke landed, and the close mic as it stands to it
  setKin(was->KIN == model_->KIN ? kin : model_->KIN);
  setTop(was->TOP0 == model_->TOP0 && was->TOS0 == model_->TOS0 ? top : mic());
}

std::vector<float> DrumEngine::mic() const {
  std::vector<float> w;
  for (const char *n : {"TOP", "TOS"}) {
    const auto a = c_->array(n);
    w.insert(w.end(), a.begin(), a.end());
  }
  return w;
}

void DrumEngine::setBeater(const Beater &b) {
  beater_ = b;
  if (!model_) return;
  c_->set("Kb", b.K);
  c_->set("pb", b.p);
  c_->set("lb", b.lam);
  c_->set("gFront", model_->front.gain * outside_.front);
  c_->set("gTop", outside_.top);
}

void DrumEngine::setKin(std::span<const float> w) {
  if (model_ && w.size() == model_->M) std::copy(w.begin(), w.end(), c_->array("KIN").begin());
}

void DrumEngine::setTop(std::span<const float> w) {
  if (!model_ || w.size() != 2 * std::size_t(model_->M)) return;
  const std::size_t M = model_->M;
  auto u = c_->array("u"), up = c_->array("up");
  std::copy(w.begin(), w.begin() + std::ptrdiff_t(M), c_->array("TOP").begin());
  std::copy(w.begin() + std::ptrdiff_t(M), w.end(), c_->array("TOS").begin());
  // the mic's last two readings, as the new weights read the head: else its acceleration jumps
  double a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
  const std::size_t top = snare() ? model_->Mb : M;
  for (std::size_t i = top; i < M; i++) {
    d += double(w[i]) * double(u[i]);
    e += double(w[i]) * double(up[i]);
    f += double(w[M + i]) * double(u[i]);
  }
  for (std::size_t i = 0; i < top; i++) {
    a += double(w[i]) * double(u[i]);
    b += double(w[i]) * double(up[i]);
    c += double(w[M + i]) * double(u[i]);
  }
  c_->set("wm1", a);
  c_->set("wm2", b);
  c_->set("xm1", c);
  if (snare()) {   // the bottom head's, off the floor
    c_->set("fm1", d);
    c_->set("fm2", e);
    c_->set("fx1", f);
  }
}

void DrumEngine::setOutside(const Outside &o) {
  outside_ = o;
  if (model_) setBeater(*beater_);
}

void DrumEngine::stroke(double v, double hold) {
  events_ = {AsmEventAt{"stroke", 0, {{"sV", v}, {"sHold", hold}, {"land", 0}}}};
}
void DrumEngine::release() { events_.push_back(AsmEventAt{"release", 0, {}}); }
bool DrumEngine::holding() const {
  if (!model_) return false;
  if (!events_.empty()) {
    const AsmEventAt &last = events_.back();
    auto it = last.args.find("sHold");
    return last.name == "stroke" && it != last.args.end() && it->second > 0;
  }
  return c_->get("hold") > 0;
}

void DrumEngine::reset() {
  if (!model_) return;
  if (!still_.empty()) {   // the snare's wires as they first lay
    c_->restore(still_);
    setBeater(*beater_);
    events_.clear();
    return;
  }
  if (snare()) {   // retuned since: its wires laid on it afresh
    const auto m = std::move(model_);
    model_.reset();
    events_.clear();
    return setModel(m);
  }
  for (const char *k : {"u", "up", "F_", "q", "qp", "z", "dbuf"}) {
    auto a = c_->array(k);
    std::fill(a.begin(), a.end(), 0.0f);
  }
  for (const char *k : DRUM2_CARRY) c_->set(k, 0);
  c_->set("zb", -0.02);
  c_->set("r_batter", std::sqrt(2e-12));
  c_->set("r_reso", std::sqrt(2e-12));
  events_.clear();
}

std::pair<std::span<const float>, std::span<const float>> DrumEngine::run(unsigned n) {
  inside_.resize(n);
  front_.resize(n);
  for (unsigned t0 = 0; t0 < n; t0 += OUT_MAX) {
    const unsigned m = std::min(OUT_MAX, n - t0);
    const auto o = c_->run(m, events_);
    events_.clear();
    std::copy(o[0].begin(), o[0].end(), inside_.begin() + t0);
    std::copy(o[1].begin(), o[1].end(), front_.begin() + t0);
  }
  return {inside_, front_};
}

void DrumEngine::field(const DrumDisplay &display, std::span<float> out) const {
  const auto u = c_->array("u");
  const std::size_t NI = out.size();
  std::fill(out.begin(), out.end(), 0.0f);
  for (std::size_t q = 0; q < display.idx.size(); q++) {
    const double a = u[std::size_t(display.idx[q])];
    if (a == 0) continue;
    for (std::size_t n = 0; n < NI; n++) out[n] = float(double(out[n]) + a * double(display.basis[q * NI + n]));
  }
}

std::pair<double, double> DrumEngine::beaterState() const { return {c_->get("Fc"), c_->get("zb")}; }

}  // namespace resonant
