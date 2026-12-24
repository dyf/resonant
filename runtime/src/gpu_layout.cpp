// A port of the GPU host side of src/parts/assembly.js (wgslLayout, gpuLayout, gpuState, eventSlots, gpuParams),
// src/kick/wgsl.js and src/strings/wgsl.js: see resonant/gpu_layout.hpp.
#include "resonant/gpu_layout.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace resonant {

namespace {
unsigned countOf(const std::map<std::string, unsigned> &c, const std::string &n) {
  const auto it = c.find(n);
  return it == c.end() ? 0 : it->second;
}
unsigned sizeOf(const AssemblyDef &a, const AsmArray &x, const std::map<std::string, unsigned> &c) {
  return unsigned(long(countOf(c, a.counts[std::size_t(x.sizeCount)])) + x.sizeAdd);
}
bool isState(const AssemblyDef &a, const std::string &n) {
  return std::find(a.statePerMode.begin(), a.statePerMode.end(), n) != a.statePerMode.end();
}
std::map<std::string, unsigned> capOf(const AssemblyDef &a) { return {a.cap.begin(), a.cap.end()}; }
}  // namespace

WgslLayout wgslLayout(const AssemblyDef &a) {
  WgslLayout L;
  L.head = 6 * EV_MAX;
  L.u32 = {"n"};
  L.u32.insert(L.u32.end(), a.counts.begin(), a.counts.end());
  L.f32 = a.params;
  for (const std::string &n : a.perMode) L.offs.push_back("o_" + n);
  for (const AsmArray &x : a.arrays) L.offs.push_back("o_" + x.name);
  L.words = L.head + unsigned((L.u32.size() + L.f32.size() + L.offs.size() + 3) / 4) * 4;
  L.nWord = L.head;
  for (std::size_t i = 0; i < a.states.size(); i++) L.states[a.states[i]] = unsigned(i);
  L.stateHeader = unsigned((a.states.size() + 3) / 4) * 4;
  return L;
}

GpuLayout gpuLayout(const AssemblyDef &a, std::shared_ptr<const AsmModel> model) {
  GpuLayout lay;
  lay.a = &a;
  lay.L = wgslLayout(a);
  lay.model = model;
  const auto &c = model->counts;
  const auto cap = capOf(a);
  const unsigned M = countOf(c, "M"), capM = countOf(cap, "M");
  const auto arr = [&](const std::string &n) -> const std::vector<float> * {
    const auto it = model->arrays.find(n);
    return it == model->arrays.end() ? nullptr : &it->second;
  };
  struct Put {
    unsigned at;
    const void *v;
    std::size_t have;
    unsigned n;
  };
  std::vector<Put> md, ix;
  unsigned nf = 0, ni = 0, ns = lay.L.stateHeader;
  for (const std::string &n : a.perMode)
    if (!isState(a, n)) {
      const auto *v = arr(n);
      lay.off[n] = nf;
      md.push_back({nf, v ? v->data() : nullptr, v ? v->size() : 0, M});
      nf += M;
    }
  for (const AsmArray &x : a.arrays)
    if (x.kind == ArrayKind::coef) {
      const auto *v = arr(x.name);
      const unsigned n = sizeOf(a, x, c);
      lay.off[x.name] = nf;
      md.push_back({nf, v ? v->data() : nullptr, v ? v->size() : 0, n});
      nf += n;
    }
  for (const AsmArray &x : a.arrays)
    if (x.kind == ArrayKind::index) {
      const auto it = model->indices.find(x.name);
      const unsigned n = sizeOf(a, x, c);
      lay.off[x.name] = ni;
      ix.push_back({ni, it == model->indices.end() ? nullptr : it->second.data(), it == model->indices.end() ? 0 : it->second.size(), n});
      ni += n;
    }
  // the state: what is read back first (sized for the largest model, so its length never changes), then next
  unsigned capWords = unsigned(a.statePerMode.size()) * capM;
  for (const AsmArray &x : a.arrays)
    if (x.kind == ArrayKind::state && !x.next) capWords += sizeOf(a, x, cap);
  for (const std::string &n : a.perMode)
    if (isState(a, n)) {
      lay.off[n] = ns;
      lay.st.push_back({ns, arr(n), M});
      ns += M;
    }
  for (const AsmArray &x : a.arrays)
    if (x.kind == ArrayKind::state && !x.next) {
      const unsigned n = sizeOf(a, x, c);
      lay.off[x.name] = ns;
      lay.st.push_back({ns, arr(x.name), n});
      ns += n;
    }
  lay.read = (lay.L.stateHeader + capWords + 11) / 12 * 12;   // read back as 3 NN
  ns = lay.read;
  unsigned nextCap = 0, mdCap = unsigned(a.perMode.size() - a.statePerMode.size()) * capM, ixCap = 0;
  for (const AsmArray &x : a.arrays) {
    if (x.kind == ArrayKind::state && x.next) {
      const unsigned n = sizeOf(a, x, c);
      lay.off[x.name] = ns;
      lay.st.push_back({ns, arr(x.name), n});
      ns += n;
      nextCap += sizeOf(a, x, cap);
    }
    if (x.kind == ArrayKind::coef) mdCap += sizeOf(a, x, cap);
    if (x.kind == ArrayKind::index) ixCap += sizeOf(a, x, cap);
  }
  lay.capacity = {lay.read + nextCap, std::max(4u, mdCap), std::max(4u, ixCap)};
  lay.floats.assign(std::max(4u, nf), 0.0f);
  lay.indices.assign(std::max(4u, ni), 0u);
  for (const Put &p : md)
    if (p.v) std::memcpy(lay.floats.data() + p.at, p.v, std::min<std::size_t>(p.have, p.n) * 4);
  for (const Put &p : ix)
    if (p.v) std::memcpy(lay.indices.data() + p.at, p.v, std::min<std::size_t>(p.have, p.n) * 4);
  lay.stateWords = (ns + 3) / 4 * 4;
  return lay;
}

std::vector<float> gpuState(const GpuLayout &lay) {
  std::vector<float> s(lay.stateWords, 0.0f);
  for (const GpuLayout::Init &x : lay.st)
    if (x.v) std::copy_n(x.v->begin(), std::min<std::size_t>(x.v->size(), x.n), s.begin() + x.at);
  for (const auto &[k, v] : lay.model->init) s[lay.L.states.at(k)] = float(v);
  return s;
}

std::vector<std::uint8_t> gpuParams(const GpuLayout &lay, unsigned n, const std::map<std::string, double> &params,
                                    const std::vector<AsmEventAt> &events) {
  const AssemblyDef &a = *lay.a;
  const WgslLayout &L = lay.L;
  std::vector<std::uint32_t> u(L.words, 0u);
  const auto f = [&](std::size_t i, double v) { u[i] = std::bit_cast<std::uint32_t>(float(v)); };
  if (events.size() > EV_MAX)
    throw std::invalid_argument(a.id + ": " + std::to_string(events.size()) + " events in one batch, at most " + std::to_string(EV_MAX));
  // in sample order (same sample: as given)
  std::vector<std::size_t> order(events.size());
  for (std::size_t i = 0; i < order.size(); i++) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) { return events[x].at < events[y].at; });
  for (unsigned k = 0; k < EV_MAX; k++) {
    if (k >= order.size()) {
      u[2 * k] = 0xffffffffu;
      continue;
    }
    const AsmEventAt &e = events[order[k]];
    std::size_t kind = 0;
    while (kind < a.events.size() && a.events[kind].name != e.name) kind++;
    if (kind == a.events.size()) throw std::invalid_argument(a.id + ": no event " + e.name);
    u[2 * k] = std::uint32_t(e.at);
    u[2 * k + 1] = std::uint32_t(kind);
    const auto &args = a.events[kind].args;
    for (std::size_t j = 0; j < args.size(); j++) {
      const auto it = e.args.find(args[j]);
      f(2 * EV_MAX + 4 * k + j, it == e.args.end() ? 0 : it->second);
    }
  }
  const unsigned o = L.head;
  for (std::size_t i = 0; i < L.u32.size(); i++) u[o + i] = i == 0 ? n : countOf(lay.model->counts, L.u32[i]);
  std::map<std::string, double> P;
  for (const auto &[k, v] : lay.model->params) P[k] = v;
  for (const auto &[k, v] : params) P[k] = v;
  for (std::size_t i = 0; i < L.f32.size(); i++) {
    const auto it = P.find(L.f32[i]);
    f(o + L.u32.size() + i, it == P.end() ? 0 : it->second);
  }
  for (std::size_t i = 0; i < L.offs.size(); i++) {
    const auto it = lay.off.find(std::string_view(L.offs[i]).substr(2));
    u[o + L.u32.size() + L.f32.size() + i] = it == lay.off.end() ? 0 : it->second;
  }
  std::vector<std::uint8_t> out(u.size() * 4);
  std::memcpy(out.data(), u.data(), out.size());
  return out;
}

GpuCapacity gpuCapacity(const AssemblyDef &a) {
  auto m = std::make_shared<AsmModel>();
  m->counts = capOf(a);
  const GpuLayout L = gpuLayout(a, m);
  return {L.capacity.st, L.capacity.md, L.capacity.ix, L.read};
}

/* ------------------------------ the two-head drums ------------------------------ */

GpuLayout kickLayout(const KickModel &m) {
  const AssemblyDef &a = *assembly("drum2");
  auto lim = std::make_shared<AsmModel>(drum2Model(m));
  std::string bad;
  for (const auto &[n, most] : a.cap)
    if (countOf(lim->counts, n) > most) bad += (bad.empty() ? "" : ", ") + n;
  if (!bad.empty())
    throw std::invalid_argument(std::to_string(m.M) + " modes, " + std::to_string(m.NC) + " air modes, " + std::to_string(m.val.size()) +
                                " couplings: more than the GPU kernel holds (" + bad + ")");
  GpuLayout lay = gpuLayout(a, lim);
  lay.off["ou"] = lay.off.at("u");
  lay.off["oup"] = lay.off.at("up");
  lay.off["okinN"] = lay.off.at("KINn");
  lay.off["otopN"] = lay.off.at("TOPn");
  lay.off["otosN"] = lay.off.at("TOSn");
  return lay;
}

std::vector<float> kickMoveState(const KickModel &oldM, const GpuLayout &oldLay, const std::vector<float> &old,
                                 const KickModel &m, const GpuLayout &lay) {
  std::vector<float> s = gpuState(lay);
  const auto at = [&](unsigned i) { return i < old.size() ? old[i] : std::numeric_limits<float>::quiet_NaN(); };
  const auto &KS = lay.L.states;
  const auto &o = lay.off, &p = oldLay.off;
  for (const std::string &k : lay.a->carry) s[KS.at(k)] = at(KS.at(k));
  std::map<std::string, unsigned> was;
  for (unsigned i = 0; i < oldM.ids.size(); i++) was[oldM.ids[i]] = i;   // (the last of a repeated identity)
  const unsigned u = o.at("u"), up = o.at("up"), pu = p.at("u"), pup = p.at("up");
  for (unsigned i = 0; i < m.ids.size(); i++) {
    const auto j = was.find(m.ids[i]);
    if (j == was.end()) continue;
    s[u + i] = at(pu + j->second);
    s[up + i] = at(pup + j->second);
  }
  if (oldM.NC == m.NC)
    for (unsigned k = 0; k < m.NC; k++) {
      s[o.at("q") + k] = at(p.at("q") + k);
      s[o.at("qp") + k] = at(p.at("qp") + k);
    }
  // the close mic's last readings, through the new model's weights
  double wa = 0, wb = 0, xa = 0;
  const unsigned top = o.at("TOP"), tos = o.at("TOS");
  for (unsigned i = 0; i < m.M; i++) {
    const double w = s[top + i];
    wa += w * s[u + i];
    wb += w * s[up + i];
    xa += double(s[tos + i]) * s[u + i];
  }
  s[KS.at("wm1")] = float(wa);
  s[KS.at("wm2")] = float(wb);
  s[KS.at("xm1")] = float(xa);
  return s;
}

std::vector<std::uint8_t> kickParams(const KickModel &m, const GpuLayout &lay, unsigned n, const std::vector<AsmEventAt> &events,
                                     const Beater &beater, const Outside &outside) {
  return gpuParams(lay, n, {{"Kb", beater.K}, {"pb", beater.p}, {"lb", beater.lam}, {"gFront", m.front.gain * outside.front}, {"gTop", outside.top}},
                   events);
}

/* ------------------------------ the strings ------------------------------ */

GpuLayout stringLayout(const StringModel &m) {
  const AssemblyDef &a = assemblyFor(m);
  if (m.M > a.maxModes) throw std::invalid_argument(std::to_string(m.M) + " modes: more than the " + a.id + " kernel holds");
  return gpuLayout(a, std::make_shared<AsmModel>(stringAsm(m)));
}

std::vector<std::uint8_t> stringParams(const StringModel &m, const GpuLayout &lay, unsigned n, const std::vector<AsmEventAt> &events) {
  std::map<std::string, double> p;
  for (std::size_t i = 0; i < lay.a->parts.size(); i++) p["beta_" + lay.a->parts[i]] = m.betas[i];
  return gpuParams(lay, n, p, events);
}

}  // namespace resonant
