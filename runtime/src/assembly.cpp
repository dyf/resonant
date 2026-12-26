// A port of the CPU assembly host (src/parts/cpu.js, cLayout and eventSlots in assembly.js): see
// resonant/assembly.hpp.
#include "resonant/assembly.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

#include "kit.h"

namespace resonant {

const std::vector<AssemblyDef> &assemblies() {
  static const std::vector<AssemblyDef> all = {
#include "kit_assemblies.inc"
  };
  return all;
}
const AssemblyDef *assembly(std::string_view id) {
  for (const AssemblyDef &a : assemblies())
    if (a.id == id) return &a;
  return nullptr;
}

AsmLayout asmLayout(const AssemblyDef &a) {
  AsmLayout L;
  unsigned w = 0;
  L.words["ev"] = w;   // per slot: sample (u32), kind (u32); then 4 args (f32) per slot
  w += 2 * EV_MAX;
  L.words["eva"] = w;
  w += 4 * EV_MAX;
  for (const auto *names : {&a.counts, &a.params, &a.states})
    for (const std::string &n : *names) L.words[n] = w++;
  L.arrays = a.perMode;
  L.arrays.push_back("F_");
  for (const AsmArray &x : a.arrays) L.arrays.push_back(x.name);
  for (const std::string &o : a.outputs) L.arrays.push_back("out_" + o);
  for (const std::string &n : L.arrays) L.words["o_" + n] = w++;
  L.header = (w + 3) & ~3u;
  return L;
}

Assembly::Assembly(const AssemblyDef &a, const AsmModel &model) : a_(a), L_(asmLayout(a)) {
  auto count = [&](const std::string &n) {
    auto it = model.counts.find(n);
    return it == model.counts.end() ? 0u : it->second;
  };
  const unsigned M = count("M");
  for (const std::string &n : a.perMode) sz_[n] = M;
  sz_["F_"] = M;
  for (const AsmArray &x : a.arrays) sz_[x.name] = std::size_t(long(count(a.counts[std::size_t(x.sizeCount)])) + x.sizeAdd);
  for (const std::string &o : a.outputs) sz_["out_" + o] = OUT_MAX;
  std::size_t off = L_.header;
  for (const std::string &n : L_.arrays) {
    at_[n] = off;
    off += (sz_.at(n) + 3) & ~std::size_t(3);
  }
  block_.assign(off, 0);
  for (const std::string &n : L_.arrays) block_[L_.words.at("o_" + n)] = std::uint32_t(at_.at(n));
  for (const std::string &n : a.counts) block_[L_.words.at(n)] = count(n);
  for (const auto &[k, v] : model.params)
    if (L_.words.count(k)) set(k, v);
  for (const auto &[k, v] : model.init) set(k, v);
  for (const auto &[k, v] : model.arrays)
    if (at_.count(k)) {
      auto dst = array(k);
      std::copy_n(v.begin(), std::min(v.size(), dst.size()), dst.begin());
    }
  for (const auto &[k, v] : model.indices)
    if (at_.count(k)) {
      auto dst = indices(k);
      std::copy_n(v.begin(), std::min(v.size(), dst.size()), dst.begin());
    }
}

unsigned Assembly::word(std::string_view name) const {
  auto it = L_.words.find(std::string(name));
  if (it == L_.words.end()) throw std::invalid_argument(a_.id + ": no " + std::string(name));
  return it->second;
}
bool Assembly::isCount(std::string_view name) const {
  return std::find(a_.counts.begin(), a_.counts.end(), name) != a_.counts.end();
}
void Assembly::set(std::string_view name, double v) {
  const unsigned w = word(name);
  if (isCount(name)) block_[w] = std::uint32_t(v);
  else block_[w] = std::bit_cast<std::uint32_t>(float(v));
}
double Assembly::get(std::string_view name) const {
  const unsigned w = word(name);
  return isCount(name) ? double(block_[w]) : double(std::bit_cast<float>(block_[w]));
}
std::span<float> Assembly::array(std::string_view name) {
  auto it = at_.find(name);
  if (it == at_.end()) throw std::invalid_argument(a_.id + ": no array " + std::string(name));
  return {reinterpret_cast<float *>(&block_[it->second]), sz_.find(name)->second};
}
std::span<std::uint32_t> Assembly::indices(std::string_view name) {
  auto it = at_.find(name);
  if (it == at_.end()) throw std::invalid_argument(a_.id + ": no array " + std::string(name));
  return {&block_[it->second], sz_.find(name)->second};
}
std::size_t Assembly::size(std::string_view name) const { return sz_.find(name)->second; }

std::vector<std::span<const float>> Assembly::run(unsigned n, const std::vector<AsmEventAt> &events) {
  if (events.size() > EV_MAX) throw std::invalid_argument(a_.id + ": too many events in one batch");
  if (n > OUT_MAX) throw std::invalid_argument(a_.id + ": too many samples in one batch");
  // slots in sample order (same sample: as given)
  std::vector<std::size_t> order(events.size());
  for (std::size_t i = 0; i < order.size(); i++) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) { return events[x].at < events[y].at; });
  const unsigned ev = L_.words.at("ev"), eva = L_.words.at("eva");
  for (unsigned k = 0; k < EV_MAX; k++) {
    if (k >= order.size()) {
      block_[ev + 2 * k] = 0xffffffffu;
      block_[ev + 2 * k + 1] = 0;
      continue;
    }
    const AsmEventAt &e = events[order[k]];
    std::size_t kind = 0;
    while (kind < a_.events.size() && a_.events[kind].name != e.name) kind++;
    if (kind == a_.events.size()) throw std::invalid_argument(a_.id + ": no event " + e.name);
    block_[ev + 2 * k] = std::uint32_t(e.at);
    block_[ev + 2 * k + 1] = std::uint32_t(kind);
    const auto &args = a_.events[kind].args;
    for (std::size_t j = 0; j < args.size(); j++) {
      auto it = e.args.find(args[j]);
      block_[eva + 4 * k + j] = std::bit_cast<std::uint32_t>(float(it == e.args.end() ? 0 : it->second));
    }
  }
  a_.run(block_.data(), n);
  for (unsigned k = 0; k < EV_MAX; k++) block_[ev + 2 * k] = 0xffffffffu;
  std::vector<std::span<const float>> out;
  for (const std::string &o : a_.outputs) out.push_back(array("out_" + o).subspan(0, n));
  return out;
}

}  // namespace resonant
