#include "resonant/wgsl.hpp"

#include <algorithm>
#include <stdexcept>

#include "resonant/json.hpp"
#include "resonant/shell.hpp"

namespace resonant::wgsl {

namespace {
#include "kit_wgsl.inc"

// a split kernel's window, and the part of it the air is kept for (wgsl-template.js splitWindow)
constexpr std::int64_t PAIR_NSG = 32;   // the most subgroups a split kernel allows for (src/engine/shell.js)
struct Window { std::int64_t PAD, CROP, NW, AW; };
Window splitWindow(std::int64_t G) {
  const std::int64_t PAD = G >= 88 ? 0 : 1, CROP = G >= 88 ? 2 : 1;
  return {PAD, CROP, (G / 2) * (G / 2 + 2 * PAD), (G / 2 - 2 * CROP) * (G / 2 + 2 * PAD - 2 * CROP)};
}

bool word(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }

void replaceAll(std::string &s, std::string_view from, std::string_view to) {
  for (std::size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) s.replace(p, from.size(), to);
}

/** The slot blocks, CPT times each. */
std::string slots(std::string_view code, std::int64_t CPT) {
  static constexpr std::string_view S = "/*@S*/", E = "/*@E:\"";
  std::string out;
  std::size_t at = 0;
  for (;;) {
    const std::size_t s = code.find(S, at);
    if (s == std::string_view::npos) break;
    const std::size_t e = code.find(E, s + S.size());
    if (e == std::string_view::npos) throw std::runtime_error("a kernel template's slot block has no end");
    std::size_t q = e + E.size();   // the separator: a JSON string
    while (q < code.size() && code[q] != '"') q += code[q] == '\\' ? 2 : 1;
    if (code.substr(q, 3) != "\"*/") throw std::runtime_error("a kernel template's slot block ends badly");
    const std::string sep = Json::parse(code.substr(e + E.size() - 1, q - e - E.size() + 2)).string();
    const std::string_view body = code.substr(s + S.size(), e - s - S.size());
    out.append(code.substr(at, s - at));
    for (std::int64_t m = 0; m < CPT; m++) {
      if (m) out += sep;
      std::string b(body);
      replaceAll(b, "__R_M__", std::to_string(m));
      out += b;
    }
    at = q + 3;
  }
  out.append(code.substr(at));
  return out;
}
}  // namespace

const GridTemplate *gridTemplate(std::string_view id) {
  for (const GridTemplate &t : KIT_GRID) if (t.id == id) return &t;
  return nullptr;
}
const ModalTemplate *modalTemplate(std::string_view kind, unsigned WG) {
  for (const ModalTemplate &t : KIT_MODAL) if (t.kind == kind && t.WG == WG) return &t;
  return nullptr;
}
const ModalKindInfo *modalKind(std::string_view kind) {
  for (const ModalKindInfo &k : KIT_MODAL_KINDS) if (k.kind == kind) return &k;
  return nullptr;
}

Numbers kernelNumbers(std::string_view kind, unsigned G, unsigned NI, unsigned NI0, unsigned WG, unsigned NA) {
  const auto ceilDiv = [](std::int64_t a, std::int64_t b) { return b ? (a + b - 1) / b : 0; };
  const std::int64_t NN = std::int64_t(G) * G, NSG = std::max<std::int64_t>(WG / 4, 32);
  if (kind == "plain") return {{"G", G}, {"NN", NN}, {"NI", NI}, {"WG", WG}, {"CPN", ceilDiv(NN, WG)}, {"CPT", ceilDiv(NI, WG)}, {"A", 2 * NN}};
  if (kind == "coupled")
    return {{"G", G}, {"NN", NN}, {"NI", NI}, {"WG", WG}, {"CPN", ceilDiv(NN, WG)}, {"CPT", ceilDiv(NI, WG)},
            {"RED", redFloats(NA, WG)}, {"NSG", NSG}, {"MBN", ceilDiv(NN, 32)}};
  if (kind == "split") {
    if (G % 4) throw std::runtime_error("a split kernel's grid side must be a multiple of 4");
    const Window w = splitWindow(G);
    return {{"GG", G}, {"G", G / 2}, {"NN", NN}, {"NW", w.NW}, {"J0", std::int64_t(G / 4) - w.PAD}, {"NI", NI}, {"NI0", NI0}, {"WG", WG},
            {"CPT", ceilDiv(NI0, WG)}, {"A", 2 * w.NW}, {"RED", std::max<std::int64_t>(6 * PAIR_NSG, WG)}, {"NSG", PAIR_NSG}, {"MBN", ceilDiv(w.NW, 32)}, {"OFF", G / 2},
            {"PAD", w.PAD}, {"CROP", w.CROP}, {"HN", std::max<std::int64_t>(w.AW, 2 * SHELL_SHAPES * PAIR_NSG)}};
  }
  if (kind == "retime") return {{"G", G}, {"NN", NN}, {"NI", NI}};
  throw std::runtime_error("no kind of kernel " + std::string(kind));
}

std::string expand(std::string_view code, const Numbers &numbers) {
  const auto cpt = numbers.find("CPT");
  const std::string s = slots(code, cpt == numbers.end() ? 0 : cpt->second);
  // __R_name__ as /__R_(\w+?)__/g does: the shortest name followed by __, scanning left to right
  std::string out;
  out.reserve(s.size());
  std::size_t at = 0;
  for (std::size_t p = 0; (p = s.find("__R_", p)) != std::string::npos;) {
    std::size_t k = p + 4, end = std::string::npos;
    while (k < s.size() && word(s[k])) {
      if (k > p + 4 && s.compare(k, 2, "__") == 0) { end = k; break; }
      k++;
    }
    if (end == std::string::npos) { p++; continue; }
    const std::string_view name(s.data() + p + 4, end - p - 4);
    const auto v = numbers.find(name);
    if (v == numbers.end()) throw std::runtime_error("a kernel template's __R_" + std::string(name) + "__ has no value");
    out.append(s, at, p - at);
    out += std::to_string(v->second);
    at = p = end + 2;
  }
  out.append(s, at);
  return out;
}

Split splitCounts(const Grid &grid) {
  Split r;
  std::vector<std::uint32_t> bot;
  const unsigned half = grid.G / 2;
  for (std::uint32_t k : grid.ix) ((k % grid.G) < half ? r.order : bot).push_back(k);
  r.NI0 = unsigned(r.order.size());
  r.NI1 = unsigned(bot.size());
  r.order.insert(r.order.end(), bot.begin(), bot.end());
  return r;
}
double splitFloats(unsigned G, unsigned WG) {
  const Window w = splitWindow(G);
  return double(2 * w.NW + 2 * ((w.NW + 31) / 32) + std::max<std::int64_t>(w.AW, 2 * SHELL_SHAPES * PAIR_NSG) + std::max<std::int64_t>(6 * PAIR_NSG, WG) + 490);
}

namespace {
struct Filled {
  std::string code, structText;
  std::string run;
  const std::vector<std::string_view> *params;
  std::int64_t wf = 0;
};
Filled fill(const Part &t, unsigned i, const Bases &bases, Numbers n) {
  n["I"] = i;
  for (std::size_t r = 0; r < REGIONS.size(); r++) n["B_" + std::string(REGIONS[r])] = bases[r];
  std::int64_t wf = 0;
  for (const auto &[name, size] : t.wg) {
    n["W_" + std::string(name)] = wf;
    wf += std::stoll(expand(size, n));
  }
  return {expand(t.code, n), expand(t.structText, n), "run_" + std::to_string(i), &t.params, wf};
}
}  // namespace

Kit kitWGSL(const std::vector<KitVoice> &voices, unsigned WG, bool subgroups) {
  std::vector<Filled> parts;
  for (std::size_t i = 0; i < voices.size(); i++) {
    const KitVoice &v = voices[i];
    if (v.grid) {
      parts.push_back(fill(v.grid->kernel[subgroups], unsigned(i), v.bases,
                           kernelNumbers(v.grid->kind, v.G, v.NI, v.NI0, WG, v.grid->NA)));
    } else {
      const ModalTemplate *t = modalTemplate(v.modal, WG);
      if (!t) throw std::runtime_error("no kernel template for " + std::string(v.modal) + " at " + std::to_string(WG) + " threads");
      parts.push_back(fill(t->kernel[subgroups], unsigned(i), v.bases, {}));
    }
  }
  std::int64_t WF = 1;
  for (const Filled &p : parts) WF = std::max(WF, p.wf);
  std::string calls;
  unsigned first = 0;
  for (std::size_t i = 0; i < parts.size(); i++) {
    const unsigned lo = first;
    first += voices[i].groups;
    std::string args;
    for (std::string_view a : *parts[i].params) {
      if (!args.empty()) args += ", ";
      args += a == "wid" ? "vec3u(w - " + std::to_string(lo) + "u, 0u, 0u)" : std::string(a);
    }
    if (i) calls += "\n  ";
    calls += std::string(i ? "else " : "") + "if (w < " + std::to_string(first) + "u) { " + parts[i].run + "(" + args + "); }";
  }
  std::string label;
  for (std::size_t i = 0; i < voices.size(); i++) {
    if (i) label += ", ";
    const KitVoice &v = voices[i];
    label += v.grid ? std::string(v.grid->name) + " " + std::to_string(v.G) + "x" + std::to_string(v.G) : v.name + " (modes)";
  }
  std::string c;
  if (subgroups) c += "enable subgroups;\n";
  c += "// the kit: " + label + "; " + std::to_string(WG) + " threads a workgroup\n";
  for (std::size_t i = 0; i < parts.size(); i++) c += (i ? "\n" : "") + parts[i].structText;
  c += "\n";
  for (std::size_t i = 0; i < parts.size(); i++)
    c += (i ? "\n" : "") + ("@group(0) @binding(" + std::to_string(i) + ") var<uniform> Q_" + std::to_string(i) + ": Params_" + std::to_string(i) + ";");
  const std::size_t n = parts.size();
  c += "\n@group(0) @binding(" + std::to_string(n) + ") var<storage, read_write> rw: array<f32>;\n";
  c += "@group(0) @binding(" + std::to_string(n + 1) + ") var<storage, read> ro: array<f32>;\n";
  c += "@group(0) @binding(" + std::to_string(n + 2) + ") var<storage, read> rou: array<u32>;\n";
  c += "@group(0) @binding(" + std::to_string(n + 3) + ") var<storage, read_write> xba: array<atomic<u32>>;\n";
  c += "var<workgroup> W: array<f32, " + std::to_string(WF) + ">;\n";
  c += KIT_MATH;
  c += "\n";
  for (std::size_t i = 0; i < parts.size(); i++) c += (i ? "\n" : "") + parts[i].code;
  c += "\n\n@compute @workgroup_size(" + std::to_string(WG) + ")\n";
  c += "fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u";
  if (subgroups) c += ", @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32";
  c += ") {\n  let w = wid.x;\n  " + calls + "\n}\n";
  return {std::move(c), first, unsigned(WF)};
}

std::string retimeWGSL(const GridTemplate &t, unsigned G, unsigned NI, const Bases &bases) {
  Numbers n = kernelNumbers("retime", G, NI, 0, 0, 0);
  for (std::size_t r = 0; r < REGIONS.size(); r++) n["B_" + std::string(REGIONS[r])] = bases[r];
  return expand(t.retime, n);
}

}  // namespace resonant::wgsl
