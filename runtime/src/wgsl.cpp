#include "resonant/wgsl.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "plate_steps.hpp"
#include "resonant/ears.hpp"
#include "resonant/shell.hpp"

namespace resonant::wgsl {

namespace {
#include "kit_wgsl.inc"   // runtime/gpu/*.wgsl, each as a string: MATH_WGSL, ...

bool wordy(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }
unsigned ceilDiv(unsigned a, unsigned b) { return (a + b - 1) / b; }

/** The part of the grid a kernel keeps in the workgroup's memory: all of it, or of two plates a window round each. */
struct Window {
  unsigned plates, row, rows, top;   // of one plate: cells a row, rows, the grid's row its first one is
  unsigned pad = 0, crop = 0;        // two plates: rows more than the plate's side at each end; what the air's part leaves out all round
  unsigned cells() const { return row * rows; }
  unsigned airRow() const { return row - 2 * crop; }
  unsigned air() const { return plates == 2 ? airRow() * (rows - 2 * crop) : 0; }
};
Window windowOf(Kind kind, unsigned G) {
  if (kind != Kind::hihat) return {1, G, G, 0};
  if (G % 4) throw std::runtime_error("two plates' grid must be a multiple of 4 cells across");
  const unsigned pad = G >= 88 ? 0 : 1, crop = G >= 88 ? 2 : 1;   // (the finest just fits: its plates leave the room at the edge)
  return {2, G / 2, G / 2 + 2 * pad, G / 4 - pad, pad, crop};
}

/** What a kernel keeps in the workgroup's memory: name and floats, in order. (plate.wgsl and the others say what each is.) */
std::vector<std::pair<std::string_view, unsigned>> memory(Kind kind, unsigned G, unsigned WG, bool corrects) {
  const Window w = windowOf(kind, G);
  if (kind == Kind::drum) return {{"moved", 2 * w.cells()}};
  const unsigned bits = ceilDiv(w.cells(), 32), shapes = w.plates * SHELL_SHAPES;
  // the sums over the shapes, once a sample, go where something else is between times: a cymbal's other sums, a hi-hat's air
  const unsigned shapeSums = shapes * MOST_GROUPS, sums = std::max(3 * w.plates * MOST_GROUPS, WG);
  return {{"moved", w.plates * w.cells()}, {"inside", bits}, {"metal", bits},
          {"sum", kind == Kind::cymbal ? std::max(sums, shapeSums) : sums}, {"air", kind == Kind::hihat ? std::max(w.air(), shapeSums) : 0},
          {"shape", shapes}, {"stick", 114}, {"wood", 3 * STICK_SHAPES}, {"foot", 16}, {"weight", 4 * 34}, {"press", 4}, {"flag", 1}, {"known", 1},
          {"through", corrects ? w.plates * w.cells() : 0}, {"gives", corrects ? 4 : 0}, {"was", corrects ? 4 : 0}};
}

Numbers numbersOf(const KitVoice &v, unsigned WG) {
  const Window w = windowOf(v.kind, v.G);
  const unsigned E = w.row, plate = E * E;
  Numbers n = {{"G", v.G}, {"NN", v.G * v.G}, {"NI", v.NI}, {"WG", WG}, {"PLATES", v.kind == Kind::drum ? 0 : w.plates}};
  for (std::size_t r = 0; r < REGIONS.size(); r++) n[std::string(REGIONS[r])] = v.bases[r];
  if (v.kind == Kind::drum) return n;
  n.insert({{"ROW", w.row}, {"TOP", w.top}, {"WIN", w.cells()}, {"E", E}, {"N", v.NI / w.plates}, {"SUMS", 3 * w.plates}, {"GROUPS", MOST_GROUPS},
            {"CELLS", WG ? ceilDiv(v.NI, WG) : 1}, {"CORRECTS", v.corrects}, {"FIELDS", v.kind == Kind::hihat ? 4 : 3}, {"ROOM", (w.plates == 2 ? 8 : 5) * plate}, {"HEARD", plate + plate / 4 + (w.plates == 2 ? 2 * plate : 0)}});
  if (v.kind == Kind::hihat) n.insert({{"PAD", w.pad}, {"CROP", w.crop}, {"AIR_ROW", w.airRow()}, {"AIR", w.air()}});
  return n;
}

std::string_view nameOf(Kind kind) { return kind == Kind::drum ? "drum" : kind == Kind::cymbal ? "cymbal" : "hihat"; }
}  // namespace

Kind kindOf(const Spec &spec) { return !spec.stick ? Kind::drum : spec.plate > 0 ? Kind::hihat : Kind::cymbal; }

std::string fill(std::string_view text, const Numbers &numbers, std::string_view suffix, unsigned cells) {
  static constexpr std::string_view EACH = "$each ";
  std::string out;
  out.reserve(text.size() * 2);
  const auto line = [&](std::string_view s, unsigned m) {
    for (std::size_t i = 0; i < s.size();) {
      if (s[i] != '$') { out += s[i++]; continue; }
      const bool within = i > 0 && wordy(s[i - 1]);   // cell$m: part of a name
      std::size_t end = ++i;
      while (end < s.size() && wordy(s[end])) end++;
      const std::string_view name = s.substr(i, end - i);
      i = end;
      if (name == "m") { out += std::to_string(m); if (!within) out += 'u'; continue; }
      const auto n = numbers.find(name);
      if (n != numbers.end()) { out += std::to_string(n->second); out += 'u'; continue; }
      out += name;
      out += suffix;
    }
  };
  for (std::size_t at = 0; at < text.size();) {
    const std::size_t end = std::min(text.find('\n', at), text.size() - 1) + 1;
    const std::string_view s = text.substr(at, end - at);
    const std::size_t first = s.find_first_not_of(' ');
    if (first != std::string_view::npos && s.substr(first, EACH.size()) == EACH)
      for (unsigned m = 0; m < cells; m++) line(s.substr(first + EACH.size()), m);
    else
      line(s, 0);
    at = end;
  }
  return out;
}

unsigned workgroupFloats(Kind kind, unsigned G, unsigned WG, bool corrects) {
  unsigned all = 0;
  for (const auto &[name, floats] : memory(kind, G, WG, corrects)) all += floats;
  return all;
}

std::vector<std::uint32_t> cellOrder(const Grid &grid, Kind kind) {
  std::vector<std::uint32_t> cells = grid.ix;
  if (kind != Kind::hihat) return cells;
  const auto low = std::stable_partition(cells.begin(), cells.end(), [&](std::uint32_t k) { return k % grid.G < grid.G / 2; });
  // a thread moves a cell of the top one and the one below it together
  const std::size_t top = std::size_t(low - cells.begin());
  bool facing = 2 * top == cells.size();
  for (std::size_t i = 0; facing && i < top; i++) facing = cells[top + i] == cells[i] + grid.G / 2;
  if (!facing) throw std::runtime_error("a hi-hat's cymbals must have the same outline");
  return cells;
}

std::string kitWGSL(const std::vector<KitVoice> &voices, unsigned WG, bool subgroups) {
  std::string label, bindings, code, calls;
  unsigned most = 1;
  bool plates = false;
  const std::size_t count = voices.size();
  const auto binding = [](std::size_t i) { return "@group(0) @binding(" + std::to_string(i) + ") "; };
  for (std::size_t i = 0; i < count; i++) {
    const KitVoice &v = voices[i];
    const std::string id = std::to_string(i), suffix = "_" + id, side = std::to_string(v.G);
    Numbers n = numbersOf(v, WG);
    unsigned at = 0;
    for (const auto &[name, floats] : memory(v.kind, v.G, WG, v.corrects)) { n[std::string(name)] = at; at += floats; }
    if (v.kind != Kind::drum) n["shapeSums"] = n[v.kind == Kind::hihat ? "air" : "sum"];
    most = std::max(most, at);
    const unsigned cells = ceilDiv(v.kind == Kind::hihat ? v.NI / 2 : v.NI, WG);
    const auto add = [&](std::string_view text) { code += fill(text, n, suffix, cells); };
    add(TOUCH_WGSL);
    if (v.kind == Kind::drum) add(DRUM_WGSL);
    else {
      add(subgroups ? SUMS_SUBGROUPS_WGSL : SUMS_PLAIN_WGSL);
      add(PLATE_WGSL);
      add(v.kind == Kind::hihat ? HIHAT_WGSL : CYMBAL_WGSL);
      plates = true;
    }
    label += (i ? ", " : "") + std::string(nameOf(v.kind)) + " " + side + "x" + side;
    bindings += binding(i) + "var<uniform> Q" + suffix + ": In" + suffix + ";\n";
    calls += std::string(i ? "  else " : "  ") + "if (voice.x == " + id + "u) { run" + suffix + "(" + (v.kind == Kind::drum ? "li" : "id") + "); }\n";
  }
  std::string c = subgroups ? "enable subgroups;\n" : "";
  c += "// the kit: " + label + "; " + std::to_string(WG) + " threads a workgroup\n" + bindings;
  c += binding(count) + "var<storage, read_write> rw: array<f32>;\n";
  c += binding(count + 1) + "var<storage, read> ro: array<f32>;\n";
  c += binding(count + 2) + "var<storage, read> rou: array<u32>;\n";
  c += "/** The workgroup's memory: each voice's kernel lays it out for itself. */\nvar<workgroup> W: array<f32, " + std::to_string(most) + ">;\n";
  c += "/** Which thread of the workgroup this is, and which of its subgroup, of how many. */\nstruct Thread { li: u32, sgi: u32, sgs: u32 }\n";
  c += MATH_WGSL;
  if (plates) {
    c += STICK_WGSL;
    c += "const PLAIN_MOST = " + std::to_string(PLAIN_MOST) + "; const WEIGHT_STEP = " + std::to_string(WEIGHT_STEP) + ";\nconst WEIGHTS = array<vec2f, 33>(";
    for (unsigned i = 0; i < 33; i++) c += (i ? ", vec2f(" : "vec2f(") + std::to_string(WEIGHTS[0][i]) + ", " + std::to_string(WEIGHTS[1][i]) + ")";
    c += ");\n";
  }
  c += code;
  c += "\n@compute @workgroup_size(" + std::to_string(WG) + ")\nfn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) voice: vec3u";
  c += subgroups ? ", @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_size) sgs: u32) {\n  let id = Thread(li, sgi, sgs);\n"
                 : ") {\n  let id = Thread(li, 0u, 1u);\n";
  c += calls + "}\n";
  return c;
}

const std::string &earWGSL() {
  static const std::string code = fill(EAR_WGSL, {}, "", 8);
  return code;
}

std::string retimeWGSL(const KitVoice &voice) { return fill(RETIME_WGSL, numbersOf(voice, 0), "", 0); }

}  // namespace resonant::wgsl
