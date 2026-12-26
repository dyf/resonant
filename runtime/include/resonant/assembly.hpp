// Assemblies (docs/native.md, step 3, module 6; src/parts/assembly.js, cpu.js): modal parts, air, contacts and mics
// compiled to one C run function each (dist/kit.c), working on a block of 32-bit words. This is the generic host:
// it lays the block out, loads a model into it and runs batches with their events, all by name.
#pragma once
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace resonant {

inline constexpr unsigned EV_MAX = 16;     // events a batch
inline constexpr unsigned OUT_MAX = 4096;  // samples a batch

enum class ArrayKind { coef = 0, state = 1, index = 2 };

struct AsmArray {
  std::string name;
  ArrayKind kind;
  int sizeCount;   // the count (by index) its size follows
  int sizeAdd;     // plus this
  bool next = false;   // a state array the host writes and the GPU does not read back
};
struct AsmEvent {
  std::string name;
  std::vector<std::string> args;   // at most four
};
/** An assembly as the compiler writes it (build/kit-data.js: dist/kit_assemblies.inc). */
struct AssemblyDef {
  std::string id;
  std::vector<std::string> parts;   // its modal parts (a string instrument's strings)
  std::vector<std::string> counts, params, states, perMode;
  std::vector<AsmArray> arrays;
  std::vector<std::string> outputs;
  std::vector<AsmEvent> events;
  void (*run)(unsigned *H, unsigned n);
  // the GPU's (src/parts/assembly.js gpuLayout): which per-mode arrays are state, the most any model needs (a kit
  // slot is sized for it), and the states a retuning carries over
  std::vector<std::string> statePerMode;
  std::vector<std::pair<std::string, unsigned>> cap;
  unsigned maxModes = 2048;
  std::vector<std::string> carry;
};
const std::vector<AssemblyDef> &assemblies();
const AssemblyDef *assembly(std::string_view id);

/** The block's layout (src/parts/assembly.js cLayout): word of each name; o_<array> holds the array's offset. */
struct AsmLayout {
  std::map<std::string, unsigned> words;
  unsigned header;
  std::vector<std::string> arrays;   // per-mode ones, F_, the others, out_<output>
};
AsmLayout asmLayout(const AssemblyDef &a);

/** What an assembly is loaded with (src/parts/assembly.js: a model). Values set in order: params, then init. */
struct AsmModel {
  std::map<std::string, unsigned> counts;
  std::map<std::string, std::vector<float>> arrays;
  std::map<std::string, std::vector<std::uint32_t>> indices;   // index arrays
  std::vector<std::pair<std::string, double>> params, init;
};

/** An event in a batch: at sample `at`, its arguments by name (missing ones are 0). */
struct AsmEventAt {
  std::string name;
  double at = 0;
  std::map<std::string, double> args;
};

class Assembly {
 public:
  Assembly(const AssemblyDef &a, const AsmModel &model);

  const AssemblyDef &def() const { return a_; }
  void set(std::string_view name, double v);   // a count, param or state
  double get(std::string_view name) const;
  std::span<float> array(std::string_view name);
  std::span<std::uint32_t> indices(std::string_view name);
  std::size_t size(std::string_view name) const;
  /** The whole block, in words. */
  std::span<const std::uint32_t> block() const { return block_; }
  /** Everything as a block taken earlier had it. */
  void restore(std::span<const std::uint32_t> was) { block_.assign(was.begin(), was.end()); }

  /** n samples (at most OUT_MAX) with these events; the outputs, in def().outputs order (valid until the next run). */
  std::vector<std::span<const float>> run(unsigned n, const std::vector<AsmEventAt> &events = {});

 private:
  unsigned word(std::string_view name) const;
  bool isCount(std::string_view name) const;
  const AssemblyDef &a_;
  AsmLayout L_;
  std::map<std::string, std::size_t, std::less<>> at_, sz_;
  std::vector<std::uint32_t> block_;
};

}  // namespace resonant
