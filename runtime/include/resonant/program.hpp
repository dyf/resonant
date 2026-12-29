// Programs whose blocks the runtime owns (src/lang/program.js): the drums with two heads, the bass and the guitar, each a whole
// step compiled to one C function (dist/kit.c), working on a block of 32-bit words. This lays the block out, loads a model into
// it and runs batches with their events, all by name.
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

struct ProgramArray {
  std::string name;
  bool state;      // the step changes it
  int sizeCount;   // the count (by index) its size follows
  int sizeAdd;     // plus this
};
struct ProgramEvent {
  std::string name;
  std::vector<std::string> args;   // at most four
};
/** A program as the compiler writes it (build/kit-data.js: dist/kit_program_defs.inc). */
struct ProgramDef {
  std::string id;
  std::vector<std::string> counts, params, states;
  std::vector<ProgramArray> arrays;
  std::vector<std::string> outputs;
  std::vector<ProgramEvent> events;
  void (*run)(unsigned *H, unsigned n);
  unsigned maxModes;   // the most a model of it may have
};
const std::vector<ProgramDef> &programs();
const ProgramDef *program(std::string_view id);

/** The block's layout (src/lang/program.js cLayout): word of each name; o_<array> holds the array's offset. */
struct ProgramLayout {
  std::map<std::string, unsigned> words;
  unsigned header;
  std::vector<std::string> arrays;   // the program's, then out_<output>
};
ProgramLayout programLayout(const ProgramDef &a);

/** What a program is loaded with: a model. Values set in order: params, then init. */
struct ProgramModel {
  std::map<std::string, unsigned> counts;
  std::map<std::string, std::vector<float>> arrays;
  std::map<std::string, std::vector<std::uint32_t>> indices;   // index arrays
  std::vector<std::pair<std::string, double>> params, init;
};

/** An event in a batch: at sample `at`, its arguments by name (missing ones are 0). */
struct EventAt {
  std::string name;
  double at = 0;
  std::map<std::string, double> args;
};

class Program {
 public:
  Program(const ProgramDef &a, const ProgramModel &model);

  const ProgramDef &def() const { return a_; }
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
  std::vector<std::span<const float>> run(unsigned n, const std::vector<EventAt> &events = {});

 private:
  unsigned word(std::string_view name) const;
  bool isCount(std::string_view name) const;
  const ProgramDef &a_;
  ProgramLayout L_;
  std::map<std::string, std::size_t, std::less<>> at_, sz_;
  std::vector<std::uint32_t> block_;
};

}  // namespace resonant
