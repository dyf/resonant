// The GPU's kernels, put together. They are written by hand, in runtime/gpu/*.wgsl, one text for every grid size; what is filled in
// here is a small notation of our own:
//
//   $name       a number, if `numbers` has one of that name: a size, where a region starts, a place in the workgroup's memory;
//               else a name of the voice's own (`name_2` for voice 2), as each voice has its own copy of its instrument's text
//   $each ...   the line once for each cell a thread moves, $m being 0, 1, ...: there are more cells than threads
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "resonant/grid.hpp"

namespace resonant::wgsl {

/** Which kernel: a drum's head (drum.wgsl), a cymbal's plate (cymbal.wgsl), a hi-hat's two (hihat.wgsl). */
enum class Kind { drum, cymbal, hihat };
Kind kindOf(const Spec &spec);

using Numbers = std::map<std::string, std::int64_t, std::less<>>;
/** A text with its numbers and the voice's suffix filled in, `$each` lines `cells` times. */
std::string fill(std::string_view text, const Numbers &numbers, std::string_view suffix, unsigned cells);

/** The most subgroups a workgroup may have (gpu.hpp kitWG sees to it). */
inline constexpr unsigned MOST_GROUPS = 32;
/** Floats of the workgroup's memory a kernel takes. corrects: with room for the corrected bending (plate.wgsl). */
unsigned workgroupFloats(Kind kind, unsigned G, unsigned WG, bool corrects = false);

/** The inside cells in the kernel's order: of two plates side by side the left one's first. */
std::vector<std::uint32_t> cellOrder(const Grid &grid, Kind kind);

/** Where a kit voice's regions sit in the shared buffers, in 4-byte words. */
inline constexpr std::array<std::string_view, 7> REGIONS = {"st", "tape", "cr", "cp", "fld", "psi", "ix"};
enum Region { ST, TAPE, CR, CP, FLD, PSI, IX };
/** Which shared buffer each region is in: rw, ro, rou. */
inline constexpr std::array<int, REGIONS.size()> ARENA_OF = {0, 0, 0, 0, 1, 1, 2};
using Bases = std::array<std::uint32_t, REGIONS.size()>;

/** A voice of the kit: its kernel, cells across, cells inside, regions; whether it can correct its bending for a long step. */
struct KitVoice {
  Kind kind = Kind::drum;
  unsigned G = 0, NI = 0;
  Bases bases{};
  bool corrects = false;
};
/** The kit's program for its voices, a workgroup each, in order. */
std::string kitWGSL(const std::vector<KitVoice> &voices, unsigned WG, bool subgroups);
/** The microphone's program, one for every instrument with a stick. */
const std::string &earWGSL();
/** What changes a voice's step length between batches. */
std::string retimeWGSL(const KitVoice &voice);

}  // namespace resonant::wgsl
