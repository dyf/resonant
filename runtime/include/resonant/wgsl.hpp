// The GPU kernels from the compiler's templates (docs/native.md, module 10): a port of src/engine/wgsl-template.js
// (expand, kernelNumbers) and of the kit's assembly in src/engine/wgsl-kit.js (kitFromTemplates,
// retimeFromTemplate). The templates themselves are data the build writes (dist/kit_wgsl.inc), so the runtime
// writes the very WGSL the page does, character for character, with no compiler.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "resonant/grid.hpp"

namespace resonant::wgsl {

/** One kernel, rewritten for the kit, as a template: its code, its parameter struct, its run function's parameters
 * (li, wid, sgi, sgs), its workgroup arrays (name and size, either maybe a placeholder) in order. */
struct Part {
  std::string_view code, structText;
  std::vector<std::string_view> params;
  std::vector<std::pair<std::string_view, std::string_view>> wg;
};
/** A grid instrument's kernels: kind (plain, coupled, split), its sums per step (coupled), without and with
 * subgroups, and its step-change pass. */
struct GridTemplate {
  std::string_view id, name, kind;
  unsigned NA;
  std::array<Part, 2> kernel;
  std::string_view retime;
};
/** A modal kind's (drum2, bass, guitar) kernel for WG threads, without and with subgroups. */
struct ModalTemplate {
  std::string_view kind;
  unsigned WG;
  std::array<Part, 2> kernel;
};

/** A modal kind's sizes (its kernel's layout, src/parts/assembly.js wgslLayout): tapes per sample, the parameter
 * block's words and the word that holds a batch's sample count, its regions' capacity in the kit, and the state
 * words a batch reads back. */
struct ModalKindInfo {
  std::string_view kind;
  unsigned tapes, words, nWord, st, md, ix, read;
};

const GridTemplate *gridTemplate(std::string_view id);
const ModalTemplate *modalTemplate(std::string_view kind, unsigned WG);
const ModalKindInfo *modalKind(std::string_view kind);
/** The workgroup sizes the kit has templates for. */
inline constexpr std::array<unsigned, 2> KIT_WG = {256, 512};

using Numbers = std::map<std::string, std::int64_t, std::less<>>;

/** Workgroup floats a reduction of NA sums takes (wgsl-common.js redFloats). */
inline unsigned redFloats(unsigned NA, unsigned WG) {
  const unsigned nsg = WG / 4 > 32 ? WG / 4 : 32, r = NA * nsg;
  return r > WG ? r : WG;
}
/** The numbers a kind of kernel's text depends on (wgsl-template.js kernelNumbers). */
Numbers kernelNumbers(std::string_view kind, unsigned G, unsigned NI, unsigned NI0, unsigned WG, unsigned NA);
/** A template with its numbers: slot blocks repeated CPT times, placeholders replaced (wgsl-template.js expand). */
std::string expand(std::string_view code, const Numbers &numbers);

/** Two plates side by side (the hi-hat, wgsl-split.js splitCounts): the inside cells, the left plate's first. */
struct Split {
  std::vector<std::uint32_t> order;
  unsigned NI0 = 0;   // the left plate's
};
Split splitCounts(const Grid &grid);
/** Workgroup floats a split kernel needs (wgsl-split.js splitFloats). */
double splitFloats(unsigned G, unsigned WG);

/** Where a kit voice's regions sit in the shared buffers, in 4-byte words (wgsl-kit.js STORAGE's order). */
inline constexpr std::array<std::string_view, 8> REGIONS = {"st", "tape", "cr", "cp", "fld", "psi", "md", "ix"};
enum Region { ST, TAPE, CR, CP, FLD, PSI, MD, IX };
/** Which shared buffer each region is in: rw, ro, rou. */
inline constexpr std::array<int, 8> ARENA_OF = {0, 0, 0, 0, 1, 1, 1, 2};
using Bases = std::array<std::uint32_t, REGIONS.size()>;

/** A voice of the kit: a grid instrument (its template, its grid) or a modal kind (name: the voice's own). */
struct KitVoice {
  const GridTemplate *grid = nullptr;
  std::string modal;        // the kind, for a modal voice
  std::string name;         // a modal voice's name (the kit's header line)
  unsigned G = 0, NI = 0, NI0 = 0;
  Bases bases{};
};
struct Kit {
  std::string code;
  unsigned workgroupWords = 0;
};
/** The kit's kernel for its voices, a workgroup each, in order (wgsl-kit.js kitFromTemplates). */
Kit kitWGSL(const std::vector<KitVoice> &voices, unsigned WG, bool subgroups);
/** The microphone's program, one for every instrument with a stick (src/engine/stick.js EAR_WGSL). */
std::string_view earWGSL();
/** A grid voice's step-change pass in the kit (wgsl-kit.js retimeFromTemplate). */
std::string retimeWGSL(const GridTemplate &t, unsigned G, unsigned NI, const Bases &bases);

}  // namespace resonant::wgsl
