// A grid instrument as the engine sees it: what drum_spec.cpp, cymbal_spec.cpp and hihat_spec.cpp (runtime/src) each describe.
#pragma once
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "resonant/part.hpp"

namespace resonant {

enum class PickupKind { displacement = 0, velocity = 1, acceleration = 2 };

/** A function of a place (x, y in instrument radii, y down) and the instrument's physical values (Spec::physics): an
 * outline (non-zero inside) or a field's value. */
using GeometryFn = double (*)(double x, double y, const double *own);

struct Outline {
  std::string name;   // a ui.shape, or "default"
  GeometryFn inside;
  std::vector<GeometryFn> fields{};   // one per field of the spec
  bool freeEdge = false;   // its rim swings free: the grid adds a ring of cells round it (buildGrid)
};

struct GridSize {
  unsigned G;   // cells across
  double R;     // cells per instrument radius
};

/** An instrument's simulation (src/grid_kernels.cpp), on a state of its own: `size` bytes, no pointers in them, at first all 0. */
struct Kernels {
  std::size_t size = 0, paramBytes = 0;
  void *(*params)(void *state) = nullptr;               // the parameter block (params.hpp Layout), paramBytes long
  void (*reset)(void *state) = nullptr;                 // at rest, its grid, mask, rows and fields in place
  /** This thread's part of one batch, as the parameters say; the first part returns the samples made. The bits are the same
   * for any number of parts (up to 12: grid_state.hpp BANDS). */
  unsigned (*run)(void *state, const Part &part) = nullptr;
  void (*restretch)(void *state) = nullptr;             // the metal's stretching from a new displacement (nullptr: it does not stretch)
  float *(*field)(void *state, unsigned i) = nullptr;   // Spec::fields' i-th, a number a cell
  float *(*carry)(void *state, unsigned i) = nullptr;   // Spec::carries'
};

/** Whether the metal stretches as it bends (plate_step.hpp). */
enum class CouplingKind { none = 0, stretch = 1 };

/**
 * The controls as physics: the inputs (named controls, with their defaults, in the order the functions take them), and the step count
 * and the parameters (Spec::params) as functions of the inputs (then the physical values, Spec::physics), the sample rate, the steps a
 * sample and the grid.
 */
struct Control {
  std::vector<std::pair<std::string, double>> inputs;
  double (*steps)(const double *in, double fs, double R) = nullptr;
  void (*params)(const double *in, double fs, double K, double R, double *out) = nullptr;
  /** The steps a sample on the CPU where its step can take longer ones than the GPU's kernel (plate_step.hpp, Corrected); 0: as steps. */
  double (*longSteps)(const double *in, double fs, double R) = nullptr;
};

/**
 * A physical value of an instrument: what its fit found for each of its shapes (the
 * crash, the ride), and the least and most a piece's `physics` setting may give in its place.
 */
struct PhysicsValue {
  std::string id, unit;
  double min, max;
  std::string about;
  std::vector<double> value;
};

/** A hit on a grid instrument, `hard` from 0 to 1: its width (radii) w0 + w1 (1 - hard), how long it lasts (s) d0 + d1 (1 - hard), and
 * how strong it is. (With a stick: how long that rings on, and its speed.) */
struct HitShape { double w0, w1, d0, d1, amp; };
/** The hi-hat's rod: pressed p of the way down by the pedal, it is at open (1 - p)^2 - p press, in the displacement's units. */
struct RodTravel { double open, press; };

struct Spec {
  std::string id;
  std::vector<std::string> params;        // the parameters of its step, in block order
  std::vector<std::string> ramps{};       // those that glide through a batch when their control moves
  double fingerDamp = 0;
  double fingerPush = 1;                  // its press and rub, over the engine's (params.hpp)
  int pickup = 0;                         // PickupKind
  double gain = 1;
  double nearHz = 0;                      // an acceleration pickup hears velocity as much there (pickupNear), 0: not at all
  std::vector<std::string> fields{};      // per-cell fields, in the kernels' order
  std::vector<Outline> outlines{};        // the first is the default
  GridSize cpu{}, gpu{};                  // default grids
  unsigned coarsest = 16;                 // the fewest cells across it is played on, whatever is asked for
  unsigned fine = 0;                      // cells across on the CPU in an offline render (Session::fine)
  std::vector<std::string> carries{};     // per-cell values carried from step to step
  CouplingKind coupling = CouplingKind::none;
  HitShape hit{};
  std::optional<RodTravel> rod{};
  Kernels kernels{};
  Control control{};
  bool stick = false;                     // struck by a stick and heard by a microphone in the air (ears.hpp)
  bool shell = false;                     // a curved plate: stiffer wherever bending stretches it (shell.hpp)
  double plate = 0;                       // two plates face to face, side by side: each one's radius in the grid's (0: one plate)
  int least = -1;                         // the field measured from its least value over the cells, -1: none
  std::vector<PhysicsValue> physics{};
};

/** A setting by name (a control's id), or nothing: the inputs of Control's functions take their defaults then. */
using Setting = std::function<std::optional<double>(std::string_view)>;
/** The instrument's physical values, in Spec::physics order: the settings' ("physics.stiff"), else its shape's own. */
std::vector<double> ownValues(const Spec &spec, const Setting &ui);
/** The control functions' inputs from settings, in order: the controls, then the physical values. */
std::vector<double> controlInputs(const Spec &spec, const Setting &ui);
/** Simulation steps per sample. */
unsigned stepsFor(const Spec &spec, const Setting &ui, double fs, double R);
/** And with the bending corrected for a long step (plate_step.hpp): as few, or fewer. The GPU has no room for that on its finest grids. */
unsigned longStepsFor(const Spec &spec, const Setting &ui, double fs, double R);
/** The parameters, in spec.params order. */
std::vector<double> paramsFor(const Spec &spec, const Setting &ui, double fs, unsigned K, double R);

/** The drum, the cymbal, the hi-hat. */
const std::vector<Spec> &specs();
/** One by id; nullptr if none. */
const Spec *spec(std::string_view id);

}  // namespace resonant
