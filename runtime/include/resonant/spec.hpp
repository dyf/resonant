// An instrument as the runtime sees it: the data the compiler writes (build/kit-data.js, dist/kit_specs.inc,
// dist/kit_geometry.inc and dist/kit_control.inc).
#pragma once
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace resonant {

enum class PickupKind { displacement = 0, velocity = 1, acceleration = 2 };

/** A function of a place (x, y in instrument radii, y down) and the instrument's physical values (Spec::physics): an
 * outline (non-zero inside) or a field's value. */
using GeometryFn = double (*)(double x, double y, const double *own);

struct Outline {
  std::string name;   // a ui.shape, or "default"
  GeometryFn inside;
  std::vector<GeometryFn> fields;   // one per field of the spec
  bool freeEdge = false;   // spec.geometry.edge 'free': the grid adds the rim's ring of cells (buildGrid)
};

struct GridSize {
  unsigned G;   // cells across
  double R;     // cells per instrument radius
};

/** An instrument's kernels (dist/kit.c, src/engine/c.js), on a state of its own (opaque, size() bytes). */
struct Kernels {
  unsigned (*size)();
  void (*init)(void *S);
  void (*setG)(void *S, unsigned G);
  unsigned (*gmax)();
  void *(*addr)(void *S, int what);   // where one of the state's arrays is (Addr)
  unsigned (*cur)(void *S);           // which of the two displacement buffers is now
  void (*reset)(void *S);
  unsigned (*run)(void *S);           // one batch, as the parameter block says; returns the samples made
  // the same batch as part tid of nt, each on a thread of its own, sync(ctx) a barrier across them: the bits are the
  // same for any nt (up to 12: src/engine/c.js KIT_NB); run is runPart(S, 0, 1, nullptr, nullptr)
  unsigned (*runPart)(void *S, unsigned tid, unsigned nt, void (*sync)(void *), void *ctx);
  void (*vkInit)(void *S);            // the plate coupling's start (nullptr without one)
};

/** The plate coupling (src/engine/coupling.js): none, stretching, or von Karman through stress modes. */
enum class CouplingKind { none = 0, stretch = 1, vk = 2 };

/** One operator to probe (src/modal/modes.js): the parameters that switch it on (by index), and its sign. */
struct Probe {
  std::string name;
  std::vector<std::pair<int, double>> params;
  double sign;
};
/** A carried value rebuilt from the modes (the operator applied to the displacement now or before). */
struct ModalCarry {
  std::string name, op;
  bool ofPrev;
};
/**
 * The linear part, for playing with modes (spec.modal; build/kit-data.js). One explicit step is
 *   (1 + s0) u' = 2u - (1 - s0) u_ - k B u + s1 L (u - u_) - s2 B (u - u_)
 * with k, s0, s1, s2 parameters (by index; s2 -1: none) and B, L probed. nonlinear: the plate coupling's strength
 * (-1: none).
 */
struct Modal {
  bool on = false;
  std::vector<Probe> operators;
  int k = -1, s0 = -1, s1 = -1, s2 = -1, nonlinear = -1;
  double lambdaMax = 0;   // the largest eigenvalue that can ever be audible (src/modal/bank.js lambdaBound)
  std::vector<ModalCarry> carries;
};

/**
 * The controls as physics (spec.control, src/lang/control.js): the inputs (named controls, with their defaults, in
 * the order the functions take them), the outputs (the parameters, then extras the page alone reads), and the step
 * count and parameters as functions of the inputs (then the physical values, Spec::physics) and the rate.
 */
struct Control {
  std::vector<std::pair<std::string, double>> inputs;
  std::vector<std::string> extra;
  double (*steps)(const double *in, double fs, double R);
  void (*params)(const double *in, double fs, double K, double R, double *out);
};

/**
 * A physical value of an instrument (spec.physics, src/lang/own.js): what its fit found for each of its shapes (the
 * crash, the ride), and the least and most a piece's `physics` setting may give in its place.
 */
struct PhysicsValue {
  std::string id, unit;
  double min, max;
  std::string about;
  std::vector<double> value;
};

struct Spec {
  std::string id;
  std::vector<std::string> params;   // the instrument's parameters, in block order
  std::vector<std::string> ramps;    // those that glide through a batch (a subset of params)
  double fingerDamp;
  double fingerPush;                 // its press and rub, over the engine's (params.hpp)
  int pickup;                        // PickupKind
  double gain;
  double nearHz;                     // an acceleration pickup hears velocity as much there (pickupNear), 0: not at all
  double cancelHz;                   // below it the plate's two faces cancel in the air (pickupCancel), 0: they don't
  std::vector<std::string> fields;   // per-cell fields, in the kernels' order
  std::vector<Outline> outlines;     // the first is the default
  GridSize cpu, gpu;                 // default grids
  unsigned coarsest;                 // the fewest cells across it is played on, whatever is asked for
  unsigned fine;                     // cells across on the CPU in an offline render (Session::fine)
  double tunedR;                     // R of the grid the instrument was tuned on (grid.tuned, else the GPU's)
  std::vector<std::string> carries;  // per-cell values carried from step to step
  CouplingKind coupling;
  unsigned airyModes;                // the stress modes the von Karman coupling wants
  Modal modal;
  Kernels kernels;
  Control control;
  bool stick = false;                // struck by a stick and heard by a microphone in the air (src/engine/stick.js)
  bool shell = false;                // a curved plate: stiffer wherever bending stretches it (src/engine/shell.js)
  double plate = 0;                  // two plates face to face, laid out side by side: each one's radius in the grid's (0: one plate)
  int least = -1;                    // the field measured from its least value over the cells (src/engine/grid.js), -1: none
  std::vector<PhysicsValue> physics;
};

/** A setting by name (a control's id), or nothing: the inputs of Control's functions take their defaults then. */
using Setting = std::function<std::optional<double>(std::string_view)>;
/** The instrument's physical values, in Spec::physics order: the settings' ("physics.stiff"), else its shape's own. */
std::vector<double> ownValues(const Spec &spec, const Setting &ui);
/** The control functions' inputs from settings, in order: the controls, then the physical values. */
std::vector<double> controlInputs(const Spec &spec, const Setting &ui);
/** Simulation steps per sample (spec.steps). */
unsigned stepsFor(const Spec &spec, const Setting &ui, double fs, double R);
/** The parameters, in spec.params order, then the extras (spec.setParams). */
std::vector<double> paramsFor(const Spec &spec, const Setting &ui, double fs, unsigned K, double R);

/** Every instrument the kit was built with, in the compiler's order. */
const std::vector<Spec> &specs();
/** One by id; nullptr if none. */
const Spec *spec(std::string_view id);

}  // namespace resonant
