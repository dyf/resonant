// Strings as modes, for the bass and the guitar, each stopped at a fret, and the engine that plays them on their assembly
// (src/parts/strings.js) through the generic host (assembly.hpp).
//
// Each string is pinned at the bridge and at the fret (or the nut) that stops it: a stiff string of speaking length L,
// tension T, mass per length mu, bending stiffness EI:
//   w_n = c k_n sqrt(1 + (EI/T) k_n^2),  k_n = n pi / L,  c = sqrt(T / mu)
// with mode shapes sin(k_n x), x measured from the bridge (where the pickups and the plucking hand stay), in two
// polarizations: vertical (towards the frets and the pickups' poles) and horizontal (along the body). The modes are
// normalised to unit modal mass: displacement u(x) = sum a_n psi_n(x), psi_n = sqrt(2/(mu L)) sin k_n x.
//
// Losses per mode: sigma(f) = s0 + s1 f + sn f / f_open + s2 f^2 (air, internal friction, the windings; all but s0 grow as
// strings age; sn: by overtone, the same on every string), more up and down (vertical), where the neck also takes energy at
// its own two resonances (necks): sigma += (T / L) Re Y(f), Y the neck's mobility at the string's end. Tension modulation
// (Kirchhoff-Carrier): V = EA/(8 L) (int u_x^2)^2 = beta G^2, G = sum LAM_n a_n^2, LAM_n = k_n^2 / mu, beta = EA / (8 L).
//
// What the engine needs for each string at each fret (stringTables): the update coefficients K1, K2, UD, UDH (as the
// drum's), LAM, and each pickup's weights PA, PB (the string's displacement over its pole). For each pluck, the plucking
// hand's weights PLK.
//
// The frets (fretTables): a string stopped at a fret has the others at x_j = L 2^(-j/12) from the bridge, j = 1 the next
// one up, so mode n's shape there is sin(n pi 2^(-j/12)): one table for every string at every fret. The action is how high
// the string sits above the frets, given at the 12th fret of the open string (a12); the saddle twice that above the fret
// plane, the string a straight line from the fret it is stopped at (or the nut) to the saddle, plus a little relief (the
// neck's bow, deepest midway): gap_j = 2 a12 (1 - 2^(-j/12)) + relief sin(pi x_j / scale).
#pragma once
#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "resonant/assembly.hpp"

namespace resonant {

struct StringSpec {
  std::string name;
  double f, T, B, core, pole;   // open pitch (Hz), tension (N), inharmonicity, steel core's diameter, height over the pickups' poles (m)
};
struct Pickups {
  double neck, bridge, aperture, offCentre;   // m from the bridge; how far beside the poles' middle the strings are
};
/** One of the neck's resonances, which take energy from the strings. */
struct NeckMode {
  double f, Q, kg;
};
/** An instrument: its values fitted to recordings straight from the pickups (docs/instruments.md; bassDefaults, guitarDefaults). */
struct StringParams {
  std::string name;
  double scale = 0;                                // the open strings' length (m)
  int frets = 0;
  double muRef = 0;                                // the mass per length the pickups' level is given for (kg/m)
  std::vector<StringSpec> strings;
  double s0 = 0, s1 = 0, sn = 0, s2 = 0;           // losses: 1/s; per Hz; per overtone; per Hz^2
  double vertical = 0;                             // the vertical polarization's losses relative to the horizontal's
  double give = 0;                                 // how far the bridge moves (m a newton): the strings ring each other through it (0: they don't)
  double split = 0;                                // the horizontal polarization's frequencies, a little higher (the bridge's stiffness)
  double fmax = 0;                                 // modes kept up to (Hz, open string)
  std::vector<NeckMode> necks;
  int reach = 0;                 // how many frets past the one it is stopped at a string can meet
  double relief = 0, touch = 60;   // the neck's bow (m); how fast the finger damps the string it holds (1/s)
  Pickups pickups{};
  double E_steel = 2e11;
};
StringParams bassDefaults();
StringParams guitarDefaults();

/** The tables' options (the strings instruments' `tables`): the strings' age, the pickup blend, the action. */
struct TableOpts {
  double age = 1, pickup = 0.5, action = 1.6e-3;
};

inline constexpr std::array<const char *, 8> STRING_TABLES = {"K1", "K2", "UD", "UDH", "LAM", "PA", "PB", "BR"};
/** How many of them an instrument's assembly takes: the last (the bridge) only where the strings share one that gives. */
inline std::size_t tableCount(const StringParams &P) { return STRING_TABLES.size() - (P.give > 0 ? 0 : 1); }
/** Per-mode tables, in STRING_TABLES order. */
using StringTables = std::array<std::vector<float>, 8>;

/** The fret's speaking length: equal temperament from the bridge. */
double fretLength(double fret, double scale);
/** Modes per polarization for each string: those under fmax when open. */
std::vector<unsigned> modeCounts(const StringParams &P);
/**
 * What every string shares at the frets (reach of them past the one it is stopped at; row: the most modes a string has).
 * SZ: each mode's shape at each; FH: the action's part of the gap there; QF: how far the string can be there for its stretch
 * (sum SZ^2 / n^2); and by the fret a string is stopped at (0: open): FR, the neck's bow there; BF, 2 L / pi^2 (with QF, the
 * most a string can move at a fret, squared, for its G); NW, how much larger its modes' norm is than open.
 */
struct FretTables {
  std::vector<float> SZ, FH, QF, FR, BF, NW;
};
FretTables fretTables(const StringParams &P, unsigned row);
/** The neck's mobility at a string's end, its real part (m/s a newton): what takes energy from a string at w. */
double neckMobility(const StringParams &P, double w);
/** What a pickup makes of a string's motion over its poles: a gain that keeps a small swing's level that of its velocity. */
double pickupGain(const StringParams &P, unsigned si);
/**
 * String si's tables stopped at a fret (fs: the simulation rate; age scales the losses that grow with it), written at
 * offset o (2N modes: N vertical, then N horizontal). Modes above fs/4 or fmax x 2 are made inert (K1 = 2, K2 = 1,
 * UDH = 0: they hold zero). Returns beta (scaled by h^2) for the tension modulation.
 */
double stringTables(const StringParams &P, unsigned si, unsigned N, int fret, double fs, StringTables &out,
                        std::size_t o, const TableOpts &opts = {});
/**
 * The plucking hand's weights on one string (2N modes): a force spread over width (m) at x (m from the bridge), at an angle
 * (radians from the vertical) between the polarizations.
 */
void pluckWeights(const StringParams &P, unsigned si, unsigned N, double L, double x, double width, double angle,
                  std::span<float> out);
/** The string's stiffness at a point (N/m): how hard a finger pulls for a given displacement there. */
double pointStiffness(const StringParams &P, unsigned si, double L, double x);

struct StringModel {
  StringParams P;
  double fs = 0, h = 0;
  unsigned M = 0;
  std::vector<unsigned> Ns, starts;
  std::vector<int> frets;
  std::vector<double> betas;
  StringTables t;
  TableOpts opts;
};
/** A fresh model of an instrument: every string at its fret (none given: open), tables for all. */
StringModel stringModel(const StringParams &P, double fs = 48000, std::vector<int> frets = {}, const TableOpts &opts = {});

/** A stringModel as its assembly's model. */
AsmModel stringAsm(const StringModel &m);
const AssemblyDef &assemblyFor(const StringModel &m);
double bendTension(const StringModel &m, unsigned s, double semis);
inline constexpr double MAX_BEND = 4;
struct SlideStep {
  int fret;
  double t;
};
std::vector<SlideStep> slideSteps(int from, int to, double dur);

struct Pluck {
  double x = 0.12, width = 0.012, angle = 1.2, force = 5, time = 0.012, slip = 0;   // (slip: how long the string takes to slip off the finger, s)
};

/** A change to a string as its assembly takes it: arrays written (from word `at`), then the event that uses them. */
struct StringWrite {
  std::string name;
  std::size_t at;
  std::vector<float> data;
};
struct StringChange {
  std::vector<StringWrite> writes;
  AsmEventAt event;
};
/** Stop string s at a fret: its next tables, and the tune event (the model's fret, beta and gaps move on). */
StringChange stringFret(StringModel &m, unsigned s, int fret, int at = 0);
/** A pluck of string s: its weights, and the pluck event. */
StringChange stringPluck(const StringModel &m, unsigned s, const Pluck &how, int at = 0);
AsmEventAt stringDamp(unsigned s, double rate, int at = 0);
/** A bend of string s to semis semitones (0: back; within MAX_BEND), with vibrato vib semitones deep (0..1). */
AsmEventAt stringBend(const StringModel &m, unsigned s, double semis, double vib = 0, int at = 0);

/** Changes at samples from the next run's start (past it: a later run's). */
class StringEngine {
 public:
  StringEngine() = default;
  /** A copy that runs on by itself (its own assembly), for looking ahead without touching this one. */
  StringEngine(const StringEngine &o)
      : m_(o.m_), a_(o.a_), c_(o.c_ ? std::make_unique<Assembly>(*o.c_) : nullptr), changes_(o.changes_), tape_(o.tape_) {}
  StringEngine &operator=(const StringEngine &) = delete;
  bool ready() const { return bool(c_); }
  void setModel(StringModel m);
  /** The strings as they are, at another rate, with other tables or other values: they ring on (their frets, bends and damping too). */
  void rebuild(double fs, const TableOpts &opts) { rebuild(fs, opts, StringParams(m_.P)); }
  void rebuild(double fs, const TableOpts &opts, const StringParams &P);
  StringModel &model() { return m_; }

  void fret(unsigned s, int fret, int at = 0);
  void pluck(unsigned s, const Pluck &how = {}, int at = 0);
  void damp(unsigned s, double rate, int at = 0);
  void bend(unsigned s, double semis, double vib = 0, int at = 0);
  void slide(unsigned s, int to, double dur = 0.12, int at = 0);

  /** n samples of the pickups, valid until the next run. */
  std::span<const float> run(unsigned n);
  /** String s's displacement at points along it, from the bridge to its fret. */
  void shape(unsigned s, std::span<float> out);

  Assembly &assembly() { return *c_; }
  /** Changes waiting (for this run or a later one). */
  std::size_t pending() const { return changes_.size(); }

 private:
  using Write = StringWrite;
  struct Change {
    std::vector<Write> writes;
    AsmEventAt event;
    int betaOf = -1;   // a fret change: the string whose beta it sets
    double beta = 0;
  };
  void runRaw(unsigned n, const std::vector<AsmEventAt> &events, float *out);

  StringModel m_;
  const AssemblyDef *a_ = nullptr;
  std::unique_ptr<Assembly> c_;
  std::vector<Change> changes_;
  std::vector<float> tape_;
};

/** A string's vertical displacement at points from its modes' amplitudes (a: 2N, vertical first). */
void stringShape(const StringModel &m, unsigned s, std::span<const float> a, unsigned N, double L, std::span<float> out);

}  // namespace resonant
