// The strings (docs/native.md, step 3, module 7; src/strings/model.js, engine.js): the bass's and the guitar's
// strings as modes, each stopped at a fret, and the engine that plays them on their assembly (src/parts/strings.js)
// through the generic host (assembly.hpp). The same to the bit as the JavaScript.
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
/** An instrument (src/strings/model.js BASS_DEFAULTS, GUITAR_DEFAULTS). */
struct StringParams {
  std::string name;
  double scale = 0;
  int frets = 0;
  double muRef = 0;
  std::vector<StringSpec> strings;
  double s0 = 0, s1 = 0, sn = 0, s2 = 0, vertical = 0, give = 0, split = 0, fmax = 0;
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

double fretLength(double fret, double scale);
std::vector<unsigned> modeCounts(const StringParams &P);
/** What every string shares at the frets (src/strings/model.js fretTables); row: the most modes a string has. */
struct FretTables {
  std::vector<float> SZ, FH, QF, FR, BF, NW;
};
FretTables fretTables(const StringParams &P, unsigned row);
double neckMobility(const StringParams &P, double w);
double pickupGain(const StringParams &P, unsigned si);
/** String si's 2N modes' tables stopped at a fret, written at offset o; its beta (scaled by h^2). */
double stringTables(const StringParams &P, unsigned si, unsigned N, int fret, double fs, StringTables &out,
                        std::size_t o, const TableOpts &opts = {});
void pluckWeights(const StringParams &P, unsigned si, unsigned N, double L, double x, double width, double angle,
                  std::span<float> out);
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

/** src/strings/engine.js StringEngine: changes at samples from the next run's start (past it: a later run's). */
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
