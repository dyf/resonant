// The simulating voices (docs/native.md, step 3, module 8): a grid
// instrument, the kick, a bass's or guitar's strings. Each simulates at its own rate, resamples to
// the sound card's into a queue, mixes a block at a time, and sleeps once it has been silent for a while with
// nothing pushing it, waking at the next message that could make sound.
#pragma once
#include <array>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "resonant/core.hpp"
#include "resonant/dsp.hpp"
#include "resonant/kick.hpp"
#include "resonant/params.hpp"
#include "resonant/piano.hpp"
#include "resonant/strings.hpp"

namespace resonant {

/* ------------------------------ sleep ------------------------------ */

inline constexpr double SILENT = 1e-5;      // output below this counts as silence
inline constexpr double SLEEP_AFTER = 0.5;  // seconds of silence, with nothing pushing, before a voice sleeps
/** The loudest of x's samples. */
double peakOf(std::span<const float> x);
/** Seconds of silence after `seconds` more output whose peak was `peak` (back to 0 on any sound or push). */
inline double quietAfter(double quiet, double peak, double seconds, bool pushing, double silent = SILENT) {
  return peak < silent && !pushing ? quiet + seconds : 0;
}
/** What counts as silence from two cymbals whose rod is at `rod` (0: they just touch; below it, pressed). Held bent
 * against each other they hiss for ever: single floats round every cell's place, the coarser the further it is from 0,
 * up to 0.0014 a millimetre (0.14 displacement units) pressed, for the thickest on the finest grid the page plays. */
inline double silenceAt(double rod) { return SILENT + 0.01 * std::max(0.0, -rod); }

/* ------------------------------ the voices ------------------------------ */

inline constexpr unsigned VIS_BLOCKS = 12;   // 128-sample blocks between visual reports

/** Where a voice plays: the sound card's rate, and the audio time (s) of the next sample this voice outputs. */
struct Host {
  double rate;
  std::function<double()> now;
};

/** A voice's visual report. */
struct Report {
  bool asleep = false;
  double load = 0;      // simulating time over audio time
  std::string engine;   // grid, modes, asleep
  std::vector<float> u, e;
  unsigned modes = 0;
  std::optional<std::pair<double, double>> beater;   // the kick: contact force and the beater's position
  struct String {
    int fret;
    std::vector<float> y;
  };
  std::vector<String> strings;
};
using Post = std::function<void(const Report &)>;

/**
 * A sim's own state at a sample (docs/native.md, step 10): what it holds, not a picture of it. Taken on a copy run
 * up to that sample from the start of the batch it falls in, so the sound goes on exactly as without it.
 */
struct Inspection {
  double t = 0;              // the time asked for (s of output)
  double taken = 0;          // the time of the sample it was taken at: t to within a sample, unless asked too late
  std::uint64_t sample = 0;  // that sample, counted at the sim's rate since it was built
  double fs = 0;             // the sim's rate
  std::string engine;        // grid, modes, asleep
  unsigned G = 0;            // u, up, e: G x G, row by row (a grid instrument's grid; the kick's drawing grid)
  std::vector<float> u, up, e;          // displacement now and a step before, and the energy (a grid instrument)
  std::map<std::string, std::vector<float>> arrays;   // an assembly's state arrays by name (kick, toms, strings)
  std::map<std::string, double> values;               // and its scalar states
  std::vector<std::vector<float>> strings;            // a string instrument: each string's shape, bridge to fret
};

/** Something the mix plays: a voice that simulates in it (Sim), or one that is sent its samples (Ring). */
class Source {
 public:
  virtual ~Source() = default;
  /** Add the next L samples at the sound card's rate into mix. */
  virtual void mixInto(float *mix, unsigned L) = 0;
  /** Heard by two microphones (the piano): mixInto gives their mean, and sideInto, called after it for the same samples,
   * half of the left's difference from the right's. */
  virtual bool wide() const { return false; }
  virtual void sideInto(float *, unsigned) {}
};

/**
 * Plays samples sent to it at the simulation's rate (a GPU voice's): through the voice's pickup or amp, its gain, and
 * the converter to the sound card's rate.
 */
class Ring : public Source {
 public:
  struct Setup {
    const Spec *pickup = nullptr;   // a grid instrument's pickup
    std::optional<AmpKind> amp;     // a string instrument's amp, with its knobs
    AmpKnobs knobs;
    double gain = 1;
  };
  /** under: the samples ran out mid-stream. */
  Ring(Host host, Setup d, std::function<void()> under);
  void samples(std::span<const float> s, double fs);
  /** The sender is asleep: no samples is no dropout. */
  void idle() { fed_ = false; }
  void amp(const AmpKnobs &k);
  void gain(double g);
  void clear() {
    if (amp_) amp_->reset();
  }
  void mixInto(float *mix, unsigned L) override;

 private:
  static constexpr unsigned RING = 32768;
  Host host_;
  Setup d_;
  std::function<void()> under_;
  std::vector<float> ring_ = std::vector<float>(RING), x_, y_;
  unsigned w_ = 0, r_ = 0, n_ = 0;
  bool fed_ = false;
  double fs_ = 0, gain_, ampFs_ = 0, underAt_ = -1;
  std::unique_ptr<Resampler> rs_;
  std::unique_ptr<Pickup> pick_;
  std::unique_ptr<StringAmp> amp_;
};

/** A voice that simulates here: produce(n) gives n samples at its rate fs; they are resampled and queued. */
class Sim : public Source {
 public:
  virtual bool ready() const = 0;
  bool asleep() const { return asleep_; }
  /** Resampled samples waiting. */
  unsigned queued() const { return fn_; }
  double fs() const { return fs_; }
  void mixInto(float *mix, unsigned L) override;
  bool wide() const override { return bool(side_); }
  void sideInto(float *mix, unsigned L) override {
    if (side_)
      for (unsigned i = 0; i < std::min<std::size_t>(L, side_->block.size()); i++) mix[i] += side_->block[i];
  }
  /** Its state at output time t (as a stroke at t would start), taken when it simulates that sample. */
  void inspect(double t) { wanted_.push_back(t); }
  /** The states taken since the last call. */
  std::vector<Inspection> taken() { return std::exchange(taken_, {}); }

 protected:
  Sim(Post post, double fs, Host host, bool wide = false);
  virtual bool pushing() const = 0;
  virtual double silence() const { return SILENT; }
  virtual std::span<const float> produce(unsigned n) = 0;
  /** A wide voice's other channel, for the samples produce() last gave. */
  virtual std::span<const float> sides() const { return {}; }
  /** The state a samples into the batch of n about to be produced, taken on a copy (engine, arrays, ...). */
  virtual Inspection stateAt(unsigned a, unsigned n) = 0;
  virtual void report(unsigned L) = 0;
  virtual void rated(double) {}
  void setRate(double fs);
  /** The clock went on by n samples that were not simulated: what waits its turn is that much nearer. */
  virtual void skipped(int n) = 0;
  void keepTime();
  void wake() {
    keepTime();
    asleep_ = false;
    quiet_ = 0;
  }
  /** Audio time (s) -> samples from now at the simulation rate, for an event due then (none: as soon as possible). */
  int delayFor(std::optional<double> at) const;
  double load() const { return busyMs_ / audioMs_; }

  Post post_;
  double fs_;
  Host host_;
  bool asleep_ = false;

 private:
  void take(unsigned n, bool asleep, unsigned L);
  std::optional<double> ahead_;   // the clock over the samples made (s), the most it has been
  std::vector<double> wanted_;
  std::vector<Inspection> taken_;
  std::uint64_t produced_ = 0;
  static constexpr unsigned FIFO = 16384;
  /** A channel on its way to the sound card's rate: the resampler, the last samples made, those waiting to be played. */
  struct Channel {
    Channel(double from, double to) : rs(from, to) {}
    Resampler rs;
    std::vector<float> tail = std::vector<float>(TAIL), fifo = std::vector<float>(FIFO), y, block;
  };
  void resample(const float *x, const float *side, unsigned n);
  /** How long before the last sample made the next output lies (s; at equal rates: a sample after it). */
  double lag() const { return (double(in_) - 1 - double(out_) * (fs_ / host_.rate)) / fs_; }
  static constexpr unsigned TAIL = 128;
  Channel main_;
  std::unique_ptr<Channel> side_;
  std::uint64_t in_ = 0, out_ = 0;          // the resampler's samples since it started
  int skip_ = 0;                            // outputs to leave out (setRate)
  unsigned fr_ = 0, fn_ = 0;
  double quiet_ = 0;
  unsigned blocks_ = 0;
  double busyMs_ = 0, audioMs_ = 0;
};

/* the grid voice's messages */
struct GridSetup {
  std::string inst;
  double fs = 48000;
  unsigned G = 0;
  double R = 0;
  std::string shape;
  unsigned K = 1;
  double frad = 2;
  std::uint32_t mk = 0;
  std::optional<double> actZ, actV, actT, actW;
  std::optional<double> again = std::nullopt;   // a rebuild: the hits sent for after this time are sent again
  std::vector<double> own{};   // its physical values (ownValues); none: its shape's
};
struct GridParams {
  unsigned K;
  std::vector<double> P;
};
struct GridHit {
  Hit h;   // startS is set from at
  std::optional<double> at;
};
struct GridFinger {
  bool on;
  double pos[2];
  double rub = 0;
};
struct GridMic {
  std::uint32_t mk;
};
struct GridAct {
  std::optional<double> z, v, T, w;
};
struct Clear {};
using GridMsg = std::variant<GridParams, GridHit, GridFinger, GridMic, GridAct, Clear>;

/** A grid instrument on the CPU. */
class GridSim : public Sim {
 public:
  GridSim(Post post, const GridSetup &d, Host host);
  bool ready() const override { return !P_.empty(); }
  void onMessage(const GridMsg &d);
  /**
   * Built again: a hit due and not yet played still comes. On the same grid (another rate, say) the instrument rings
   * on; on another it starts from rest.
   */
  void rebuild(const GridSetup &d);
  const Spec &spec() const { return spec_; }
  Core &core() { return core_; }

 protected:
  bool pushing() const override;
  double silence() const override { return silenceAt(ex_.act.z); }
  std::span<const float> produce(unsigned n) override;
  void report(unsigned L) override;
  Inspection stateAt(unsigned a, unsigned n) override;
  void rated(double fs) override;
  void skipped(int n) override;

 private:
  void newStep(double fs, unsigned K);
  /** What the plate at the rate it leaves would go on to sound, at the new one's samples (see bridge_). */
  std::vector<float> goesOn(double fs) const;
  void overlay(float *x, std::size_t n);
  std::map<std::string, std::vector<float>> lastLaplacian(const std::vector<float> &prev) const;
  /** The mic's sample a step after the last (the next one made), worked out on a copy. */
  float nextRaw();
  const Spec &spec_;
  Core core_;
  std::unique_ptr<Core> scratch_;   // inspections run a copy of core_ here
  unsigned K_;
  Excitation ex_;
  Pickup pickup_;
  std::vector<float> obuf_;
  std::vector<float> raw_ = std::vector<float>(32);   // the last samples before the pickup
  // after a change of rate, until the sound that leaves the plate from then on has all reached the microphone, and a
  // little over which it fades: the same plate at the old rate
  std::vector<float> bridge_;
  std::size_t bridged_ = 0;
  double R_;
  std::string shape_;
  std::vector<double> P_;
};

/* the kick's messages */
struct KickShow {
  KickDisplay display;
  std::vector<std::uint32_t> ix;   // the drawing grid's inside cells
  double scale;
  unsigned NN;
};
struct KickModelMsg {
  std::shared_ptr<const KickModel> model;
  std::optional<Beater> beater;
  std::optional<double> gain;
  KickShow display;
  std::optional<double> again;   // a rebuild: the strokes sent for after this time are sent again
};
struct KickStroke {
  double v, hold = 0;
  std::shared_ptr<const std::vector<float>> kin, top;
  std::optional<double> at;
};
struct KickRelease {};
struct KickBeater {
  Beater beater;
};
struct KickMic {
  std::string mic;
  double gain;
  std::optional<Outside> outside;
};
using KickMsg = std::variant<KickModelMsg, KickStroke, KickRelease, KickBeater, KickMic, Clear>;

/** The kick drum's modal engine. */
class KickSim : public Sim {
 public:
  KickSim(Post post, const KickModelMsg &d, Host host);
  bool ready() const override { return kick_.ready(); }
  void onMessage(const KickMsg &d);
  /** Built again (another rate, say): the drum rings on, and a stroke due and not yet played still comes. */
  void rebuild(const KickModelMsg &d);
  KickEngine &kick() { return kick_; }

 protected:
  bool pushing() const override;
  std::span<const float> produce(unsigned n) override;
  void report(unsigned L) override;
  Inspection stateAt(unsigned a, unsigned n) override;
  void skipped(int n) override {
    for (Due &x : due_) x.n = std::max(0, x.n - n);
  }

 private:
  struct Due {
    int n;
    KickStroke s;
  };
  void strike(const KickStroke &s, KickEngine &k);
  void show(const KickModelMsg &d);
  KickEngine kick_;
  std::string mic_ = "inside";
  double gain_ = 1;
  KickShow display_;
  std::vector<float> disp_, glow_, dispU_, buf_;
  std::vector<Due> due_;
};

/* a string instrument's messages */
struct StringSetup {
  std::string inst;   // bass, guitar
  double fs = 48000;
  TableOpts tables;
  double gain = 1;
  AmpKind ampKind = AmpKind::bass;
  AmpKnobs amp;
  std::optional<double> again;   // a rebuild: what was sent for after this time is sent again
  StringParams P{};   // its physical values (no strings: the instrument's own)
};
struct StringNote {
  unsigned s;
  int fret;
  std::optional<Pluck> how;
  std::optional<double> hold;
  std::optional<double> at, later;
};
struct StringOff {
  unsigned s;
  double damp;
  std::optional<double> at, later;
};
struct StringTablesMsg {
  TableOpts tables;
  std::optional<double> at, later;
};
struct StringBendMsg {
  unsigned s;
  double semis, vib = 0;
  std::optional<double> at, later;
};
struct StringAmpMsg {
  AmpKnobs amp;
};
using StringMsg = std::variant<StringNote, StringOff, StringTablesMsg, StringBendMsg, StringAmpMsg, Clear>;

/** A bass or guitar: its strings' modes, the hands' events at their samples, the amp after the pickups. */
class StringSim : public Sim {
 public:
  StringSim(Post post, const StringSetup &d, Host host);
  bool ready() const override { return e_.ready(); }
  void onMessage(const StringMsg &d);
  /** Built again (another rate, say): the strings ring on, and what is due and not yet played still comes. */
  void rebuild(const StringSetup &d);
  StringEngine &strings() { return e_; }

 protected:
  bool pushing() const override { return !due_.empty(); }
  void skipped(int n) override {
    for (Due &x : due_) x.n = std::max(0, x.n - n);
    keepLengths();
  }
  std::span<const float> produce(unsigned n) override;
  void report(unsigned L) override;
  Inspection stateAt(unsigned a, unsigned n) override;

 private:
  using Timed = std::variant<StringNote, StringOff, StringTablesMsg, StringBendMsg>;
  struct Due {
    int n;
    Timed d;
  };
  void apply(const Timed &d, int at, StringEngine &e);
  /** The audio time it was sent for (none: as soon as possible). */
  static std::optional<double> timeOf(const Timed &d);
  /** Each release waiting as long after its note as it was played, though the note comes late. */
  void keepLengths();
  StringParams P_;
  StringEngine e_;
  double gain_;
  StringAmp amp_;
  std::vector<Due> due_;
  std::vector<float> buf_;
  static constexpr unsigned PAST = 8192;   // of the pickups' sound, for an amp at a new rate to settle on
  std::vector<float> past_;
};

/* the piano's messages */
struct PianoSetup {
  double fs = 48000, gain = 1;
  PianoParams P;
  std::shared_ptr<const PianoBoard> board;
};
struct PianoKeyMsg {
  int pitch;
  double speed;   // m/s; 0: the key is let go
  std::optional<double> at;
};
enum class PianoPedal { sustain, sostenuto, soft };
struct PianoPedalMsg {
  PianoPedal which;
  double value;
  std::optional<double> at;
};
using PianoMsg = std::variant<PianoKeyMsg, PianoPedalMsg, Clear>;

/** The piano, as two microphones hear it. */
class PianoSim : public Sim {
 public:
  PianoSim(Post post, const PianoSetup &d, Host host);
  bool ready() const override { return e_.ready(); }
  void onMessage(const PianoMsg &d);
  /** Built again (other values, another rate): what rings goes on, and what is due and not yet played still comes. */
  void rebuild(const PianoSetup &d);
  PianoEngine &piano() { return e_; }

 protected:
  bool pushing() const override { return !due_.empty() || e_.pushing(); }
  void skipped(int n) override {
    was_.clear();
    for (Due &x : due_) x.n = std::max(0, x.n - n);
  }
  std::span<const float> produce(unsigned n) override;
  std::span<const float> sides() const override { return sideOut_; }
  void report(unsigned L) override;
  Inspection stateAt(unsigned a, unsigned n) override;

 private:
  using Timed = std::variant<PianoKeyMsg, PianoPedalMsg>;
  struct Due {
    int n;
    Timed d;
  };
  static void apply(const Timed &d, PianoEngine &e);
  /** Run e for n samples, what is due played at its sample; into (none: the sound is not wanted). */
  void play(PianoEngine &e, const std::vector<Due> &now, unsigned n, std::vector<float> *mid, std::vector<float> *side) const;
  std::vector<Due> dueBy(unsigned n) const;
  PianoEngine e_;
  static constexpr unsigned FADE = 240;   // samples
  struct Was {
    PianoEngine e;
    unsigned at;   // samples of its fade done
  };
  std::vector<Was> was_;   // before each of the last rebuilds, the oldest first, until it has faded out
  double gain_;
  std::vector<Due> due_;
  std::vector<float> out_, sideOut_;
};

}  // namespace resonant
