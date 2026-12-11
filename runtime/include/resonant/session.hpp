// The band as the engine sees it (src/core): the mix (mixer.js), the voices that play each piece on the CPU
// (voices.js: their CPU half), the session that keeps the kit's pieces, their settings and voices and turns gestures
// and control changes into what the voices do (session.js), and the offline renderer that drives it by sample time
// (offline.js). Everything here is synchronous: where the JavaScript awaits a voice's modes (built in a worker),
// building queues the solve and settle() runs it, which is where the offline renderer waits for them too.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "resonant/dsp.hpp"
#include "resonant/grid.hpp"
#include "resonant/instruments.hpp"
#include "resonant/json.hpp"
#include "resonant/sim.hpp"

namespace resonant {

/** A small seeded generator (src/core/session.js seeded: mulberry32): the same seed, the same strokes. */
class Seeded {
 public:
  explicit Seeded(std::uint32_t seed = 1) : a_(seed) {}
  double operator()();

 private:
  std::uint32_t a_;
};

/** The master gain for a volume setting, 0..1 (src/core/session.js masterGain). */
double masterGain(double vol);
/** A voice's left and right gains for its level and pan (-1 left .. 1 right): constant power, 1 each at the centre. */
std::pair<double, double> panGains(double gain, double pan);

/**
 * The mix (src/core/mixer.js): the simulating voices, in the order they came (a voice replaced keeps its place),
 * each with a level and a constant-power pan, through the master bus (the room, a DC blocker, the gain, the
 * limiter).
 */
class Mixer {
 public:
  Mixer(double rate, std::function<double()> now);
  double rate() const { return rate_; }
  /** What the sims see: the output rate and the audio time of the next sample. */
  Host host() const { return {rate_, now_}; }
  void setGain(double g);
  void setRoom(double v);
  void setMix(const std::string &id, double gain, double pan) { levels_[id] = {gain, pan}; }
  /** Add (or replace, in its place) a voice's sim. */
  Source *add(const std::string &id, std::unique_ptr<Source> sim);
  void drop(const std::string &id);
  /** The next L (at most 1024) samples of the mix: left and right, valid until the next call. */
  std::pair<const float *, const float *> render(unsigned L);
  /** Times a ring voice's samples ran out mid-stream (a GPU voice fell behind: should not happen offline). */
  unsigned unders = 0;
  /** Each voice's own output, before its level and pan (the offline renderer's stems). */
  std::function<void(const std::string &id, const float *x, unsigned L)> tap;

 private:
  struct Level {
    double gain = 1, pan = 0;
  };
  double rate_;
  std::function<double()> now_;
  std::vector<std::pair<std::string, std::unique_ptr<Source>>> voices_;
  std::map<std::string, Level> levels_;
  double gain_ = 1, send_ = 0.15;
  Bus bus_;
  std::vector<float> l_, r_, wet_, mix_;
};

/**
 * A gesture (src/instruments/gestures.js) or a string instrument's note, chord or bend, at audio time `at` (none:
 * as soon as possible).
 */
struct Gesture {
  std::string gesture;   // strike, press, pedal, foot, note, chord, bend
  std::optional<double> at;
  std::array<double, 2> u{0, 0};   // strike, press: where (instrument units)
  std::optional<double> vel;
  bool on = true;   // press, note, chord: on or off
  double rub = 0;
  double value = 0;   // pedal
  bool fast = false, follow = false, down = false;
  std::optional<int> pitch, s, fret;   // note
  bool slide = false;
  double semis = 0, vib = 0;   // bend
  std::vector<std::optional<int>> frets;   // chord
  bool up = false;
  std::string name;
};

class Session;

/** The audio clock the voices that simulate outside the mix keep ahead of (src/core/session.js tick). */
struct Clock {
  bool running = true;
  double now = 0, rate = 48000, ahead = 0;   // s, Hz, s
  unsigned maxBatch = 4096;
};

/** A piece's voice (src/core/voices.js, its CPU kinds): what the session calls; the work goes to its sim. */
class Voice {
 public:
  Voice(std::string id, const InstrumentDef &def, Session &session) : id(std::move(id)), def(def), session_(session) {}
  virtual ~Voice() = default;
  const std::string id;
  const InstrumentDef &def;
  std::string backend = "cpu";
  bool busy = true;
  int cfg = 0;
  double gain = 1, pan = 0;

  /** Build (or rebuild) for the settings; false if superseded. */
  virtual bool configure(std::shared_ptr<Settings> ui, std::array<double, 2> mic) = 0;
  /** Controls changed (no rebuild). */
  virtual void update() {}
  virtual void gesture(const Gesture &e);
  /** One of the voice's setters by name (a control's `on`: setBeater, setKickMic, setStrings, setAmp). */
  virtual void call(std::string_view) {}
  virtual void setMic(std::array<double, 2>) {}
  virtual void clear() {}
  /** The modes this voice waits for (a grid instrument with modes, since its last build): solved by settle(). */
  virtual bool wantsModes() const { return false; }
  virtual void loadModes() {}
  /** Simulate ahead of the clock (the GPU's voices; the CPU's run in the mix). */
  virtual void tick(const Clock &) {}
  bool insideAt(std::array<double, 2> u) const;
  virtual void drop();

 protected:
  virtual void strike(std::array<double, 2>, std::optional<double>, std::optional<double>) {}
  virtual void setFinger(bool, std::array<double, 2>, double) {}
  virtual void setRod(double, double) {}
  std::array<double, 2> gridPos(std::array<double, 2> u) const;
  std::uint32_t micCell() const;
  /** The rod's target from the pedal and the foot (the foot holds it down), and the rate it moves at. */
  std::optional<std::pair<double, double>> rodAt(double rate) const;
  void moveRod(double rate);
  void postMix();
  Mixer &mixer();
  double rand();

  Session &session_;
  std::shared_ptr<Settings> ui_;
  Grid grid_;
  std::array<double, 2> mic_{0, 0};
  double fs_ = 48000;
  unsigned K_ = 1;
  std::optional<double> pedal_;
  std::optional<bool> foot_;
};

/** Where GPU voices come from (resonant_gpu's GpuVoices, over a GpuEngine): the session itself needs no GPU. */
class GpuHost {
 public:
  virtual ~GpuHost() = default;
  /** A voice for this instrument on the GPU. */
  virtual std::unique_ptr<Voice> make(std::string id, const InstrumentDef &def, Session &session) = 0;
  virtual void beginFrame() = 0;
  virtual void endFrame() = 0;
  /** Until every batch submitted has been delivered (natively; under Emscripten the event loop delivers). */
  virtual bool settle() = 0;
  virtual std::size_t reading() const = 0;
  virtual const std::vector<std::string> &errors() const = 0;
};

/**
 * The session (src/core/session.js): the kit's pieces, each one's settings (over the shared ones) and voice. Voices
 * run on the CPU (the GPU's are module 10).
 */
class Session {
 public:
  Session(Mixer &mixer, std::uint32_t seed = 1, GpuHost *gpu = nullptr);
  /** Drops every voice (a GPU voice gives its place in the kit up). */
  ~Session();
  Mixer &mixer() { return mixer_; }
  Settings &shared() { return *shared_; }
  /** A piece's settings: its instrument's control defaults, the piece's preset, over the shared ones. */
  Settings &settingsFor(const std::string &piece);
  std::array<double, 2> &micOf(const std::string &piece);
  /** A piece's grid size on the CPU, if it chose one (settings' gridSize). */
  std::optional<unsigned> &gridSizeOf(const std::string &piece, bool gpu = false) { return (gpu ? gpuGridSize_ : gridSize_)[piece]; }
  /** (Re)build a piece's voice: nullptr if it could not be built. */
  Voice *build(const std::string &piece);
  /** Rebuild every voice, first (if given) one piece. */
  void buildAll(const std::string &first = {});
  /** Solve every mode set a voice waits for and hand it over (the JavaScript's settle). */
  void settle();
  Voice *voiceFor(const std::string &piece);
  Voice *voice(const std::string &piece);
  /** A gesture for a piece; nullptr if it could not play. */
  Voice *perform(const std::string &piece, Gesture e);
  /** A piece struck where its player usually lands (where: a place of the player's own), scattered a little. */
  Voice *play(const std::string &piece, double vel, std::optional<double> at, std::optional<std::array<double, 2>> where);
  /**
   * Change a piece's settings as its controls would (src/core/session.js set). values: an object of settings (mic:
   * [x, y]; gridSize: { cpu: G }; numbers, words).
   */
  void set(const std::string &piece, const Json &values, std::optional<double> at = std::nullopt);
  /** The master level and room to the mix. */
  void postMaster();
  /** Advance the voices that simulate outside the mix by the clock: every GPU voice's batch in one submit. */
  void tick(const Clock &clock);
  void drop(const std::string &piece);
  /** The pieces with voices, in the order they were first built. */
  std::vector<std::string> pieces() const;
  double rand() { return random_(); }
  /** Modes solved so far, by instrument and grid (src/modal/solver.js caches the same way). */
  struct Solved {
    std::shared_ptr<const Modes> modes;
    std::shared_ptr<const Operators> ops;
    std::shared_ptr<const StressModes> airy;
  };
  const Solved &solve(const Spec &spec, const Grid &grid);
  bool cached(const Spec &spec, const Grid &grid) const;
  /** Whether settle() has run: the render has started. */
  bool settled() const { return settled_; }

 private:
  Mixer &mixer_;
  std::shared_ptr<Settings> shared_;
  std::map<std::string, std::shared_ptr<Settings>> settings_;
  std::map<std::string, std::array<double, 2>> mic_;
  std::map<std::string, std::optional<unsigned>> gridSize_, gpuGridSize_;
  GpuHost *gpu_;
  std::vector<std::pair<std::string, std::unique_ptr<Voice>>> voices_;
  unsigned vid_ = 0;
  Seeded random_;
  std::map<std::string, Solved> solved_;
  bool settled_ = false;
};

/**
 * The offline renderer (src/core/offline.js): a session driven by sample time. Events reach the voices with their
 * times a little before their chunk; the mix renders a block at a time. The same score and seed give the same
 * samples.
 */
class Offline {
 public:
  explicit Offline(double rate = 48000, std::uint32_t seed = 1, GpuHost *gpu = nullptr);
  ~Offline();
  struct Result {
    std::vector<float> left, right;
    std::map<std::string, std::vector<float>> stems;
    double rate;
    unsigned unders = 0;
  };
  /**
   * Render a score (docs/headless.md): { seconds?, tail?, backend?, master: { volume, room }, kit: { piece:
   * settings }, events: [{ t, piece, gesture, ... } | { t, piece, set }] }.
   */
  Result render(const Json &score, bool stems = false);
  /**
   * The same a chunk at a time, for a host whose GPU results come from an event loop (Emscripten): start(), then
   * while advance() (the events due, then every GPU voice's next batch): while the GPU is reading, wait for it,
   * then again() (false: done); then mix(). Then finish().
   */
  void start(const Json &score, bool stems = false);
  bool advance();
  /** With the batches delivered, every GPU voice's next batch again (a voice left behind by one cut short). */
  bool again();
  void mix();
  Result finish();
  Session &session() { return session_; }

 private:
  void apply(const Json &e);
  Clock clock() const;
  struct Run;
  std::unique_ptr<Run> run_;
  GpuHost *gpu_;
  double rate_;
  std::uint64_t n_ = 0;
  Mixer mixer_;
  Session session_;
};

/** A gesture event of a score (its fields as Gesture's; at: its t). */
Gesture gestureOf(const Json &e, std::optional<double> at);

}  // namespace resonant
