// The band as the engine sees it (src/core): the mix (mixer.js), the voices that play each piece on the CPU
// (voices.js: their CPU half), the session that keeps the kit's pieces, their settings and voices and turns gestures
// and control changes into what the voices do (session.js), and the offline renderer that drives it by sample time
// (offline.js). Everything here is synchronous: where the JavaScript awaits a voice's modes (built in a worker),
// building queues the solve and settle() runs it, which is where the offline renderer waits for them too.
#pragma once
#include <atomic>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "resonant/dsp.hpp"
#include "resonant/grid.hpp"
#include "resonant/instruments.hpp"
#include "resonant/json.hpp"
#include "resonant/crew.hpp"
#include "resonant/pool.hpp"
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

/* What a voice sends where its sound is made (src/core/mixer.js's messages). A ring voice plays samples sent to it
   (a GPU voice's, or modes run beside it); the others simulate there (resonant/sim.hpp). */
struct RingSetup {
  std::string pickup;   // a grid instrument's pickup (its spec's id), or none
  std::optional<AmpKind> amp;   // a string instrument's amp, with its knobs
  AmpKnobs knobs;
  double gain = 1;
};
struct RingSamples {
  std::vector<float> s;   // at the simulation's rate fs
  double fs;
};
struct RingIdle {};
struct RingAmp {
  AmpKnobs knobs;
};
struct RingGain {
  double g;
};
using RingMsg = std::variant<RingSamples, RingIdle, RingAmp, RingGain, Clear>;
using VoiceSetup = std::variant<RingSetup, GridSetup, KickModelMsg, StringSetup>;
using VoiceMsg = std::variant<GridMsg, KickMsg, StringMsg, RingMsg>;

/**
 * Where the voices' sound is made (the JavaScript's env.audio): the mix here (Mixer), or in another thread, the
 * messages crossing as bytes (resonant/wire.hpp WireAudio). Reports and the rings running dry come back by the
 * callbacks.
 */
class Audio {
 public:
  virtual ~Audio() = default;
  /** The output rate, and the audio time (s) of the next sample out. */
  virtual double rate() const = 0;
  virtual double now() const = 0;
  /** Add, or replace in its place, a voice. */
  virtual void voice(const std::string &id, const VoiceSetup &d) = 0;
  virtual void to(const std::string &id, const VoiceMsg &m) = 0;
  virtual void mix(const std::string &id, double gain, double pan) = 0;
  virtual void drop(const std::string &id) = 0;
  virtual void master(double gain, double room) = 0;
  std::function<void(const std::string &id, const Report &r)> onReport;
  std::function<void(const std::string &id)> onUnder;
};

/**
 * The mix (src/core/mixer.js): the simulating voices, in the order they came (a voice replaced keeps its place),
 * each with a level and a constant-power pan, through the master bus (the room, a DC blocker, the gain, the
 * limiter).
 */
class Mixer : public Audio {
 public:
  Mixer(double rate, std::function<double()> now);
  double rate() const override { return rate_; }
  double now() const override { return now_(); }
  /** What the sims see: the output rate and the audio time of the next sample. */
  Host host() const { return {rate_, now_}; }
  void voice(const std::string &id, const VoiceSetup &d) override;
  void to(const std::string &id, const VoiceMsg &m) override;
  void mix(const std::string &id, double gain, double pan) override { setMix(id, gain, pan); }
  void master(double gain, double room) override {
    setGain(gain);
    setRoom(room);
  }
  void setGain(double g);
  void setRoom(double v);
  void setMix(const std::string &id, double gain, double pan) { levels_[id] = {gain, pan}; }
  /** Add (or replace, in its place) a voice's sim. */
  Source *add(const std::string &id, std::unique_ptr<Source> sim);
  Source *source(const std::string &id);
  void drop(const std::string &id) override;
  /** The next L (at most 1024) samples of the mix: left and right, valid until the next call. */
  std::pair<const float *, const float *> render(unsigned L);
  /** Times a ring voice's samples ran out mid-stream (a GPU voice fell behind: should not happen offline). */
  unsigned unders = 0;
  /** Each voice's own output, before its level and pan (the offline renderer's stems). */
  std::function<void(const std::string &id, const float *x, unsigned L)> tap;
  /**
   * How many threads simulate the voices (docs/native.md, step 6; 0: one per hardware thread). Each block they
   * render side by side, each into its own buffer; then they are mixed in their order on the calling thread, and
   * what they reported meanwhile is passed on. The grid voices the others would wait for get helpers for the block, as
   * far as there are cores for them (plan), and their batches run as parts across them (step 12, resonant/crew.hpp). The output is the same for any count. Natively only: in WebAssembly (the page's
   * modules have no threads) the voices run on the calling thread.
   */
  void threads(unsigned n);
  unsigned threads() const;
  /** Work of any kind side by side on the same threads, between blocks (one after another without them). */
  void beside(const std::vector<std::function<void()>> &jobs);
  /** The most threads one grid voice's batches run on (its own and helpers: step 12). */
  static constexpr unsigned SPLIT_MOST = 6;
  /** A voice's block that costs less (s of thread time) is not split: the wait for helpers would cost more. */
  static constexpr double SPLIT_LEAST = 50e-6;

 private:
  struct Level {
    double gain = 1, pan = 0;
  };
  /** A voice in the mix: its sim, its block, and what it reported while the voices ran (passed on after). */
  struct Entry {
    std::string id;
    std::unique_ptr<Source> src;
    std::vector<float> out;
    std::vector<Report> reports;
    unsigned unders = 0;
    double cost = 0;   // its last block's thread time (s: wall time times its parts): the costliest start first
    unsigned parts = 1;            // this block: its own thread and parts - 1 helpers (a grid voice the others would wait for)
    std::atomic<int> domain{-1};   // and the cache domain they run on (plan)
    std::atomic<bool> begun{false};    // a thread has it
    std::atomic<unsigned> asked{0};    // helpers sent to it
    std::unique_ptr<Crew> crew;    // (a grid voice's, made when it is first split)
  };
  Entry &entry(const std::string &id);
  /** How many parts each voice takes in the block to come, and on which cache domain, from what the last one cost. */
  void plan();
  double rate_;
  std::function<double()> now_;
  std::vector<std::unique_ptr<Entry>> voices_;   // (each in place: the sims' callbacks hold their entry)
  std::unique_ptr<Pool> pool_;
  bool running_ = false;   // the voices are rendering: reports and under-runs wait in their entries
  std::vector<unsigned> order_;
  // the block's work for the pool: (voice, 0) renders voice, (voice, h > 0) is its helper h
  std::map<std::string, Level> levels_;
  double gain_ = 1, send_ = 0.15;
  Bus bus_;
  std::vector<float> l_, r_, wet_;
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
  bool up = false, mute = false;
  std::string name;
};

class Session;

/** The audio clock the voices that simulate outside the mix keep ahead of (src/core/session.js tick). */
struct Clock {
  bool running = true;
  double now = 0, rate = 48000, ahead = 0;   // s, Hz, s
  unsigned maxBatch = 4096;
};

/** What the page draws of a voice (src/core/voices.js: surface, strings, engine, asleep), from its reports. */
struct View {
  std::vector<float> u, e;   // the surface: displacement and glow on the grid (NN each); fresh: new since taken
  bool fresh = false;
  std::vector<Report::String> strings;
  std::string engine;
  bool asleep = false;
  double load = 0;
  double gpuLoad = -1;   // a GPU voice: the kit's own share of its batches' audio time on the GPU (timestamps; -1 unknown)
  unsigned timings = 0;  // a GPU voice: batches timed so far (load and gpuLoad are the last's)
  unsigned modes = 0;
  unsigned detail = 0;   // kHz, where that is its measure (InstrumentDef::detail)
  std::optional<std::pair<double, double>> beater;
  double turn = 0;   // the kick's picture turns to the last stroke's angle
};

/**
 * A round drum's picture turned by angle a (its modes are drawn with the stroke on the +x axis): each inside cell
 * takes the value at its spot turned back, to the nearest 1/64 turn (src/core/voices.js turned).
 */
void turnPicture(const Grid &grid, std::vector<float> &u, std::vector<float> &e, double a);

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
  /** Whether the modes it waits for are solved (the session's cache has them). */
  virtual bool modesReady() const { return false; }
  virtual void loadModes() {}
  /** Simulate ahead of the clock (the GPU's voices; the CPU's run in the mix). */
  virtual void tick(const Clock &) {}
  /** Its last batch was as long as one may be and it still isn't as far ahead as it should: it wants another. */
  virtual bool behind() const { return false; }
  /** A report from its sim (CPU voices): what the page draws. */
  virtual void onReport(const Report &r);
  bool insideAt(std::array<double, 2> u) const;
  virtual void drop();
  const Grid &grid() const { return grid_; }
  std::array<double, 2> mic() const { return mic_; }
  double fs() const { return fs_; }
  /** For the page's readouts: steps a sample, the parameters, the largest grid it may take, the kick's model, the
   * string played last (-1: none). */
  unsigned steps() const { return K_; }
  virtual std::vector<double> controlParams() const { return {}; }
  virtual unsigned maxGrid() const { return grid_.G; }
  virtual std::shared_ptr<const KickModel> drumModel() const { return nullptr; }
  virtual int lastString() const { return -1; }
  /** A gesture sent ahead of its time (now: the audio time), kept until it is due. A rebuild starts a new
   * simulation, which would lose it: the session plays the ones not yet due again on the rebuilt voice. */
  void keepAhead(const Gesture &e, double now);
  /** The gestures kept that are not due yet, in their order; the voice keeps none after. */
  std::vector<Gesture> takeAhead(double now);
  View view;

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
  Audio &audio();
  double rand();
  /** The piece this voice plays. */
  std::string pieceOf() const;

  Session &session_;
  std::shared_ptr<Settings> ui_;
  Grid grid_;
  std::array<double, 2> mic_{0, 0};
  double fs_ = 48000;
  unsigned K_ = 1;
  std::optional<double> pedal_;
  std::optional<bool> foot_;
  std::vector<Gesture> ahead_;   // gestures with a time, kept until it has passed (keepAhead)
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

/** What any piece's settings may name beside its instrument's controls (Session::set reads them; checkSettings,
 * resonant/score.hpp, checks names against them). */
inline constexpr std::array<const char *, 4> ANY_PIECE_SETTINGS{"backend", "mic", "gridSize", "simRate"};
/** What a set event may name besides: the master's. */
inline constexpr std::array<const char *, 2> MASTER_SETTINGS{"vol", "room"};

/**
 * The session (src/core/session.js): the kit's pieces, each one's settings (over the shared ones) and voice. Voices
 * run on the CPU (the GPU's are module 10).
 */
class Session {
 public:
  Session(Audio &audio, std::uint32_t seed = 1, GpuHost *gpu = nullptr);
  /** Drops every voice (a GPU voice gives its place in the kit up). */
  ~Session();
  Audio &audio() { return audio_; }
  GpuHost *gpu() { return gpu_; }
  Settings &shared() { return *shared_; }
  /** A piece's settings: its instrument's control defaults, the piece's preset, over the shared ones. */
  Settings &settingsFor(const std::string &piece);
  std::array<double, 2> &micOf(const std::string &piece);
  /** Not live (an offline render): the CPU takes the instruments' fine grids (Spec::fine) unless a piece chose its own. */
  bool fine = false;
  /** A piece's grid size on the CPU, if it chose one (settings' gridSize). */
  std::optional<unsigned> &gridSizeOf(const std::string &piece, bool gpu = false) { return (gpu ? gpuGridSize_ : gridSize_)[piece]; }
  /**
   * (Re)build a piece's voice: nullptr if it could not be built. backend: where it runs (cpu, gpu), as the page's
   * Auto places it; none: as its settings say (the offline renderer's placing: the GPU only when asked for).
   */
  Voice *build(const std::string &piece, std::optional<std::string> backend = std::nullopt);
  /** What the pieces' two-head drums take longest over, kept for build() (drumMade): one job each, from any thread. */
  std::vector<std::function<void()>> drumsAhead(const std::vector<std::string> &pieces);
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
  /** The same, the settings stored only: the page applies a control's change as the control says. */
  void put(const std::string &piece, const Json &values);
  /** The GPU's voices, once the GPU has opened (the page opens it after the session starts). */
  void setGpu(GpuHost *gpu) { gpu_ = gpu; }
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
  /**
   * Modes solved elsewhere (the page's modes worker): from now on a voice that needs modes not cached asks for them
   * (by key, once), and they are loaded when provide() brings them, as the JavaScript's solver does.
   */
  using ModesRequest = std::function<void(const std::string &key, const Spec &spec, const Grid &grid, const std::string &shape)>;
  void solveElsewhere(ModesRequest request);
  void provide(const std::string &key, Solved s);
  /** A voice's modes are wanted: asked for, if they are solved elsewhere and not yet cached or asked for. */
  void need(const Spec &spec, const Grid &grid, const std::string &shape);
  /** A report from a voice's sim, by the voice's id. */
  void onReport(const std::string &id, const Report &r);
  Voice *voiceById(const std::string &id);

 private:
  void set(const std::string &piece, const Json &values, std::optional<double> at, bool act);
  Audio &audio_;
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
  ModesRequest request_;
  std::vector<std::string> asked_;
};

/** The key modes are cached under: the instrument and the grid's size (not its shape), as src/modal/solver.js. */
std::string solveKey(const Spec &spec, const Grid &grid);
/** Solve a grid's modes: its operators probed, the modes up to the instrument's bound, the stress modes. */
Session::Solved solveFor(const Spec &spec, const Grid &grid);

/**
 * The offline renderer (src/core/offline.js): a session driven by sample time. Events reach the voices with their
 * times a little before their chunk; the mix renders a block at a time. The same score and seed give the same
 * samples.
 */
/**
 * The mix behind the wire (resonant/wire.hpp): every message to it, and every report and dropout from it, encoded to
 * bytes and decoded again, as between the page and the audio thread. The same mix to the bit (a test of the wire).
 */
std::unique_ptr<Audio> loopback(Mixer &mixer);

class Offline {
 public:
  /** wire: the session's messages cross the wire to the mix (loopback). */
  explicit Offline(double rate = 48000, std::uint32_t seed = 1, GpuHost *gpu = nullptr, bool wire = false);
  ~Offline();
  /** A piece's picture at a time (observe): what the page draws of its voice then. */
  struct Snapshot {
    double t;            // the time asked for (s); taken at the end of the block it falls in
    std::string piece;
    unsigned G = 0;      // the grid's cells across (u, e: G * G, row by row), 0 without a grid
    View view;           // the voice's latest picture: sims report one every VIS_BLOCKS blocks
    std::string backend;
  };
  /** A piece's sim's own state at a time (inspect). */
  struct Inspected {
    std::string piece;
    Inspection state;
  };
  struct Result {
    std::vector<float> left, right;
    std::map<std::string, std::vector<float>> stems;
    double rate;
    unsigned unders = 0;
    std::vector<Snapshot> snapshots;   // in time order, then the pieces' order
    std::vector<Inspected> inspections;   // in time order, then the pieces' order
  };
  /**
   * Before render or open: the times (s) to take pieces' own states at (resonant/sim.hpp Inspection: every cell,
   * the modes' amplitudes, at the sample a stroke at that time would start on), of these pieces (empty: every
   * piece). The CPU's voices only. Taken on copies: the sound is the same as without.
   */
  void inspect(std::vector<double> times, std::vector<std::string> pieces = {});
  /**
   * Before render or start: the times (s) to take pieces' pictures at (pieces: which; empty: every piece). For
   * this render only.
   */
  void observe(std::vector<double> times, std::vector<std::string> pieces = {});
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

  /**
   * Stepping (docs/native.md, step 10): open() starts the score with no end (its seconds and tail are ignored);
   * step() renders the next samples (whole blocks of 128) and gives them back; add() puts in an event on the way.
   * An event at or past horizon() plays as it would have in the score from the start, so stepping gives the
   * bytes a whole render of the same events gives (on the CPU). One before the horizon goes to its voice at once,
   * with its time; one before now() is refused. Observations (observe()) are taken as the render passes them.
   */
  void open(const Json &score, bool stems = false);
  Result step(std::size_t samples);
  void add(Json event);
  double now() const { return double(n_) / rate_; }
  /** The time from which an event added now plays as if it had been in the score: past what was handed out. */
  double horizon() const;
  /** A piece's picture now (what observe takes): nullopt if it has no voice. */
  std::optional<Snapshot> look(const std::string &piece);
  /** While stepping: more times (not before now) to take pictures at, of these pieces (empty: every piece). */
  void observeMore(std::vector<double> times, std::vector<std::string> pieces = {});
  /** While stepping: more states to take (inspect). At the sample asked for if at or past horizon(); before it,
   * the sim may have passed it already (Inspection::taken says when it was taken). */
  void inspectMore(std::vector<double> times, std::vector<std::string> pieces = {});
  bool stepping() const;

  Session &session() { return session_; }
  /** How many threads simulate the voices (Mixer::threads; 0: one per hardware thread). Any count, the same output. */
  void threads(unsigned n) { mixer_.threads(n); }
  unsigned threads() const { return mixer_.threads(); }

 private:
  void apply(const Json &e);
  void snap(bool end = false);
  void sendInspections(double before);
  void collectInspections();
  std::vector<std::pair<double, std::vector<std::string>>> inspectTimes_;
  Clock clock() const;
  std::vector<double> watchTimes_;
  std::vector<std::string> watchPieces_;
  struct Run;
  std::unique_ptr<Run> run_;
  GpuHost *gpu_;
  double rate_;
  std::uint64_t n_ = 0;
  Mixer mixer_;
  std::unique_ptr<Audio> wire_;
  Session session_;
};

/** A gesture event of a score (its fields as Gesture's; at: its t). */
Gesture gestureOf(const Json &e, std::optional<double> at);

}  // namespace resonant
