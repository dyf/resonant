// The offline renderer: a session driven by sample time (resonant/session.hpp Offline).
#include "resonant/floatmode.hpp"
#include "resonant/session.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>

#include "resonant/physics.hpp"

namespace resonant {

namespace {
constexpr unsigned BLOCK = 128;           // samples the mixer renders at a time, as the worklet does
constexpr unsigned CHUNK = 8 * BLOCK;     // samples between event deliveries
constexpr unsigned MARGIN = 256;
constexpr unsigned LEAD = 2 * MARGIN;     // events go to the voices this many samples before their chunk
constexpr unsigned PASSES = 16;           // GPU ticks a chunk at most (each after the last's batches are delivered)
}  // namespace

Offline::Offline(double rate, std::uint32_t seed, GpuHost *gpu, bool wire)
    : gpu_(gpu),
      rate_(rate),
      mixer_(rate, [this] { return double(n_) / rate_; }),
      wire_(wire ? loopback(mixer_) : nullptr),
      session_(wire_ ? *wire_ : static_cast<Audio &>(mixer_), seed, gpu) {
  session_.fine = true;
}
Offline::~Offline() = default;

struct Offline::Run {
  Json score;                  // kept: events points into it
  std::deque<Json> added;      // events put in while stepping
  std::vector<const Json *> events;
  std::vector<std::string> pieces;
  std::size_t total = 0, next = 0;
  std::size_t chunkEnd = 0;    // where the chunk advance() last handed out events for ends
  std::size_t base = 0;        // the output's first sample (a step's: where it began)
  bool open = false;           // stepping: no end
  unsigned pass = 0;   // GPU ticks this chunk, less one
  Result out;
  std::vector<double> watch;   // observe's times (s), sorted, and the next to take
  std::size_t watched = 0;
  std::vector<std::string> watchPieces;
  struct Wanted {
    double t;
    std::string piece;
  };
  std::vector<Wanted> inspect;        // inspect's, not yet sent to their sims (in time order)
  std::vector<std::string> inspecting;   // the pieces whose sims have some
};

void Offline::observe(std::vector<double> times, std::vector<std::string> pieces) {
  for (double t : times)
    if (!(t >= 0)) throw std::invalid_argument("observe: a time is a number of seconds, 0 or more");
  std::sort(times.begin(), times.end());
  watchTimes_ = std::move(times);
  watchPieces_ = std::move(pieces);
}

void Offline::inspect(std::vector<double> times, std::vector<std::string> pieces) {
  for (double t : times)
    if (!(t >= 0)) throw std::invalid_argument("inspect: a time is a number of seconds, 0 or more");
  for (double t : times) inspectTimes_.emplace_back(t, pieces);
}

// the states wanted before `before` (s) to their pieces' sims (a chunk ahead: a sim works at most a few blocks ahead)
void Offline::sendInspections(double before) {
  Run &R = *run_;
  while (!R.inspect.empty() && R.inspect.front().t < before) {
    const Run::Wanted w = R.inspect.front();
    R.inspect.erase(R.inspect.begin());
    Voice *v = session_.voice(w.piece);
    if (!v) continue;
    auto *sim = dynamic_cast<Sim *>(mixer_.source(v->id));
    if (!sim) continue;   // on the GPU now (rebuilt there): none to take
    sim->inspect(w.t);
    if (std::find(R.inspecting.begin(), R.inspecting.end(), w.piece) == R.inspecting.end()) R.inspecting.push_back(w.piece);
  }
}

void Offline::collectInspections() {
  Run &R = *run_;
  for (const std::string &p : R.inspecting) {
    Voice *v = session_.voice(p);
    auto *sim = v ? dynamic_cast<Sim *>(mixer_.source(v->id)) : nullptr;
    if (!sim) continue;
    for (Inspection &s : sim->taken()) R.out.inspections.push_back({p, std::move(s)});
  }
}

void Offline::inspectMore(std::vector<double> times, std::vector<std::string> pieces) {
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  Run &R = *run_;
  for (const std::string &p : pieces)
    if (std::find(R.pieces.begin(), R.pieces.end(), p) == R.pieces.end()) throw std::invalid_argument("inspect: " + p + " is not in the score");
  for (double t : times)
    if (!(t >= now())) throw std::invalid_argument("inspect: a time is now or later");
  for (const std::string &p : pieces.empty() ? R.pieces : pieces) {
    Voice *v = session_.voice(p);
    if (!v || !dynamic_cast<Sim *>(mixer_.source(v->id)))
      throw std::invalid_argument("inspect: " + p + " is not simulating on the CPU here (its own state is the CPU's voices')");
    for (double t : times) R.inspect.push_back({t, p});
  }
  std::stable_sort(R.inspect.begin(), R.inspect.end(), [](const Run::Wanted &a, const Run::Wanted &b) { return a.t < b.t; });
  sendInspections(double(std::max(R.chunkEnd, std::size_t(n_)) + CHUNK + LEAD) / rate_);
}

// the pictures due by the end of the block just mixed (a time in a block: taken at its end), or all left (end)
void Offline::snap(bool end) {
  Run &R = *run_;
  while (R.watched < R.watch.size() && (end || R.watch[R.watched] * rate_ < double(n_))) {
    const double t = R.watch[R.watched++];
    for (const std::string &p : R.watchPieces.empty() ? R.pieces : R.watchPieces) {
      Voice *v = session_.voice(p);
      if (!v) continue;
      R.out.snapshots.push_back({t, p, v->grid().NN ? v->grid().G : 0u, v->view, v->backend});
    }
  }
}

Gesture gestureOf(const Json &e, std::optional<double> at) {
  Gesture g;
  g.gesture = e.str("gesture").value_or("");
  g.at = at;
  if (const Json *u = e.get("u"); u && u->isArray()) g.u = {u->array().at(0).number(), u->array().at(1).number()};
  g.vel = e.num("vel");
  g.buzz = e.truthy("buzz");
  g.on = e.truthy("on");   // as the JavaScript reads it: a note or press without `on` is an off
  g.rub = e.num("rub").value_or(0);
  g.value = e.num("value").value_or(NAN);
  g.fast = e.truthy("fast");
  g.follow = e.truthy("follow");
  g.down = e.truthy("down");
  if (auto p = e.num("pitch")) g.pitch = int(*p);
  if (auto s = e.num("s")) g.s = int(*s);
  if (auto f = e.num("fret")) g.fret = int(*f);
  if (auto f = e.num("from")) g.from = int(*f);
  g.slide = e.truthy("slide");
  g.semis = e.num("semis").value_or(0);
  g.vib = e.num("vib").value_or(0);
  if (const Json *fr = e.get("frets"); fr && fr->isArray())
    for (const Json &f : fr->array()) g.frets.push_back(f.isNumber() ? std::optional<int>(int(f.number())) : std::nullopt);
  g.up = e.truthy("up");
  g.mute = e.truthy("mute");
  g.name = e.str("name").value_or("");
  g.which = e.str("which").value_or("");
  return g;
}

void Offline::apply(const Json &e) {
  const std::string piece = e.str("piece").value_or("");
  const std::optional<double> at = e.num("t");
  if (const Json *set = e.get("set")) return session_.set(piece, *set, at);
  const auto off = [&](std::array<double, 2> u) {   // nothing would sound: the spot misses the instrument (as it is shaped now)
    char why[160];
    std::snprintf(why, sizeof why, "the %s at %g s lands off the %s: [%g, %g] (the centre is [0, 0], the rim 1 from it)",
                  e.str("gesture").value_or("").c_str(), at.value_or(0), piece.c_str(), u[0], u[1]);
    throw std::invalid_argument(why);
  };
  if (e.str("gesture") == "strike" && !e.get("u")) {
    std::optional<std::array<double, 2>> where;
    if (const Json *w = e.get("where"); w && w->isArray()) where = std::array<double, 2>{w->array().at(0).number(), w->array().at(1).number()};
    if (!session_.play(piece, e.num("vel").value_or(1), at, where, e.truthy("buzz")) && where) off(*where);
    return;
  }
  Gesture g = gestureOf(e, at);
  if (g.gesture == "strike" && !g.vel) g.vel = 1;   // as without u
  // an exact spot may be a little over the edge (a stick still catches it), but not off the instrument
  if (g.gesture == "strike" || (g.gesture == "press" && g.on)) {
    const Voice *v = session_.voice(piece);
    if (v && !v->busy && !v->insideAt(g.u) && !v->insideAt({0.95 * g.u[0], 0.95 * g.u[1]})) off(g.u);
  }
  session_.perform(piece, g);
}

Offline::Result Offline::render(const Json &score, bool stems) {
  const FloatMode mode;
  start(score, stems);
  while (advance()) {
    while (gpu_ && gpu_->reading()) {
      if (!gpu_->settle()) throw std::runtime_error("the GPU did not finish a batch");
      if (!again()) break;
    }
    mix();
  }
  return finish();
}

void Offline::start(const Json &scoreIn, bool stems) {
  const FloatMode mode;
  Session &s = session_;
  run_ = std::make_unique<Run>();
  Run &R = *run_;
  R.score = scoreIn;
  const Json &score = R.score;
  if (auto b = score.str("backend")) s.shared().set("backend", *b);
  if (const Json *m = score.get("master"))
    if (auto v = m->num("volume")) s.shared().set("vol", *v);
  const Json *room = score.get("room");
  s.room(room && room->isObject() ? std::optional(roomOf(*room)) : std::nullopt);
  // events in time order (a stable sort: ties keep the score's order)
  std::vector<const Json *> events;
  if (const Json *ev = score.get("events"))
    for (const Json &e : ev->array()) events.push_back(&e);
  std::stable_sort(events.begin(), events.end(), [](const Json *a, const Json *b) { return a->num("t").value_or(0) < b->num("t").value_or(0); });
  std::vector<std::string> pieces;
  const auto addPiece = [&](const std::string &p) {
    if (std::find(pieces.begin(), pieces.end(), p) == pieces.end()) pieces.push_back(p);
  };
  const Json *kit = score.get("kit");
  if (kit)
    for (const auto &[p, v] : kit->object()) addPiece(p);
  for (const Json *e : events) addPiece(e->str("piece").value_or(""));
  for (const std::string &p : pieces)
    if (!piece(p)) throw std::invalid_argument("no piece " + p + " in the kit");
  for (const std::string &p : pieces) {
    Settings &st = s.settingsFor(p);
    if (const Json *k = kit ? kit->get(p) : nullptr)
      for (const auto &[key, v] : k->object()) {
        if (key == "mic") s.micOf(p) = {v.array().at(0).number(), v.array().at(1).number()};
        else if (key == "gridSize") {
          s.gridSizeOf(p) = v.num("cpu") ? std::optional<unsigned>(unsigned(*v.num("cpu"))) : std::nullopt;
          s.gridSizeOf(p, true) = v.num("gpu") ? std::optional<unsigned>(unsigned(*v.num("gpu"))) : std::nullopt;
        }
        else if (key == "physics") putPhysics(*instrument(piece(p)->inst), st, v);
        else st.set(key, valueOf(v));
      }
  }
  if (mixer_.threads() > 1) mixer_.beside(s.drumsAhead(pieces));
  for (const std::string &p : pieces)
    if (!s.build(p)) throw std::runtime_error(p + ": could not build its voice");
  s.postMaster();
  const double last = events.empty() ? 0 : events.back()->num("t").value_or(0);
  const auto seconds = score.num("seconds");
  const double length = seconds ? *seconds : last + score.num("tail").value_or(2);
  if (!(length >= 0 && length <= 2 * 86400.0)) throw std::invalid_argument("the score is too long: " + std::to_string(length) + " s");
  const std::size_t total = std::size_t(std::ceil(length * rate_));
  R.total = total;
  R.events = std::move(events);
  R.pieces = pieces;
  for (const std::string &p : watchPieces_)
    if (std::find(pieces.begin(), pieces.end(), p) == pieces.end()) throw std::invalid_argument("observe: " + p + " is not in the score");
  R.watch = std::exchange(watchTimes_, {});
  R.watchPieces = std::exchange(watchPieces_, {});
  for (auto &[t, which] : std::exchange(inspectTimes_, {}))
    for (const std::string &p : which.empty() ? pieces : which) {
      if (std::find(pieces.begin(), pieces.end(), p) == pieces.end()) throw std::invalid_argument("inspect: " + p + " is not in the score");
      Voice *v = s.voice(p);
      if (!v || !dynamic_cast<Sim *>(mixer_.source(v->id)))
        throw std::invalid_argument("inspect: " + p + " is not simulating on the CPU here (its own state is the CPU's voices')");
      R.inspect.push_back({t, p});
    }
  std::stable_sort(R.inspect.begin(), R.inspect.end(), [](const Run::Wanted &a, const Run::Wanted &b) { return a.t < b.t; });
  R.out = Result{std::vector<float>(total), std::vector<float>(total), {}, rate_, 0, {}, {}};
  Result &out = R.out;
  R.base = n_;
  if (stems) {
    for (const std::string &p : pieces) out.stems[p].assign(total, 0.0f);
    // each voice's samples into its piece's stem, where the output's block is (n_, from the output's start)
    mixer_.tap = [this, &s, &R](const std::string &id, const float *x, unsigned L) {
      for (const std::string &p : s.pieces())
        if (Voice *v = s.voice(p); v && v->id == id) {
          auto it = R.out.stems.find(p);
          const std::size_t at = n_ - R.base;
          if (it == R.out.stems.end() || at >= it->second.size()) return;
          const std::size_t m = std::min<std::size_t>(L, it->second.size() - at);
          std::copy_n(x, m, it->second.begin() + std::ptrdiff_t(at));
          return;
        }
    };
  }
}

bool Offline::advance() {
  const FloatMode mode;
  Run &R = *run_;
  if (n_ >= R.total) return false;
  // the events due by the end of this chunk (and a little beyond), with their times; then every GPU voice's batch
  R.chunkEnd = n_ + CHUNK;
  sendInspections(double(n_ + 2 * CHUNK + LEAD) / rate_);   // a chunk ahead of the sims
  while (R.next < R.events.size() && R.events[R.next]->num("t").value_or(0) * rate_ < double(n_ + CHUNK + LEAD)) apply(*R.events[R.next++]);
  R.pass = 0;
  if (gpu_) session_.tick(clock());
  return true;
}

void Offline::open(const Json &score, bool stems) {
  const FloatMode mode;
  start(score, stems);
  Run &R = *run_;
  R.open = true;
  R.total = std::numeric_limits<std::size_t>::max();
  R.out.left.clear();
  R.out.right.clear();
  for (auto &[p, x] : R.out.stems) x.clear();
}

bool Offline::stepping() const { return run_ && run_->open; }

double Offline::horizon() const {
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  // past the chunk handed out (its events were due before its end and a lead beyond)
  return double(std::max<std::size_t>(run_->chunkEnd, n_) + LEAD) / rate_;
}

Offline::Result Offline::step(std::size_t samples) {
  const FloatMode mode;
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  Run &R = *run_;
  const std::size_t L = (samples + BLOCK - 1) / BLOCK * BLOCK;
  R.base = n_;
  R.out.left.assign(L, 0.0f);
  R.out.right.assign(L, 0.0f);
  for (auto &[p, x] : R.out.stems) x.assign(L, 0.0f);
  const std::size_t end = n_ + L;
  while (n_ < end) {
    if (n_ >= R.chunkEnd) {   // a chunk starts: its events, the GPU's batches (as render)
      advance();
      while (gpu_ && gpu_->reading()) {
        if (!gpu_->settle()) throw std::runtime_error("the GPU did not finish a batch");
        if (!again()) break;
      }
    }
    if (gpu_ && !gpu_->errors().empty()) throw std::runtime_error("the engine failed: " + gpu_->errors().front());
    const std::size_t stop = std::min(end, R.chunkEnd);
    while (n_ < stop) {
      const auto [l, r] = mixer_.render(BLOCK);
      std::copy_n(l, BLOCK, R.out.left.begin() + std::ptrdiff_t(n_ - R.base));
      std::copy_n(r, BLOCK, R.out.right.begin() + std::ptrdiff_t(n_ - R.base));
      n_ += BLOCK;
      snap();
      collectInspections();
    }
  }
  const auto order = [&](const std::string &p) { return std::find(R.pieces.begin(), R.pieces.end(), p) - R.pieces.begin(); };
  std::stable_sort(R.out.inspections.begin(), R.out.inspections.end(), [&](const Inspected &a, const Inspected &b) {
    return a.state.t != b.state.t ? a.state.t < b.state.t : order(a.piece) < order(b.piece);
  });
  Result out = R.out;   // the step's samples, the pictures and states it passed; the stems' buffers stay
  R.out.snapshots.clear();
  R.out.inspections.clear();
  out.unders = mixer_.unders;
  return out;
}

void Offline::add(Json e) {
  const FloatMode mode;
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  Run &R = *run_;
  const std::string piece = e.str("piece").value_or("");
  if (std::find(R.pieces.begin(), R.pieces.end(), piece) == R.pieces.end())
    throw std::invalid_argument("no piece " + piece + " in this render (pieces come from the score it opened with)");
  const double t = e.num("t").value_or(now());
  if (t < now()) throw std::invalid_argument("an event at " + std::to_string(t) + " s is in the past (now " + std::to_string(now()) + " s)");
  if (!e.num("t")) {   // no time: now
    Json::Object o = e.object();
    o.emplace_back("t", t);
    e = Json(std::move(o));
  }
  R.added.push_back(std::move(e));
  const Json *p = &R.added.back();
  // handed out already for its chunk: to its voice now, with its time; else in its place among those to come
  if (t * rate_ < double(R.chunkEnd + LEAD)) return apply(*p);
  const auto at = std::upper_bound(R.events.begin() + std::ptrdiff_t(R.next), R.events.end(), t,
                                   [](double x, const Json *ev) { return x < ev->num("t").value_or(0); });
  R.events.insert(at, p);
}

void Offline::observeMore(std::vector<double> times, std::vector<std::string> pieces) {
  if (!stepping()) throw std::logic_error("not stepping: open() first");
  Run &R = *run_;
  for (const std::string &p : pieces)
    if (std::find(R.pieces.begin(), R.pieces.end(), p) == R.pieces.end()) throw std::invalid_argument("observe: " + p + " is not in the score");
  for (double t : times)
    if (!(t >= now())) throw std::invalid_argument("observe: a time is now or later");
  if (R.watched < R.watch.size() && R.watchPieces != pieces)
    throw std::invalid_argument("observe: other pieces while earlier times are still to come");
  R.watchPieces = std::move(pieces);
  R.watch.insert(R.watch.end(), times.begin(), times.end());
  std::sort(R.watch.begin() + std::ptrdiff_t(R.watched), R.watch.end());
}

std::optional<Offline::Snapshot> Offline::look(const std::string &piece) {
  Voice *v = session_.voice(piece);
  if (!v) return std::nullopt;
  return Snapshot{now(), piece, v->grid().NN ? v->grid().G : 0u, v->view, v->backend};
}

Clock Offline::clock() const { return {true, double(n_) / rate_, rate_, (CHUNK + MARGIN) / rate_, 4096}; }

bool Offline::again() {
  const FloatMode mode;
  // a batch cut short (at an event that must wait for the next) leaves its voice behind: tick again (a voice as
  // far ahead as it wants sends nothing)
  Run &R = *run_;
  if (!gpu_ || ++R.pass >= PASSES) return false;
  session_.tick(clock());
  return true;
}

void Offline::mix() {
  const FloatMode mode;
  Run &R = *run_;
  if (gpu_ && !gpu_->errors().empty()) throw std::runtime_error("the engine failed: " + gpu_->errors().front());
  const std::size_t end = std::min<std::size_t>(R.total, n_ + CHUNK);
  while (n_ < end) {
    const auto [l, r] = mixer_.render(BLOCK);
    const std::size_t m = std::min<std::size_t>(BLOCK, R.total - n_);
    std::copy_n(l, m, R.out.left.begin() + std::ptrdiff_t(n_));
    std::copy_n(r, m, R.out.right.begin() + std::ptrdiff_t(n_));
    n_ += BLOCK;
    snap();
    collectInspections();
  }
}

Offline::Result Offline::finish() {
  const FloatMode mode;
  snap(true);   // times at or past the end: the pictures as the render ends
  collectInspections();
  {   // in time order, then the pieces' order
    Run &R = *run_;
    const auto order = [&](const std::string &p) { return std::find(R.pieces.begin(), R.pieces.end(), p) - R.pieces.begin(); };
    std::stable_sort(R.out.inspections.begin(), R.out.inspections.end(), [&](const Inspected &a, const Inspected &b) {
      return a.state.t != b.state.t ? a.state.t < b.state.t : order(a.piece) < order(b.piece);
    });
  }
  mixer_.tap = nullptr;
  Result out = std::move(run_->out);
  out.unders = mixer_.unders;
  run_.reset();
  return out;
}

}  // namespace resonant
