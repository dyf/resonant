#include "resonant/wire.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace resonant {

namespace {

/* One description of each message's fields serves both ways: an archive writes them (W) or reads them back. Numbers
   go as their bytes (little-endian on every target: x86, ARM, WebAssembly), arrays of numbers as one copy. */
template <bool W>
class Ar {
 public:
  Bytes out;
  std::span<const std::uint8_t> in;
  std::size_t at = 0;

  template <class... T>
  void operator()(T &...x) {
    (field(x), ...);
  }

  template <class T>
  void field(T &x) {
    if constexpr (std::is_arithmetic_v<T> || std::is_enum_v<T>) raw(&x, sizeof x);
    else io(*this, x);
  }
  void field(std::string &s) {
    std::uint32_t n = std::uint32_t(s.size());
    field(n);
    if constexpr (!W) s.assign(reinterpret_cast<const char *>(take(n)), n);
    else raw(s.data(), n);
  }
  template <class T>
  void field(std::vector<T> &v) {
    std::uint32_t n = std::uint32_t(v.size());
    field(n);
    if constexpr (!W) v.resize(n);
    if constexpr (std::is_arithmetic_v<T>) raw(v.data(), std::size_t(n) * sizeof(T));
    else
      for (T &x : v) field(x);
  }
  template <class T, std::size_t N>
  void field(std::array<T, N> &a) {
    for (T &x : a) field(x);
  }
  template <class A, class B>
  void field(std::pair<A, B> &p) {
    field(p.first);
    field(p.second);
  }
  template <class T>
  void field(std::optional<T> &o) {
    bool has = o.has_value();
    field(has);
    if constexpr (!W) {
      if (has) o.emplace();
      else o.reset();
    }
    if (has) field(*o);
  }
  template <class T>
  void field(std::shared_ptr<const T> &p) {
    bool has = bool(p);
    field(has);
    if (!has) {
      if constexpr (!W) p.reset();
      return;
    }
    if constexpr (W) {
      field(const_cast<T &>(*p));
    } else {
      auto made = std::make_shared<T>();   // in place: a KickModel (its caches' lock) cannot move
      field(*made);
      p = std::move(made);
    }
  }
  template <class K, class V>
  void field(std::map<K, V> &m) {
    std::uint32_t n = std::uint32_t(m.size());
    field(n);
    if constexpr (W) {
      for (auto &[k, v] : m) {
        K key = k;
        field(key);
        field(v);
      }
    } else {
      m.clear();
      for (std::uint32_t i = 0; i < n; i++) {
        K key{};
        field(key);
        field(m[key]);
      }
    }
  }
  template <class... T>
  void field(std::variant<T...> &v) {
    std::uint8_t i = std::uint8_t(v.index());
    field(i);
    if constexpr (W) {
      std::visit([&](auto &x) { this->field(x); }, v);
    } else {
      if (i >= sizeof...(T)) throw std::runtime_error("wire: no such message");
      pick<0>(v, i);
    }
  }

 private:
  template <std::size_t I, class V>
  void pick(V &v, std::size_t i) {
    if constexpr (I < std::variant_size_v<V>) {
      if (i == I) field(v.template emplace<I>());
      else pick<I + 1>(v, i);
    }
  }
  const std::uint8_t *take(std::size_t n) {
    if (at + n > in.size()) throw std::runtime_error("wire: message cut short");
    const std::uint8_t *p = in.data() + at;
    at += n;
    return p;
  }
  void raw(void *p, std::size_t n) {
    if (!n) return;
    if constexpr (W) {
      const auto *b = static_cast<const std::uint8_t *>(p);
      out.insert(out.end(), b, b + n);
    } else {
      std::memcpy(p, take(n), n);
    }
  }
};

/* the fields of each message, in order */
template <class A> void io(A &, Clear &) {}
template <class A> void io(A &a, Hit &x) { a(x.x, x.y, x.w, x.amp, x.durS, x.startS); }
template <class A> void io(A &a, Csr &x) { a(x.n, x.ptr, x.col, x.val); }
template <class A> void io(A &a, Modes &x) { a(x.count, x.NI, x.lambda, x.ell, x.phi, x.symmetry); }
template <class A> void io(A &a, StressModes &x) { a(x.kind, x.na, x.NI, x.psi); }
template <class A> void io(A &a, GridSetup &x) {
  a(x.inst, x.fs, x.G, x.R, x.shape, x.K, x.frad, x.mk, x.actZ, x.actV, x.actT, x.actW, x.cfg);
}
template <class A> void io(A &a, GridModes &x) { a(x.cfg, x.modes, x.ops, x.airy); }
template <class A> void io(A &a, GridParams &x) { a(x.K, x.P); }
template <class A> void io(A &a, GridHit &x) { a(x.h, x.at); }
template <class A> void io(A &a, GridFinger &x) { a(x.on, x.pos[0], x.pos[1], x.rub); }
template <class A> void io(A &a, GridMic &x) { a(x.mk); }
template <class A> void io(A &a, GridAct &x) { a(x.z, x.v, x.T, x.w); }

template <class A> void io(A &a, KickParams &x) {
  a(x.a, x.L, x.sigB, x.sigR, x.HB, x.HR, x.E, x.nu, x.fB, x.fR, x.portR, x.portX, x.fmaxB, x.fmaxR, x.fmaxCav, x.beatX,
    x.beatRad, x.t60, x.hfDb, x.cavQ, x.portQ, x.strikeAt, x.keep, x.maxModes, x.beaterMass, x.mic, x.topMic,
    x.frontDist);
}
template <class A> void io(A &a, HeadMode &x) { a(x.head, x.m, x.j, x.w, x.norm, x.Jm1, x.kin, x.reach, x.lam, x.vol); }
template <class A> void io(A &a, AirMode &x) { a(x.m, x.s, x.p, x.w, x.Js, x.sk); }
template <class A> void io(A &a, KickModel &x) {
  a(x.P, x.fs, x.h, x.M, x.Mb, x.Mr, x.port, x.NC);
  a(x.A1, x.A2, x.K1, x.K2, x.UD, x.UDH, x.LAM, x.KIN, x.VOL, x.W, x.TOP0, x.TOP);
  a(x.CW, x.B1, x.B2, x.CUDH, x.OUT, x.rowPtr, x.col, x.val, x.betaB, x.betaR);
  a(x.room.Mm, x.room.Rm, x.room.Mf, x.room.Rf, x.room.Cf, x.beaterMass, x.front.delay, x.front.gain);
  a(x.ids, x.kept, x.cav);
}
template <class A> void io(A &a, KickDisplay &x) { a(x.idx, x.basis); }
template <class A> void io(A &a, KickShow &x) { a(x.display, x.ix, x.scale, x.NN); }
template <class A> void io(A &a, Beater &x) { a(x.K, x.p, x.lam); }
template <class A> void io(A &a, Outside &x) { a(x.front, x.top); }
template <class A> void io(A &a, KickModelMsg &x) { a(x.model, x.beater, x.gain, x.display); }
template <class A> void io(A &a, KickStroke &x) { a(x.v, x.hold, x.kin, x.top, x.at); }
template <class A> void io(A &, KickRelease &) {}
template <class A> void io(A &a, KickBeater &x) { a(x.beater); }
template <class A> void io(A &a, KickMic &x) { a(x.mic, x.gain, x.outside); }

template <class A> void io(A &a, TableOpts &x) { a(x.age, x.pickup, x.action, x.relief); }
template <class A> void io(A &a, AmpKnobs &x) { a(x.tone, x.drive, x.mid, x.inGain); }
template <class A> void io(A &a, Pluck &x) { a(x.x, x.width, x.angle, x.force, x.time); }
template <class A> void io(A &a, StringSetup &x) { a(x.inst, x.fs, x.tables, x.gain, x.ampKind, x.amp); }
template <class A> void io(A &a, StringNote &x) { a(x.s, x.fret, x.how, x.hold, x.at, x.later); }
template <class A> void io(A &a, StringOff &x) { a(x.s, x.damp, x.at, x.later); }
template <class A> void io(A &a, StringTablesMsg &x) { a(x.tables, x.at, x.later); }
template <class A> void io(A &a, StringBendMsg &x) { a(x.s, x.semis, x.vib, x.at, x.later); }
template <class A> void io(A &a, StringAmpMsg &x) { a(x.amp); }

template <class A> void io(A &a, RingSetup &x) { a(x.pickup, x.amp, x.knobs, x.gain); }
template <class A> void io(A &a, RingSamples &x) { a(x.s, x.fs); }
template <class A> void io(A &, RingIdle &) {}
template <class A> void io(A &a, RingAmp &x) { a(x.knobs); }
template <class A> void io(A &a, RingGain &x) { a(x.g); }

template <class A> void io(A &a, MixVoice &x) { a(x.id, x.d); }
template <class A> void io(A &a, MixTo &x) { a(x.id, x.m); }
template <class A> void io(A &a, MixLevel &x) { a(x.id, x.gain, x.pan); }
template <class A> void io(A &a, MixDrop &x) { a(x.id); }
template <class A> void io(A &a, MixMaster &x) { a(x.gain, x.room); }

template <class A> void io(A &a, Report::String &x) { a(x.fret, x.y); }
template <class A> void io(A &a, Report &x) { a(x.asleep, x.load, x.engine, x.u, x.e, x.modes, x.beater, x.strings); }
template <class A> void io(A &a, FromReport &x) { a(x.id, x.r); }
template <class A> void io(A &a, FromUnder &x) { a(x.id); }

template <class T>
Bytes write(const T &m) {
  Ar<true> a;
  a.field(const_cast<T &>(m));   // writing only reads it
  return std::move(a.out);
}
template <class T>
T read(std::span<const std::uint8_t> b) {
  Ar<false> a;
  a.in = b;
  T m;
  a.field(m);
  if (a.at != b.size()) throw std::runtime_error("wire: bytes left over");
  return m;
}

template <class... F>
struct overloaded : F... {
  using F::operator()...;
};
template <class... F>
overloaded(F...) -> overloaded<F...>;

}  // namespace

Bytes encode(const ToMix &m) { return write(m); }
Bytes encode(const FromMix &m) { return write(m); }
ToMix decodeToMix(std::span<const std::uint8_t> b) { return read<ToMix>(b); }
FromMix decodeFromMix(std::span<const std::uint8_t> b) { return read<FromMix>(b); }
Bytes encodeSolved(const Session::Solved &s) { return write(GridModes{0, s.modes, s.ops, s.airy}); }
Session::Solved decodeSolved(std::span<const std::uint8_t> b) {
  const GridModes m = read<GridModes>(b);
  return {m.modes, m.ops, m.airy};
}

void WireAudio::receive(std::span<const std::uint8_t> b) {
  std::visit(overloaded{
                 [&](const FromReport &r) {
                   if (onReport) onReport(r.id, r.r);
                 },
                 [&](const FromUnder &u) {
                   if (onUnder) onUnder(u.id);
                 },
             },
             decodeFromMix(b));
}

MixEnd::MixEnd(Mixer &mixer, std::function<void(Bytes)> send) : mixer_(mixer), send_(std::move(send)) {
  mixer_.onReport = [this](const std::string &id, const Report &r) { send_(encode(FromMix{FromReport{id, r}})); };
  mixer_.onUnder = [this](const std::string &id) { send_(encode(FromMix{FromUnder{id}})); };
}

void MixEnd::apply(Mixer &mixer, const ToMix &m) {
  std::visit(overloaded{
                 [&](const MixVoice &x) { mixer.voice(x.id, x.d); },
                 [&](const MixTo &x) { mixer.to(x.id, x.m); },
                 [&](const MixLevel &x) { mixer.mix(x.id, x.gain, x.pan); },
                 [&](const MixDrop &x) { mixer.drop(x.id); },
                 [&](const MixMaster &x) { mixer.master(x.gain, x.room); },
             },
             m);
}

void MixEnd::receive(std::span<const std::uint8_t> b) { apply(mixer_, decodeToMix(b)); }

namespace {
/** Both ends in one: the session's bytes to the mix and back at once (a test of the wire). */
class Loopback : public WireAudio {
 public:
  explicit Loopback(Mixer &mixer)
      : WireAudio(mixer.rate(), [&mixer] { return mixer.now(); }, [this](Bytes b) { end_->receive(b); }),
        end_(std::make_unique<MixEnd>(mixer, [this](Bytes b) { receive(b); })) {}

 private:
  std::unique_ptr<MixEnd> end_;
};
}  // namespace

std::unique_ptr<Audio> loopback(Mixer &mixer) { return std::make_unique<Loopback>(mixer); }

namespace {
/** A voice elsewhere, as the mix plays it: its samples as they were fed, a block at a time. */
class Feed : public Source {
 public:
  void samples(const float *s, std::size_t n) {
    if (r_ >= 65536) {
      buf_.erase(buf_.begin(), buf_.begin() + std::ptrdiff_t(r_));
      r_ = 0;
    }
    buf_.insert(buf_.end(), s, s + n);
  }
  void mixInto(float *mix, unsigned L) override {
    if (buf_.size() - r_ < L) throw std::runtime_error("a voice elsewhere ran dry: its samples were not fed in time");
    for (unsigned i = 0; i < L; i++) mix[i] = float(double(mix[i]) + buf_[r_ + i]);
    r_ += L;
  }

 private:
  std::vector<float> buf_;
  std::size_t r_ = 0;
};
bool simulates(const VoiceSetup &d) { return !std::holds_alternative<RingSetup>(d); }
}  // namespace

SplitAudio::SplitAudio(Mixer &mixer, Away away)
    : WireAudio(mixer.rate(), [&mixer] { return mixer.now(); }, [this](Bytes b) { end_->receive(b); }),
      mixer_(mixer),
      away_(std::move(away)),
      end_(std::make_unique<MixEnd>(mixer, [this](Bytes b) { receive(b); })) {}
SplitAudio::~SplitAudio() = default;

void SplitAudio::voice(const std::string &id, const VoiceSetup &d) {
  if (!simulates(d)) return WireAudio::voice(id, d);
  // a voice set up again (in its place) keeps its feed: its samples, fed ahead, are the new sim's from here
  if (std::find(away_ids_.begin(), away_ids_.end(), id) == away_ids_.end()) {
    mixer_.add(id, std::make_unique<Feed>());
    away_ids_.push_back(id);
  }
  away_(id, encode(ToMix{MixVoice{id, d}}));
}
void SplitAudio::to(const std::string &id, const VoiceMsg &m) {
  if (std::find(away_ids_.begin(), away_ids_.end(), id) == away_ids_.end()) return WireAudio::to(id, m);
  away_(id, encode(ToMix{MixTo{id, m}}));
}
void SplitAudio::drop(const std::string &id) {
  const auto it = std::find(away_ids_.begin(), away_ids_.end(), id);
  if (it != away_ids_.end()) {
    away_ids_.erase(it);
    away_(id, encode(ToMix{MixDrop{id}}));
  }
  WireAudio::drop(id);
}
bool SplitAudio::feed(const std::string &id, const float *s, std::size_t n) {
  auto *f = dynamic_cast<Feed *>(mixer_.source(id));
  if (!f) return false;
  f->samples(s, n);
  return true;
}

}  // namespace resonant
