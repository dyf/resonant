// The messages between the session and the mix as bytes (docs/native.md, step 4): the page's session and the
// audio thread's mix are separate copies of the engine, and what crosses between them is these bytes, posted.
// Every number crosses as its bits, so a mix behind the wire plays what it would have played beside the session.
#pragma once
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "resonant/session.hpp"

namespace resonant {

using Bytes = std::vector<std::uint8_t>;
class MixEnd;

/* toward the mix: what Audio's calls say */
struct MixVoice {
  std::string id;
  VoiceSetup d;
};
struct MixTo {
  std::string id;
  VoiceMsg m;
};
struct MixLevel {
  std::string id;
  double gain, pan;
};
struct MixDrop {
  std::string id;
};
struct MixMaster {
  double gain, room;
};
using ToMix = std::variant<MixVoice, MixTo, MixLevel, MixDrop, MixMaster>;

/* from the mix: a voice's report, a ring that ran dry */
struct FromReport {
  std::string id;
  Report r;
};
struct FromUnder {
  std::string id;
};
using FromMix = std::variant<FromReport, FromUnder>;

Bytes encode(const ToMix &m);
Bytes encode(const FromMix &m);
/** Throws std::runtime_error on bytes that are not a whole message. */
ToMix decodeToMix(std::span<const std::uint8_t> b);
FromMix decodeFromMix(std::span<const std::uint8_t> b);
/** A grid's modes, from the modes worker to the page's session. */
Bytes encodeSolved(const Session::Solved &s);
Session::Solved decodeSolved(std::span<const std::uint8_t> b);

/** The session's end: Audio whose calls become bytes sent; receive() takes the mix's bytes back. */
class WireAudio : public Audio {
 public:
  WireAudio(double rate, std::function<double()> now, std::function<void(Bytes)> send)
      : rate_(rate), now_(std::move(now)), send_(std::move(send)) {}
  double rate() const override { return rate_; }
  double now() const override { return now_(); }
  /** The output rate, once the page knows it (its sound card's). */
  void setRate(double r) { rate_ = r; }
  void voice(const std::string &id, const VoiceSetup &d) override { send_(encode(ToMix{MixVoice{id, d}})); }
  void to(const std::string &id, const VoiceMsg &m) override { send_(encode(ToMix{MixTo{id, m}})); }
  void mix(const std::string &id, double gain, double pan) override { send_(encode(ToMix{MixLevel{id, gain, pan}})); }
  void drop(const std::string &id) override { send_(encode(ToMix{MixDrop{id}})); }
  void master(double gain, double room) override { send_(encode(ToMix{MixMaster{gain, room}})); }
  void receive(std::span<const std::uint8_t> b);

 private:
  double rate_;
  std::function<double()> now_;
  std::function<void(Bytes)> send_;
};

/**
 * Voices simulating elsewhere (docs/native.md, step 10: Node's worker threads). The session's messages cross the
 * wire as with loopback, but a CPU sim's setup and what it is told go to away(id, bytes) instead of to a sim here;
 * in its place the mix plays what feed() gives it: its samples, made elsewhere from those bytes (the bytes applied
 * to a sim when the mix is at the sample they were sent at, and the sim's clock where the mix's is). The rest (the
 * levels, the master, a GPU voice's ring) plays here.
 */
class SplitAudio : public WireAudio {
 public:
  using Away = std::function<void(const std::string &id, Bytes)>;
  SplitAudio(Mixer &mixer, Away away);
  ~SplitAudio() override;
  void voice(const std::string &id, const VoiceSetup &d) override;
  void to(const std::string &id, const VoiceMsg &m) override;
  void drop(const std::string &id) override;
  /** n more samples of a voice elsewhere (false: none of that id). */
  bool feed(const std::string &id, const float *s, std::size_t n);

 private:
  Mixer &mixer_;
  Away away_;
  std::vector<std::string> away_ids_;
  std::unique_ptr<MixEnd> end_;
};

/** The mix's end: the session's bytes applied to a mix; its reports and dropouts sent back as bytes. */
class MixEnd {
 public:
  MixEnd(Mixer &mixer, std::function<void(Bytes)> send);
  void receive(std::span<const std::uint8_t> b);
  static void apply(Mixer &mixer, const ToMix &m);

 private:
  Mixer &mixer_;
  std::function<void(Bytes)> send_;
};

}  // namespace resonant
