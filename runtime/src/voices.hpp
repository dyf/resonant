// What the CPU's and the GPU's voices of a kind share: a private header of the
// runtime's, for session.cpp and gpu_voices.cpp.
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "resonant/instruments.hpp"
#include "resonant/session.hpp"
#include "resonant/strings.hpp"

namespace resonant {

/** What a string player's hands hold: the notes down, each string's fret, bend and notes, the chord. */
struct HandState {
  using Key = std::string;   // a note's pitch ("p40"), or a chord's string ("chord:2")
  struct Held {
    unsigned s;
    int fret;
  };
  std::map<Key, Held> held_;
  std::vector<std::optional<Key>> playing_;
  std::vector<int> fretNow_;
  std::vector<std::vector<Key>> stack_;
  std::vector<double> bent_;
  double hand_ = 3;
  int lastS_ = -1;
  std::optional<std::vector<std::optional<int>>> chordOn_;
  double bendSemis_ = 0, bendVib_ = 0;
};

/**
 * A string instrument (bass, guitar), on either engine: notes become what a player's hands do. A note picks a
 * string and fret near where the fretting hand is, frees the string, stops it at the fret and plucks it; letting
 * the note go damps it. A chord: a fret per string (or none), strummed down or up, the strings a few ms apart.
 * The engine gives sendNote, sendOff and sendBend.
 */
class StringHands : public Voice, private HandState {
 public:
  using Voice::Voice;
  int lastString() const override { return lastS_; }
  void gesture(const Gesture &e) override {
    // the hands before a gesture sent ahead of its time: a rebuild before it is due plays it again from there
    const double now = audio().now();
    std::erase_if(before_, [&](const auto &b) { return b.first <= now; });
    if (e.at && *e.at > now) before_.emplace_back(*e.at, static_cast<const HandState &>(*this));
    if (e.gesture == "note") return e.on ? noteOn(e) : noteOff(e);
    if (e.gesture == "chord") return e.on ? chordStrum(e) : chordOff(e);
    if (e.gesture == "bend") return bendTo(e);
  }

 protected:
  /** (later: a delay in seconds past `at`, for a strum played now; no how: no pluck; no hold: damping as it is) */
  virtual void sendNote(std::optional<double> at, unsigned s, int fret, std::optional<Pluck> how, std::optional<double> hold, double later) = 0;
  virtual void sendOff(std::optional<double> at, unsigned s, double damp) = 0;
  virtual void sendBend(std::optional<double> at, unsigned s, double semis, double vib) = 0;

  void start(std::shared_ptr<Settings> ui) {
    const std::size_t n = stringsDef(def.id).open.size();
    ui_ = std::move(ui);
    fs_ = ui_->num("simRate", NAN);
    held_.clear();
    playing_.assign(n, std::nullopt);
    fretNow_.assign(n, 0);
    stack_.assign(n, {});
    bent_.assign(n, 0);
    chordOn_.reset();
    bendSemis_ = bendVib_ = 0;
    before_.clear();
  }
  /** Built again with the strings ringing on: the hands as they are now, before what was sent ahead (it comes again). */
  void restart(std::shared_ptr<Settings> ui) {
    ui_ = std::move(ui);
    fs_ = ui_->num("simRate", NAN);
    const double now = audio().now();
    for (auto &[at, hands] : before_)
      if (at > now) {
        static_cast<HandState &>(*this) = std::move(hands);
        break;
      }
    before_.clear();
  }
  /** The bends the hands hold, said again (the audio may have started anew, with straight strings). */
  void bendAgain() {
    for (unsigned s = 0; s < bent_.size(); s++)
      if (bent_[s] != 0 && bent_[s] == bendSemis_ + 1e3 * bendVib_) sendBend(std::nullopt, s, bendSemis_, bendVib_);
  }

 private:
  static constexpr double MUTED = 160;   // 1/s: a string under a resting hand
  static Key pitchKey(int p) { return "p" + std::to_string(p); }

  /** Stop string s at a fret and pluck it (how), or (no how) just move the fretting finger there. */
  void play(std::optional<double> at, unsigned s, int fret, std::optional<Pluck> how, std::optional<double> hold, double later = 0) {
    fretNow_[s] = fret;
    if (bent_[s] != bendSemis_ + 1e3 * bendVib_) bendString(at, s);
    sendNote(at, s, fret, how, hold, later);
  }
  /** Legato on string s from its fret to another: a slide (a fret at a time) or a hammer-on / pull-off. */
  void legatoTo(std::optional<double> at, unsigned s, int fret, bool slide) {
    const int from = fretNow_[s];
    if (fret == from) return;
    if (slide) {
      const double dur = 0.03 + 0.015 * std::abs(fret - from);
      for (const SlideStep &st : slideSteps(from, fret, dur)) play(at, s, st.fret, std::nullopt, std::nullopt, st.t);
    } else {
      play(at, s, fret, fret < from ? std::optional<Pluck>(pullHow(def.id, *ui_, s, fret)) : std::nullopt, std::nullopt);
    }
  }
  void noteOn(const Gesture &e) {
    const StringsDef &d = stringsDef(def.id);
    const double vel = e.vel.value_or(0.8);
    // a note while another is held on the last string played: legato on it, if it is within reach there
    const int leg = lastS_ >= 0 && playing_[std::size_t(lastS_)] ? lastS_ : -1;
    std::optional<Held> p;
    bool joined = false;   // from a note it names: on that one's string, hammered or slid to
    if (e.from && e.pitch) {
      if (const auto was = held_.find(pitchKey(*e.from)); was != held_.end() && playing_[was->second.s] == was->first) {
        const int fret = *e.pitch - d.open[was->second.s];
        joined = fret >= 0 && fret <= int(d.P->frets);
        if (joined) p = Held{was->second.s, fret};
      }
    }
    if (joined) {
    } else if (e.s) p = Held{unsigned(*e.s), e.fret.value_or(0)};
    else {
      std::vector<bool> busy(playing_.size());
      for (std::size_t s = 0; s < playing_.size(); s++) busy[s] = playing_[s].has_value();
      if (const auto q = placeNote(def.id, e.pitch.value_or(-1000), hand_, lastS_, busy, leg)) p = Held{q->s, q->fret};
    }
    if (!p) return;
    if (p->fret > 0) hand_ = p->fret;
    const Key key = pitchKey(e.pitch ? *e.pitch : d.open[p->s] + p->fret);
    lastS_ = int(p->s);
    held_[key] = *p;
    if (playing_[p->s] && (joined || int(p->s) == leg || e.slide)) {
      legatoTo(e.at, p->s, p->fret, e.slide || (!joined && legatoOf(*ui_) == "slide"));
    } else {
      stack_[p->s].clear();
      play(e.at, p->s, p->fret, pluckHow(def.id, *ui_, p->s, p->fret, vel), holdDamp(def.id, *ui_));
    }
    stack_[p->s].push_back(key);
    playing_[p->s] = key;
  }
  void noteOff(const Gesture &e) {
    if (!e.pitch) return;
    const Key pitch = pitchKey(*e.pitch);
    const auto it = held_.find(pitch);
    if (it == held_.end()) return;
    const Held p = it->second;
    held_.erase(it);
    auto &st = stack_[p.s];
    const bool top = !st.empty() && st.back() == pitch;
    std::erase(st, pitch);
    if (!top || playing_[p.s] != pitch) return;   // not the sounding note: nothing to do
    if (!st.empty()) {   // a note still held under it on the string: back to it (a pull-off, or a slide back)
      const Key back = st.back();
      const Held q = held_.at(back);
      legatoTo(e.at, p.s, q.fret, legatoOf(*ui_) == "slide");
      playing_[p.s] = back;
      return;
    }
    playing_[p.s].reset();
    sendOff(e.at, p.s, releaseDamp(p.fret));
  }
  /** Bend the strings being played (or the last one) by semis semitones, with vibrato vib semitones deep. */
  void bendTo(const Gesture &e) {
    bendSemis_ = e.semis;
    bendVib_ = e.vib;
    std::vector<unsigned> strings;
    for (unsigned s = 0; s < playing_.size(); s++)
      if (playing_[s]) strings.push_back(s);
    if (strings.empty() && lastS_ >= 0) strings.push_back(unsigned(lastS_));
    for (unsigned s : strings) bendString(e.at, s);
  }
  void bendString(std::optional<double> at, unsigned s) {
    bent_[s] = bendSemis_ + 1e3 * bendVib_;
    sendBend(at, s, bendSemis_, bendVib_);
  }
  /**
   * A chord: frets per string (none: not played, damped), strummed down or up as a hand does it: string by string,
   * never quite evenly, gathering speed, each string a little lighter than the one before, an upstroke lighter still.
   * Muted: a scratch, the fretting hand resting on the strings, so they click and don't ring.
   */
  void chordStrum(const Gesture &e) {
    const std::size_t n = e.frets.size();
    const double vel = e.vel.value_or(0.85);
    std::vector<unsigned> order(n);
    for (unsigned s = 0; s < n; s++) order[s] = s;
    if (e.up) std::reverse(order.begin(), order.end());
    std::vector<unsigned> played;
    for (unsigned s : order)
      if (e.frets[s]) played.push_back(s);
    const double spread = (0.010 + 0.012 * (1 - vel)) * (e.up ? 0.85 : 1) * (e.mute ? 0.6 : 1);   // seconds between strings
    // strings not in the chord are damped by the fretting hand (as a player mutes them); a scratch's are all held still
    for (unsigned s = 0; s < n && s < playing_.size(); s++)
      if (!e.frets[s] || e.mute) {
        sendOff(e.at, s, e.mute ? MUTED : 40);
        playing_[s].reset();
      }
    double later = 0;
    for (std::size_t k = 0; k < played.size(); k++) {
      const unsigned s = played[k];
      const int fret = *e.frets[s];
      if (!e.mute) {
        const Key key = "chord:" + std::to_string(s);
        held_[key] = Held{s, fret};
        playing_[s] = key;
        stack_[s] = {key};
      }
      // (one draw for both: a drum's next stroke lands where it did, whatever the strum)
      const double r = rand(), q = 1021 * r, uneven = q - std::floor(q);
      const double v = vel * (0.8 + 0.2 * r) * (1 - 0.06 * double(k)) * (e.up ? 0.85 : 1);
      play(e.at, s, fret, pluckHow(def.id, *ui_, s, fret, v), e.mute ? MUTED : holdDamp(def.id, *ui_), later);
      later += spread * (0.75 + 0.5 * uneven) * (1 - 0.06 * double(k));
    }
    if (e.mute) chordOn_.reset();
    else chordOn_ = e.frets;
    double m = -INFINITY;
    for (unsigned s : played) m = std::max(m, double(*e.frets[s]));
    if (m != 0) hand_ = m;   // the highest fret, as Math.max(...) || hand
  }
  void chordOff(const Gesture &e) {
    if (!chordOn_) return;
    for (unsigned s = 0; s < chordOn_->size() && s < playing_.size(); s++) {
      const Key key = "chord:" + std::to_string(s);
      if (!(*chordOn_)[s] || playing_[s] != key) continue;
      held_.erase(key);
      playing_[s].reset();
      stack_[s].clear();
      sendOff(e.at, s, releaseDamp(*(*chordOn_)[s]));
    }
    chordOn_.reset();
  }

  std::vector<std::pair<double, HandState>> before_;
};

}  // namespace resonant
