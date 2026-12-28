#include "resonant/midi.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "resonant/instruments.hpp"

namespace resonant {

namespace {

constexpr double CHICK = 0.09;   // a pedal note (no position controller): the foot down this long, then up (midi.js)

[[noreturn]] void bad(const std::string &what) { throw std::invalid_argument("MIDI: " + what); }

struct Bytes {
  std::span<const std::uint8_t> b;
  std::size_t i = 0;
  std::uint8_t u8() {
    if (i >= b.size()) bad("the file ends inside a chunk");
    return b[i++];
  }
  std::uint32_t be(unsigned n) {
    std::uint32_t v = 0;
    for (unsigned k = 0; k < n; k++) v = (v << 8) | u8();
    return v;
  }
  std::uint32_t varlen() {
    std::uint32_t v = 0;
    for (int k = 0; k < 4; k++) {
      const std::uint8_t c = u8();
      v = (v << 7) | (c & 0x7f);
      if (!(c & 0x80)) return v;
    }
    bad("a variable-length number longer than 4 bytes");
  }
};

struct Raw {
  std::uint64_t tick;
  std::uint8_t status, a, b;
};
struct Tempo {
  std::uint64_t tick;
  double us;   // microseconds per quarter note
};

struct Metre {
  std::uint64_t tick;
  int beats, unit;
};

// a track's channel messages, tempo changes and time signatures, in its order
void readTrack(std::span<const std::uint8_t> data, std::vector<Raw> &out, std::vector<Tempo> &tempos, std::vector<Metre> &metres) {
  Bytes r{data};
  std::uint64_t tick = 0;
  std::uint8_t running = 0;
  while (r.i < data.size()) {
    tick += r.varlen();
    std::uint8_t st = r.u8();
    if (st == 0xff) {   // meta
      const std::uint8_t type = r.u8();
      const std::uint32_t n = r.varlen();
      if (r.i + n > data.size()) bad("a meta event runs past its track");
      if (type == 0x51 && n == 3) tempos.push_back({tick, double((std::uint32_t(data[r.i]) << 16) | (std::uint32_t(data[r.i + 1]) << 8) | data[r.i + 2])});
      if (type == 0x58 && n >= 2 && data[r.i] >= 1 && data[r.i] <= 64 && data[r.i + 1] <= 5) metres.push_back({tick, data[r.i], 1 << data[r.i + 1]});
      r.i += n;
      if (type == 0x2f) return;   // the end of the track
      continue;
    }
    if (st == 0xf0 || st == 0xf7) {   // system exclusive: skipped; it cancels running status
      const std::uint32_t n = r.varlen();
      if (r.i + n > data.size()) bad("a system exclusive message runs past its track");
      r.i += n;
      running = 0;
      continue;
    }
    if (st >= 0xf0) bad("a system message in a track");
    std::uint8_t a;
    if (st < 0x80) {   // running status: this byte is the first data byte
      if (!running) bad("a data byte with no status before it");
      a = st;
      st = running;
    } else {
      running = st;
      a = r.u8();
    }
    const std::uint8_t kind = st & 0xf0;
    const std::uint8_t b = (kind == 0xc0 || kind == 0xd0) ? 0 : r.u8();
    out.push_back({tick, st, std::uint8_t(a & 0x7f), std::uint8_t(b & 0x7f)});
  }
}

Json pairOf(std::array<double, 2> xy) { return Json::Array{xy[0], xy[1]}; }

}  // namespace

bool isMidi(std::span<const std::uint8_t> b) { return b.size() >= 4 && b[0] == 'M' && b[1] == 'T' && b[2] == 'h' && b[3] == 'd'; }

Json midiScore(std::span<const std::uint8_t> bytes, unsigned *leftOut, Json *bars) {
  if (!isMidi(bytes)) bad("not a MIDI file (no MThd)");
  Bytes r{bytes, 4};
  const std::uint32_t hlen = r.be(4);
  if (hlen < 6) bad("a header shorter than 6 bytes");
  const std::size_t after = r.i + hlen;
  r.be(2);   // the format: 0 one track, 1 tracks played together, 2 (rare) taken as 1
  const unsigned ntracks = r.be(2);
  const std::uint16_t division = std::uint16_t(r.be(2));
  r.i = after;

  std::vector<Raw> raw;
  std::vector<Tempo> tempos;
  std::vector<Metre> metres;
  for (unsigned t = 0; t < ntracks && r.i < bytes.size();) {
    const std::uint32_t id = r.be(4), len = r.be(4);
    if (r.i + len > bytes.size()) bad("a chunk runs past the end of the file");
    if (id == 0x4d54726b) {   // MTrk
      std::vector<Raw> track;
      readTrack(bytes.subspan(r.i, len), track, tempos, metres);
      raw.insert(raw.end(), track.begin(), track.end());
      t++;
    }
    r.i += len;   // other chunks are skipped
  }
  // the tracks merged by tick, ties in track order then each track's own (a stable sort of the tracks in turn)
  std::stable_sort(raw.begin(), raw.end(), [](const Raw &x, const Raw &y) { return x.tick < y.tick; });
  std::stable_sort(tempos.begin(), tempos.end(), [](const Tempo &x, const Tempo &y) { return x.tick < y.tick; });

  std::stable_sort(metres.begin(), metres.end(), [](const Metre &x, const Metre &y) { return x.tick < y.tick; });

  // ticks to seconds: by the tempo map (ticks per quarter note), or SMPTE frames
  std::function<double(std::uint64_t)> seconds;
  if (division & 0x8000) {
    const int fps = -int(std::int8_t(division >> 8)), tpf = division & 0xff;
    if (!tpf || (fps != 24 && fps != 25 && fps != 29 && fps != 30)) bad("an SMPTE division it does not know");
    const double rate = (fps == 29 ? 30000.0 / 1001 : fps) * tpf;
    seconds = [rate](std::uint64_t tick) { return double(tick) / rate; };
  } else {
    if (!division) bad("a division of 0 ticks per quarter note");
    const double ppq = division;
    seconds = [ppq, tempos](std::uint64_t tick) {
      double s = 0, us = 500000;   // 120 beats a minute until a tempo says otherwise
      std::uint64_t at = 0;
      for (const Tempo &t : tempos) {
        if (t.tick >= tick) break;
        s += double(t.tick - at) * us / ppq * 1e-6;
        at = t.tick;
        us = t.us;
      }
      return s + double(tick - at) * us / ppq * 1e-6;
    };
  }

  if (bars && !(division & 0x8000)) {
    Json::Array out;
    std::uint64_t at = 0;
    const std::uint64_t end = raw.empty() ? 0 : raw.back().tick;
    int beats = 4, unit = 4;
    for (std::size_t k = 0; at <= end && out.size() < 100000;) {
      for (; k < metres.size() && metres[k].tick <= at; k++) beats = metres[k].beats, unit = metres[k].unit;   // (one inside a bar: from the next)
      out.push_back(Json(Json::Object{{"t", seconds(at)}, {"beats", double(beats)}, {"unit", double(unit)}}));
      at += std::max<std::uint64_t>(1, std::uint64_t(beats) * 4 * division / std::uint64_t(unit));
    }
    out.push_back(Json(Json::Object{{"t", seconds(at)}}));
    *bars = Json(std::move(out));
  }

  // the kit's map (src/core/kit.js midiMap)
  std::map<int, std::pair<const Piece *, const Piece::GmNote *>> notes;
  std::map<int, std::pair<const Piece *, std::string>> ccs;
  std::map<int, const Piece *> byChannel;
  const Piece *rest = nullptr;
  for (const Piece &p : pieces()) {
    for (const Piece::GmNote &g : p.gm) notes[g.note] = {&p, &g};
    for (const auto &[c, g] : p.cc) ccs[c] = {&p, g};
    if (p.melodic >= 0) byChannel.emplace(p.melodic, &p);
    else if (p.melodic == -2 && !rest) rest = &p;
  }
  const auto melodic = [&](int ch) -> const Piece * {
    if (ch == 9) return nullptr;
    const auto it = byChannel.find(ch);
    return it != byChannel.end() ? it->second : rest;
  };

  struct Event {
    double t;
    Json e;
  };
  std::vector<Event> events;
  std::vector<std::string> used;
  const auto emit = [&](double t, const Piece &p, Json::Object fields) {
    if (std::find(used.begin(), used.end(), p.id) == used.end()) used.push_back(p.id);
    Json::Object e{{"t", t}, {"piece", p.id}};
    for (auto &f : fields) e.push_back(std::move(f));
    events.push_back({t, Json(std::move(e))});
  };
  // General MIDI's first eight programs are pianos, on whatever channel; its pedals are three controllers
  const Piece *piano = nullptr;
  for (const Piece &p : pieces())
    if (!piano && instrument(p.inst)->kind == "piano") piano = &p;
  std::map<int, int> program;
  std::map<int, std::pair<double, double>> wheels;   // a channel's bend (semitones) and vibrato
  std::map<int, double> last;                         // a controller's last value (0-1)
  for (const Raw &m : raw) {
    const double t = seconds(m.tick);
    const int kind = m.status & 0xf0, ch = m.status & 0x0f;
    if (kind == 0xc0) program[ch] = m.a;
    const Piece *mel = piano && ch != 9 && program.contains(ch) && program[ch] < 8 ? piano : melodic(ch);
    const bool keys = mel && mel == piano;
    if (keys && kind == 0xb0 && (m.a == 64 || m.a == 66 || m.a == 67)) {
      emit(t, *mel, {{"gesture", std::string("pedal")}, {"which", std::string(m.a == 64 ? "sustain" : m.a == 66 ? "sostenuto" : "soft")}, {"value", m.b / 127.0}});
      continue;
    }
    if (keys && (kind == 0xe0 || (kind == 0xb0 && m.a == 1))) continue;   // (it can't bend)
    if (mel && (kind == 0x90 || kind == 0x80)) {
      if (keys ? m.a < int(PIANO_LOW) || m.a >= int(PIANO_LOW + PIANO_KEYS) : !placeNote(mel->inst, m.a)) {   // no string has it
        if (leftOut && kind == 0x90 && m.b > 0) ++*leftOut;
        continue;
      }
      emit(t, *mel, {{"gesture", std::string("note")}, {"on", kind == 0x90 && m.b > 0}, {"pitch", double(m.a)}, {"vel", m.b / 127.0}});
      continue;
    }
    // the pitch wheel bends (two semitones either way), the mod wheel (controller 1) adds vibrato
    if (mel && (kind == 0xe0 || (kind == 0xb0 && m.a == 1))) {
      auto &w = wheels[ch];
      if (kind == 0xe0) w.first = (double((int(m.b) << 7) | m.a) - 8192) / 8192 * 2;
      else w.second = m.b / 127.0 * 0.6;
      emit(t, *mel, {{"gesture", std::string("bend")}, {"semis", w.first}, {"vib", w.second}});
      continue;
    }
    if (kind == 0x90 && m.b > 0) {
      const auto it = notes.find(m.a);
      if (it == notes.end()) {
        if (leftOut) ++*leftOut;
        continue;
      }
      const auto [p, g] = it->second;
      if (g->gesture == "foot") {   // a pedal note: a quick chick
        emit(t, *p, {{"gesture", std::string("foot")}, {"down", true}});
        emit(t + CHICK, *p, {{"gesture", std::string("foot")}, {"down", false}});
        continue;
      }
      Json::Object f{{"gesture", g->gesture}};
      if (g->where) f.emplace_back("u", pairOf(*g->where));
      f.emplace_back("vel", std::min(1.0, m.b / 127.0 * g->scale));
      emit(t, *p, std::move(f));
    } else if (kind == 0xb0) {
      const auto it = ccs.find(m.a);
      if (it == ccs.end()) continue;
      // a pedal's travel: a big jump between messages is the foot slamming it (a chick), so follow it fast
      const double v = m.b / 127.0;
      const auto before = last.find(m.a);
      const bool fast = before != last.end() && std::abs(v - before->second) > 0.25;
      last[m.a] = v;
      emit(t, *it->second.first, {{"gesture", it->second.second}, {"value", v}, {"fast", fast}, {"follow", true}});
    }
  }
  std::stable_sort(events.begin(), events.end(), [](const Event &x, const Event &y) { return x.t < y.t; });

  Json::Object kit;
  for (const Piece &p : pieces())   // in the kit's order
    if (std::find(used.begin(), used.end(), p.id) != used.end()) kit.emplace_back(p.id, Json(Json::Object{}));
  Json::Array ev;
  for (Event &e : events) ev.push_back(std::move(e.e));
  return Json(Json::Object{{"kit", Json(std::move(kit))}, {"events", Json(std::move(ev))}});
}

}  // namespace resonant
