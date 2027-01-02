#include "resonant/room.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>

#include "resonant/pmath.hpp"

namespace resonant {
namespace {

constexpr double C = 343, PI = std::numbers::pi;
/** What the air takes of a sound's energy a metre at 125, ... 8000 Hz (ISO 9613-1, 20 C, 50% humidity). */
constexpr std::array<double, 7> AIR{0.0001, 0.0003, 0.0006, 0.0011, 0.0023, 0.0068, 0.0242};
constexpr unsigned MOST = 1024;   // samples at a time

[[noreturn]] void bad(const std::string &why) { throw std::invalid_argument(why); }
std::string shown(double v) {
  char s[32];
  std::snprintf(s, sizeof s, "%g", v);
  return s;
}
const Surface &surface(const std::string &name) {
  for (const Surface &s : surfaces())
    if (name == s.name) return s;
  throw std::logic_error("no surface " + name);
}
/** The six surfaces: the walls across its width (left, right) and its length (behind the band, behind the listener), floor, ceiling. */
std::array<const Surface *, 6> sixOf(const RoomSpec &r) {
  const Surface *w = &surface(r.walls);
  return {w, w, w, w, &surface(r.floor), &surface(r.ceiling)};
}
std::array<double, 6> areasOf(const RoomSpec &r) {
  const double side = r.length * r.height, end = r.width * r.height, flat = r.length * r.width;
  return {side, side, end, end, flat, flat};
}
unsigned samples(double metres, double rate) { return unsigned(std::floor(std::max(metres, 0.0) / C * rate + 0.5)); }

}  // namespace

// Published measurements (the tables of sengpielaudio.com and pyroomacoustics; 8 kHz as 4 kHz where they stop there)
const std::vector<Surface> &surfaces() {
  static const std::vector<Surface> all{
      {"concrete", {0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05}},   // smooth, unpainted
      {"brick", {0.03, 0.03, 0.03, 0.04, 0.05, 0.07, 0.07}},      // unglazed
      {"plaster", {0.15, 0.10, 0.06, 0.04, 0.04, 0.05, 0.05}},    // plasterboard on a frame, painted
      {"wood", {0.15, 0.11, 0.10, 0.07, 0.06, 0.07, 0.07}},       // boards on joists
      {"glass", {0.18, 0.06, 0.04, 0.03, 0.02, 0.02, 0.02}},      // a large pane, 6 mm
      {"carpet", {0.08, 0.24, 0.57, 0.69, 0.71, 0.73, 0.73}},     // on foam
      {"curtain", {0.14, 0.35, 0.55, 0.72, 0.70, 0.65, 0.65}},    // heavy, 600 g a square metre
      {"acoustic", {0.22, 0.60, 0.92, 0.90, 0.88, 0.88, 0.88}},   // 50 mm of mineral wool
      {"audience", {0.60, 0.74, 0.88, 0.96, 0.93, 0.85, 0.85}},   // people in upholstered seats
  };
  return all;
}

RoomSpec roomOf(const Json &room) {
  if (!room.isObject()) bad("room must be an object, not " + room.dump());
  RoomSpec r;
  for (const auto &[k, v] : room.object()) {
    const auto metres = [&](double &to, double lo, double hi) {
      if (!v.isNumber()) bad("the room's " + k + " must be a number from " + shown(lo) + " to " + shown(hi) + " (metres), not " + v.dump());
      if (!(v.number() >= lo && v.number() <= hi)) bad("the room's " + k + " is " + shown(v.number()) + ": it goes from " + shown(lo) + " to " + shown(hi) + " (metres)");
      to = v.number();
    };
    const auto made = [&](std::string &to) {
      std::string names;
      for (const Surface &s : surfaces()) {
        if (v.isString() && v.string() == s.name) return void(to = s.name);
        names += (names.empty() ? "" : ", ") + std::string(s.name);
      }
      bad("the room's " + k + " can't be " + v.dump() + ": it is one of " + names);
    };
    if (k == "length") metres(r.length, 2, 60);
    else if (k == "width") metres(r.width, 2, 60);
    else if (k == "height") metres(r.height, 2, 30);
    else if (k == "distance") metres(r.distance, 0.3, 30);
    else if (k == "walls") made(r.walls);
    else if (k == "floor") made(r.floor);
    else if (k == "ceiling") made(r.ceiling);
    else bad("the room has no setting '" + k + "': it has length, width, height, distance, walls, floor and ceiling");
  }
  return r;
}

double echoTime(const RoomSpec &room, unsigned octave) {
  const auto S = areasOf(room);
  const auto six = sixOf(room);
  double all = 0, taken = 0;
  for (unsigned i = 0; i < 6; i++) all += S[i], taken += S[i] * six[i]->takes[octave];
  const double V = room.length * room.width * room.height;
  return 24 * std::numbers::ln10 / C * V / (-all * pm::log(1 - taken / all) + 4 * AIR[octave] * V);
}

/* ---- where everything is ---- */

Room::Point Room::stands(unsigned place) const {
  const double pan = double(place) / ((PLACES - 1) / 2) - 1;
  // the band is at most three metres across; it and the listener a little off the middle, as no one stands quite in it
  return {0.47 * room_.width + pan * std::min(1.5, 0.35 * room_.width), 0.4 * (room_.length - apart_), 0.8};
}

Room::Room(const RoomSpec &room, double rate) : room_(room), rate_(rate), apart_(std::min(room.distance, room.length - 1)) {
  const auto areas = areasOf(room_);
  std::copy(areas.begin(), areas.end(), area_);
  const Point mid = stands((PLACES - 1) / 2);
  for (unsigned e = 0; e < 2; e++) ear_[e] = {mid.x + (e ? 0.09 : -0.09), mid.y + apart_, 1.2};
  const Point head{mid.x, mid.y + apart_, 1.2};
  for (unsigned k = 0; k < POLES; k++) g_[k] = 1 - pm::exp(-2 * PI * std::min(125 * std::numbers::sqrt2 * (1u << k) / rate_, 0.45));
  const auto through = [&](double f) {   // g / (1 - (1 - g) z^-1)
    const double w = 2 * PI * f / rate_, cw = pm::cos(w), sw = pm::sin(w);
    Heard h;
    for (unsigned k = 0; k < POLES; k++) {
      const double a = 1 - g_[k], dr = 1 - a * cw, di = a * sw, d = dr * dr + di * di;
      h.re[k] = g_[k] * dr / d, h.im[k] = -g_[k] * di / d;
    }
    return h;
  };
  for (unsigned k = 0; k < 7; k++) octaves_[k] = through(125.0 * (1u << k));
  for (unsigned i = 0; i < between_.size(); i++) between_[i] = through(std::min(20 * pm::pow(2, i / 8.0), 0.5 * rate_));

  // where the band's sound bounces off each surface on its way to the listener
  const double size[3] = {room_.width, room_.length, room_.height};
  const double s[3] = {mid.x, mid.y, mid.z}, h[3] = {head.x, head.y, head.z};
  double at[WALLS][3];
  for (unsigned i = 0; i < WALLS; i++) {
    const unsigned a = i / 2;
    const double side = i % 2 ? size[a] : 0, ds = std::abs(s[a] - side), dh = std::abs(h[a] - side), f = ds / (ds + dh);
    for (unsigned b = 0; b < 3; b++) at[i][b] = b == a ? side : s[b] + (h[b] - s[b]) * f;
  }
  const auto far = [](const double *p, const double *q) { return std::sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2])); };
  // How much goes between two surfaces: so that each is met as often as its area says
  double x[WALLS], most = 0, sum = 0;
  for (unsigned i = 0; i < WALLS; i++) x[i] = area_[i];
  for (int n = 0; n < 400; n++) {
    double was[WALLS], all = 0;
    for (unsigned i = 0; i < WALLS; i++) was[i] = x[i], all += x[i];
    for (unsigned i = 0; i < WALLS; i++) x[i] = std::sqrt(was[i] * area_[i] / (all - was[i]));
  }
  unsigned n = 0, where[WALLS][WALLS] = {};
  double metres[LINES], goes[LINES];
  for (unsigned i = 0; i < WALLS; i++)
    for (unsigned j = 0; j < WALLS; j++) {
      if (i == j) continue;
      where[i][j] = n, from_[n] = i, at_[n] = j;
      goes[n] = x[i] * x[j], metres[n] = far(at[i], at[j]);
      most += goes[n] * metres[n], sum += goes[n];
      n++;
    }
  double total = 0, V = room_.length * room_.width * room_.height;
  for (double a : area_) total += a;
  const double scale = 4 * V / total / (most / sum);   // and as far apart as sound goes between two surfaces on average, 4V/S
  const auto six = sixOf(room_);
  const auto keeps = [&](unsigned wall, double way) {
    std::array<double, 7> k;
    for (unsigned o = 0; o < 7; o++) k[o] = std::sqrt(1 - six[wall]->takes[o]) * pm::exp(-AIR[o] * way / 2);
    return k;
  };
  double into[WALLS] = {};
  for (unsigned e = 0; e < LINES; e++) into[at_[e]] += goes[e];
  for (unsigned e = 0; e < LINES; e++) {
    back_[e] = where[at_[e]][from_[e]];
    way_[e] = std::max(1u, samples(metres[e] * scale, rate_));
    share_[e] = 2 * goes[e] / into[at_[e]];
    walls_.set(e, tone(keeps(from_[e], metres[e] * scale)));
  }

  // what the straight sound's own way takes off the later ones': off the way to the walls as far as it goes, then from them
  double near = 1e9, close = 1e9;
  for (unsigned p = 0; p < PLACES; p++) {
    const Point q = stands(p);
    const double c[3] = {q.x, q.y, q.z};
    for (const auto &w : at) near = std::min(near, far(c, w));
  }
  for (const auto &w : at) close = std::min(close, far(h, w));
  early_ = samples(std::min(near, apart_), rate_);
  const double left = std::min(close, apart_ - std::min(near, apart_));
  for (unsigned i = 0; i < 2 * WALLS; i++) ears_.set(i, tone(keeps(i / 2, far(s, at[i / 2]) + far(at[i / 2], h))));
  for (unsigned e = 0; e < LINES; e++) {
    // It lands on the side of the surface it comes from, and the ears hear it from there. A room full of sound has
    // p^2 = 4 I, each square metre of wall met by the power I: a line brings its part of that.
    const unsigned i = at_[e], from = from_[e];
    double lands[3] = {at[i][0], at[i][1], at[i][2]};
    if (from / 2 != i / 2) lands[from / 2] += 0.5 * (at[from][from / 2] - lands[from / 2]);
    late_[e] = apart_ * std::sqrt(4 * goes[e] / total);
    for (unsigned k = 0; k < 2; k++) {
      const double ear[3] = {ear_[k].x, ear_[k].y, ear_[k].z};
      heard_at_[2 * e + k] = way_[e] + samples(far(lands, ear) - left, rate_);
      longest_ = std::max(longest_, heard_at_[2 * e + k]);
    }
  }
  const double corner = std::sqrt(room_.length * room_.length + room_.width * room_.width + room_.height * room_.height);
  placeMask_ = std::bit_ceil(samples(2.5 * corner, rate_) + MOST + 1) - 1;
  lineMask_ = std::bit_ceil(longest_ + 1) - 1;
  for (auto &l : line_) l.assign(lineMask_ + 1, 0);
  longest_ += placeMask_;
}

void Room::open(Place &p, unsigned place) {
  const Point q = stands(place);
  const double size[3] = {room_.width, room_.length, room_.height}, s[3] = {q.x, q.y, q.z};
  const double h[3] = {0.5 * (ear_[0].x + ear_[1].x), ear_[0].y, ear_[0].z};
  double power = 0;
  for (unsigned i = 0; i < WALLS; i++) {
    const unsigned a = i / 2;
    const double side = i % 2 ? size[a] : 0;
    const auto by = [&](const double *ear) {   // from its mirror image
      double d = 0;
      for (unsigned b = 0; b < 3; b++) {
        const double x = (b == a ? 2 * side - s[b] : s[b]) - ear[b];
        d += x * x;
      }
      return std::sqrt(d);
    };
    const double f = std::abs(s[a] - side) / (std::abs(s[a] - side) + std::abs(h[a] - side)), ds = f * by(h);
    p.to[i] = samples(ds, rate_) - std::min(samples(ds, rate_), early_);
    p.in[i] = 1 / ds;
    power += area_[i] / (4 * ds * ds);
    for (unsigned e = 0; e < 2; e++) {
      const double ear[3] = {ear_[e].x, ear_[e].y, ear_[e].z};
      double straight = 0;
      for (unsigned b = 0; b < 3; b++) straight += (s[b] - ear[b]) * (s[b] - ear[b]);
      const double d = by(ear);
      p.by[2 * i + e] = samples(d - std::sqrt(straight), rate_);
      p.first[2 * i + e] = apart_ / d;
    }
  }
  for (double &g : p.in) g *= std::sqrt(4 * PI / power);   // 1/r all round it is 4 pi of power, however near the walls are
  p.ring.assign(placeMask_ + 1, 0);
  p.on = true;
}

/**
 * One-poles whose sum is as loud as it should be at the octaves' middles, and between, under and over them no louder
 * (or softer) than at the loudest (softest) of those: their slopes are wide, and the lowest notes would pay for it.
 */
Room::Tone Room::tone(const std::array<double, 7> &keeps) const {
  const auto heard = [](const std::array<double, 7> &b, const Heard &h) {
    double re = b[6], im = 0;
    for (unsigned k = 0; k < POLES; k++) re += (b[k] - b[k + 1]) * h.re[k], im += (b[k] - b[k + 1]) * h.im[k];
    return std::sqrt(re * re + im * im);
  };
  std::array<double, 7> b = keeps;
  const auto [least, most] = std::minmax_element(keeps.begin(), keeps.end());
  for (int n = 0; n < 24; n++) {
    std::array<double, 7> next = b;
    for (unsigned k = 0; k < 7; k++)
      next[k] = 125.0 * (1u << k) < 0.45 * rate_ ? std::clamp(b[k] * keeps[k] / heard(b, octaves_[k]), *least, *most) : next[k - 1];
    b = next;
  }
  double top = 0;
  for (const Heard &h : between_) top = std::max(top, heard(b, h));
  if (top > *most)
    for (double &x : b) x *= *most / top;
  Tone t;
  for (unsigned k = 0; k < POLES; k++) t.c[k] = b[k] - b[k + 1];
  t.c[POLES] = b[6];
  return t;
}

/* ---- the sound ---- */

void Room::hear(const float *x, double g0, double g1, double pan, unsigned L) {
  if ((g0 == 0 && g1 == 0) || std::all_of(x, x + L, [](float v) { return v == 0; })) return;
  const unsigned place = unsigned(std::clamp(std::floor((pan + 1) * ((PLACES - 1) / 2) + 0.5), 0.0, double(PLACES - 1)));
  Place &p = places_[place];
  if (!p.on) open(p, place);
  for (unsigned i = 0; i < L; i++) p.ring[(t_ + i) & placeMask_] += float(double(x[i]) * (g0 + (g1 - g0) * double(i + 1) / L));
  heard_ = awake_ = true;
}

void Room::clear() {
  for (Place &p : places_) p = Place{};
  for (auto &l : line_) std::fill(l.begin(), l.end(), 0.0f);
  for (auto &k : walls_.s) std::fill(std::begin(k), std::end(k), 0.0);
  for (auto &k : ears_.s) std::fill(std::begin(k), std::end(k), 0.0);
  awake_ = false;
  quiet_ = 0;
}

void Room::run(float *l, float *r, unsigned L) {
  if (!awake_) return;
  Place *on[PLACES];
  unsigned n = 0;
  for (Place &p : places_)
    if (p.on) on[n++] = &p;
  double loudest = 0;
  for (unsigned i = 0; i < L; i++) {
    const std::uint32_t t = t_ + i;
    double q[WALLS] = {}, f[2 * WALLS] = {};
    for (unsigned k = 0; k < n; k++) {
      const Place &p = *on[k];
      for (unsigned w = 0; w < WALLS; w++) q[w] += p.in[w] * p.ring[(t - p.to[w]) & placeMask_];
      for (unsigned w = 0; w < 2 * WALLS; w++) f[w] += p.first[w] * p.ring[(t - p.by[w]) & placeMask_];
    }
    // at each surface: what comes along the lines, and half the band's sound on each (so that the surface has it once)
    double a[LINES], meets[WALLS] = {}, go[LINES], went[LINES], back[2 * WALLS];
    for (unsigned e = 0; e < LINES; e++) a[e] = line_[e][(t - way_[e]) & lineMask_];
    for (unsigned e = 0; e < LINES; e++) meets[at_[e]] += share_[e] * a[e];
    // a line out of a surface takes what met there less what came in by it
    for (unsigned e = 0; e < LINES; e++) go[e] = meets[from_[e]] + 0.5 * q[from_[e]] - a[back_[e]];
    walls_.run(g_, go, went);
    for (unsigned e = 0; e < LINES; e++) line_[e][t & lineMask_] = float(went[e]);
    for (unsigned e = 0; e < LINES; e++)
      for (unsigned k = 0; k < 2; k++) f[2 * at_[e] + k] += late_[e] * line_[e][(t - heard_at_[2 * e + k]) & lineMask_];
    ears_.run(g_, f, back);
    double out[2] = {0, 0};
    for (unsigned w = 0; w < WALLS; w++) {
      for (unsigned k = 0; k < 2; k++) out[k] += back[2 * w + k];
      loudest = std::max({loudest, std::abs(meets[w]), std::abs(q[w])});
    }
    l[i] = float(double(l[i]) + out[0]);
    r[i] = float(double(r[i]) + out[1]);
  }
  t_ += L;
  // each place's ring ahead: clear for what it plays next
  for (unsigned k = 0; k < n; k++)
    for (unsigned i = 0; i < MOST; i++) on[k]->ring[(t_ + i) & placeMask_] = 0;
  quiet_ = heard_ || loudest > 1e-8 ? 0 : quiet_ + L;
  heard_ = false;
  if (quiet_ > longest_) clear();
}

}  // namespace resonant