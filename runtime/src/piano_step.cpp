// The piano's step (resonant/piano.hpp has its physics; piano.cpp sets it up and plays it), compiled as the kernels are.
//
// Everything meets at nine nodes, where the bridges are joined to the soundboard. A sample is:
//
//   every tone alone           each overtone a step on, and its pull on the nodes beside its key
//   the hammers                each one's push on its strings, found within the step (the felt pushes back harder than in proportion)
//   the strings lengthwise     the strings struck lately stretch as they swing, and pull on the bridge so too
//   the board, then the join   the board alone; the nodes' move, that satisfies both; and what it leaves the board
//
// What it leaves the strings is taken at the next sample's start (once through the tones a sample, not twice), or
// after the run's last. The tones are padded to eights, and so are those that still sound (PianoForm).
#include <algorithm>

#include "piano_state.hpp"
#include "step.hpp"

namespace resonant {

namespace {

constexpr unsigned N = PIANO_NODES, LONG = PIANO_LONG;
constexpr unsigned SLOPES = PIANO_STRETCH + LONG;   // a string's slopes, and nothing past them
constexpr double SIGN[LONG] = {-1, 1, -1, 1, -1, 1, -1, 1};   // a lengthwise mode's pull on the bridge

using Nodes = double[N];

/** A pull on a key's place on the bridge, shared by the nodes beside it. */
inline void onto(Nodes &at, unsigned node, double share, double by) {
  at[node] += share * by;
  at[node + 1] += (1.0 - share) * by;
}
/** How far the bridge has moved there. */
inline float moved(const Nodes &y, unsigned node, double share) { return float(share * y[node] + (1.0 - share) * y[node + 1]); }

/** Every tone alone; first the last sample's end (go 0: there was none yet). */
void tonesAlone(PianoState &s, const Nodes &Y2, float go, Nodes &pull) {
  float *__restrict U = s.tones.u.data(), *__restrict V = s.tones.v.data();
  const float *__restrict K1 = s.tones.k1.data(), *__restrict K2 = s.tones.k2.data(), *__restrict C = s.tones.c.data();
  for (const PianoRow &k : s.rows) {
    const float y = moved(Y2, k.node, k.share);
    float got = 0;
    for (unsigned l = 0, at = k.at; l < k.lines; l++, at += k.len) {
      BY_EIGHTS
      for (unsigned i = at; i < at + k.act; i++) {
        const float v = V[i] - C[i] * y, u = U[i] + v * go, g = -(K1[i] * u) - K2[i] * v;
        U[i] = u;
        V[i] = v + g;
        got += C[i] * g;
      }
    }
    onto(pull, k.node, k.share, got);
  }
}

/** A hammer and its strings: how far each string's felt is squeezed now, and would be next without a push; then the push. */
void strike(const PianoState &s, PianoHammer &m) {
  const PianoKey &k = s.keys[m.key];
  if (!m.on) {
    m.f = {};
    return;
  }
  const PianoForm &f = k.form[1];
  const float *__restrict U = s.tones.u.data(), *__restrict V = s.tones.v.data(), *__restrict HIT = s.tones.hit.data();
  const double heavy = s.h * s.h / k.kg;
  double now[3] = {}, next[3] = {}, gives[3] = {1, 1, 1}, deepest = -1;
  for (unsigned a = 0; a < k.struck; a++) {
    const unsigned at = f.at + 2 * a * f.len;
    float us = 0, vs = 0;
    BY_EIGHTS
    for (unsigned i = at; i < at + f.len; i++) {
      us += HIT[i] * U[i];
      vs += HIT[i] * V[i];
    }
    now[a] = m.head - double(us);
    next[a] = m.head + m.vh - double(us) - double(vs);
    gives[a] = k.gs[a] + heavy;
    deepest = most(deepest, now[a]);
  }
  // the felt pushes less as it moves the string, and one hammer pushes them all
  for (unsigned turn = 0; turn < 6; turn++) {
    double top = 0, change = 0;
    for (unsigned a = 0; a < k.struck; a++) {
      double rest = 0;
      for (unsigned o = 0; o < k.struck; o++)
        if (o != a) rest += m.f[o];
      const double free = next[a] - heavy * rest, was = m.f[a];
      double lo = 0, hi = most(0.0, (free + now[a]) / gives[a]);   // at hi the felt is no longer squeezed
      double P = least(was, hi);
      if (hi <= 1e-6) {
        P = 0;
      } else {
        for (unsigned step = 0; step < 30; step++) {   // Newton's steps, kept between what is too little and what is too much
          const double D = free - gives[a] * P, half = 0.5 * (D + now[a]), rate = 1.0 + s.feltLoss * (D - now[a]) / s.h;
          double push = 0, slope = 0;
          if (half > 0 && rate > 0) {
            const double X = k.K * double(power(float(half), float(k.p)));
            push = X * rate;
            slope = -(gives[a] * (0.5 * k.p * push / half + X * s.feltLoss / s.h));
          }
          (push > P ? lo : hi) = P;
          double to = P - (push - P) / (slope - 1.0);
          if (!(to > lo && to < hi)) to = 0.5 * (lo + hi);
          const double by = size(to - P);
          P = to;
          if (by < 1e-7 + 1e-6 * P) break;
        }
      }
      m.f[a] = P;
      top = most(top, P);
      change = most(change, size(P - was));
    }
    if (k.struck == 1 || change < 1e-6 + 1e-5 * top) break;
  }
  double all = 0;
  for (unsigned a = 0; a < k.struck; a++) {
    if (!(m.f[a] > 1e-6)) m.f[a] = 0;
    all += m.f[a];
  }
  m.vh -= heavy * all;
  m.head += m.vh;
  if (m.vh < 0 && deepest < -2e-3) m.on = false;
}

/** What a hammer's push does to its strings, the bridge and the board, `age` samples after its stroke. */
void pushed(PianoState &s, const PianoHammer &m, std::size_t age, Nodes &pull) {
  const PianoKey &k = s.keys[m.key];
  const PianoForm &f = k.form[1];
  float *__restrict V = s.tones.v.data(), *__restrict PUSH = s.push.data();
  const float *__restrict SH = s.tones.sh.data(), *__restrict KON = s.knockOn.data(), *__restrict FRAME = s.frames.data() + (k.frame - 1);
  double all = 0;
  for (unsigned c = 0; c < k.struck; c++) {
    const double P = m.f[c];
    if (!(P > 0)) continue;
    const float p = float(P);
    const unsigned at = f.at + 2 * c * f.len;
    BY_EIGHTS
    for (unsigned i = at; i < at + 2 * f.len; i++) V[i] += SH[i] * p;
    onto(pull, k.node, k.share, P * (k.cs[2 * c] + k.cs[2 * c + 1]));
    all += P;
  }
  // the key's knock on its bed, and what the frame passes on
  const float knock = age < s.knock.size() ? s.knock[age] * float(m.speed) : 0.0f, through = float(all);
  if (knock == 0 && through == 0) return;
  const unsigned Q = unsigned(s.push.size());
  BY_EIGHTS
  for (unsigned i = 0; i < Q; i++) PUSH[i] += KON[i] * knock + FRAME[i] * through;
}

/** A string that stretches as it swings: twice its slopes' products pull on the bridge, at once and by its lengthwise modes. */
void lengthwise(const PianoState &s, const PianoLong &o, Nodes &F) {
  PianoKey &k = *o.key;
  const float *__restrict KN = s.tones.kn.data() + o.at, *__restrict U = s.tones.u.data() + o.at;
  float slope[SLOPES];
  float all = 0;
  BY_EIGHTS
  for (unsigned i = 0; i < o.n; i++) {
    const float b = KN[i] * U[i];
    slope[i] = b;
    all += b * b;
  }
  for (unsigned i = o.n; i < o.n + LONG; i++) slope[i] = 0;
  const double g = s.lever * k.EA;
  onto(F, k.node, k.share, g * 0.25 * k.norm2 * all);
  double pulls = 0;
  for (unsigned j = 0; j < LONG; j++) {
    float zz = 0, ee = 0;
    BY_EIGHTS
    for (unsigned i = 0; i < o.n; i++) zz += slope[i] * slope[i + j + 1];
    for (unsigned i = 0; i < j; i++) ee += slope[i] * slope[j - 1 - i];
    const double c = k.norm2 * (double(zz) + 0.5 * double(ee)), kj = double(j + 1) * k.k0, q = k.gl[o.string][j], was = k.vl[o.string][j];
    const double v = was - k.along[j][0] * q - k.along[j][1] * was - k.along[j][2] * kj * c;
    pulls += SIGN[j] * (kj * q + 0.5 * c);
    k.vl[o.string][j] = v;
    k.gl[o.string][j] = q + v;
  }
  onto(F, k.node, k.share, g * pulls);
}

}  // namespace

void pianoSteps(PianoState &s, unsigned n, float *mid, float *side) {
  // what is going on, for the whole run
  s.rows.clear();
  for (const PianoKey &k : s.keys)
    if (const PianoForm &f = k.f(); f.act) s.rows.push_back({f.at, f.len, f.lines, f.act, k.node, k.share});
  s.longs.clear();
  if (s.lever != 0)
    for (PianoKey &k : s.keys)
      if (k.now && k.loud)
        for (unsigned c = 0; c < k.strings; c++) s.longs.push_back({&k, c, k.f().at + 2 * c * k.f().len, std::min(k.f().act, PIANO_STRETCH)});

  PianoPlate &p = s.plate;
  const unsigned Q = unsigned(p.q.size());
  float *__restrict BQ = p.q.data(), *__restrict BR = p.r.data(), *__restrict PUSH = s.push.data();
  const float *__restrict BK1 = p.k1.data(), *__restrict BK2 = p.k2.data(), *__restrict PH = s.ph.data(), *__restrict PG = s.pg.data();
  const float *__restrict MA = p.Ma.data(), *__restrict MB = p.Mb.data(), *__restrict SA = p.Sa.data(), *__restrict SB = p.Sb.data();
  const double h2 = s.h * s.h;
  Nodes Y2 = {};   // the nodes' last move
  for (unsigned t = 0; t < n; t++) {
    Nodes pull = {}, F = {};   // on the nodes, by what swings; and what pushes them
    tonesAlone(s, Y2, t ? 1.0f : 0.0f, pull);
    if (!s.hammers.empty()) std::fill(s.push.begin(), s.push.end(), 0.0f);
    for (PianoHammer &m : s.hammers) strike(s, m);
    for (const PianoHammer &m : s.hammers) pushed(s, m, std::size_t(s.t - m.t0) + t, pull);
    for (const PianoLong &o : s.longs) lengthwise(s, o, F);

    // the board alone
    float ys[N] = {};
    BY_EIGHTS
    for (unsigned i = 0; i < Q; i++) {
      const float g = PUSH[i] - BK1[i] * BQ[i] - BK2[i] * BR[i];
      BR[i] += g;
      for (unsigned a = 0; a < N; a++) ys[a] += PH[a * Q + i] * g;
    }

    // the nodes, with all that hangs on them: Y2 = Y - Phi (pull + S Y2)/h^2, solved
    Nodes R;
    float fs[N];
    for (unsigned a = 0; a < N; a++) {
      R[a] = double(ys[a]);
      for (unsigned b = 0; b < N; b++) R[a] += s.Phi[N * a + b] * (F[b] - pull[b] / h2);
    }
    for (unsigned a = 0; a < N; a++) {
      double y = 0;
      for (unsigned b = 0; b < N; b++) y += s.inv[N * a + b] * R[b];
      Y2[a] = y;
    }
    for (unsigned a = 0; a < N; a++) {
      double z = pull[a];
      for (unsigned b = 0; b < N; b++) z += s.S[N * a + b] * Y2[b];
      fs[a] = float(F[a] - z / h2);
    }
    // what that leaves the board, and the mics hear: Mb on its speed, Ma on its speed's change
    float hm = 0, hs = 0, cm = 0, cs = 0;
    BY_EIGHTS
    for (unsigned i = 0; i < Q; i++) {
      float r = BR[i];
      for (unsigned a = 0; a < N; a++) r += PG[a * Q + i] * fs[a];
      BR[i] = r;
      BQ[i] += r;
      hm += MB[i] * r;
      hs += SB[i] * r;
      cm += MA[i] * r;
      cs += SA[i] * r;
    }
    mid[t] = float((double(hm) + double(cm) - s.wasM) / h2);
    side[t] = float((double(hs) + double(cs) - s.wasS) / h2);
    s.wasM = double(cm);
    s.wasS = double(cs);
  }

  float *__restrict U = s.tones.u.data(), *__restrict V = s.tones.v.data();
  const float *__restrict C = s.tones.c.data();
  for (const PianoRow &k : s.rows) {
    const float y = moved(Y2, k.node, k.share);
    for (unsigned l = 0, at = k.at; l < k.lines; l++, at += k.len) {
      BY_EIGHTS
      for (unsigned i = at; i < at + k.act; i++) {
        const float v = V[i] - C[i] * y;
        V[i] = v;
        U[i] += v;
      }
    }
  }
  s.t += n;
}

}  // namespace resonant
