// The step of the bass and the guitar (resonant/strings.hpp has their physics; strings.cpp sets them up and plays them).
//
// A string is a list of modes, each with its own exact frequency and decay (modeStep). A sample is:
//
//   the hands and the bridge    what pulls each string: a finger plucking it or bending it, and the others through the bridge
//   the strings, left alone     a step on, with all that
//   the frets                   push back on a string that swings into them
//   the stretch                 a string that swings wide is longer, so tighter: solved with the step
//   the strings as they end     damped by the hands, and heard by the two pickups
#include <cmath>

#include "step.hpp"
#include "string_state.hpp"

namespace resonant {

namespace {

constexpr unsigned TOUCH = 4, SWEEPS = 12;   // the frets a string is solved on at once, and how often
constexpr float MARGIN = 1.7f;               // G is as the step starts, and the string can swing wider within it
constexpr float EPS = 1e-12f;
constexpr unsigned STRINGS = 6;              // at most

/** The modes' tables, as the loops want them. */
struct Tables {
  const float *__restrict K1, *__restrict K2, *__restrict UD, *__restrict UDH, *__restrict LAM, *__restrict PA, *__restrict PB, *__restrict BR;
};
Tables tablesOf(const StringState &S) {
  const StringTables &t = S.t;
  return {t[0].data(), t[1].data(), t[2].data(), t[3].data(), t[4].data(), t[5].data(), t[6].data(), t[7].data()};
}

/**
 * The frets, for one string: swinging wide enough (a hard pluck, a slap, a low action) it meets any of the reach frets past the
 * one it is stopped at, and rattles on them. The modes' shapes there are one table for every string (SZ, times the string's norm:
 * strings.cpp fretTables). A one-sided push Kf on the overlap, solved at the step's end for the deepest TOUCH of them together
 * (Gauss-Seidel sweeps, with how the string gives at and between them), so however stiff, it cannot destabilise the step.
 *
 * Most of the time no string is anywhere near a fret, and this isn't called: by Cauchy-Schwarz the swing at a fret is at most
 * sqrt(sum SZ^2/LAM . G), G how far the string is stretched; lim is the G at which it could reach the first of them.
 */
__attribute__((noinline)) void onFrets(const StringState &S, const OneString &s, const float *__restrict LAM, const float *__restrict UDH,
                                       const float *__restrict u, float *__restrict next) {
  const float *__restrict SZ = S.fret.SZ.data(), *FH = S.fret.FH.data(), *QF = S.fret.QF.data(), *FR = S.fret.FR.data();
  const unsigned N = s.along - s.from, row = S.row;
  float wide = 0;
  SIDE_BY_SIDE
  for (unsigned i = 0; i < N; i++) wide += LAM[i] * u[i] * u[i];
  unsigned at[TOUCH] = {}, met = 0;   // the deepest overlaps: which fret, how deep (m), how many
  float deep[TOUCH] = {};
  for (unsigned a = 0; a < S.reach && s.fret + a < S.frets; a++) {
    const float gap = s.action * FH[a] + S.relief * FR[s.fret + a + 1];
    if (!(MARGIN * wide * S.fret.BF[s.fret] * QF[a] > gap * gap)) continue;
    float y = 0;
    SIDE_BY_SIDE
    for (unsigned i = 0; i < N; i++) y += SZ[a * row + i] * next[i];
    const float in = -(s.norm * y + gap);
    if (!(in > 0)) continue;
    if (met < TOUCH) {
      at[met] = a;
      deep[met++] = in;
      continue;
    }
    unsigned shallow = 0;
    for (unsigned k = 1; k < TOUCH; k++)
      if (deep[k] < deep[shallow]) shallow = k;
    if (in > deep[shallow]) {
      at[shallow] = a;
      deep[shallow] = in;
    }
  }
  if (!met) return;
  float gives[TOUCH][TOUCH] = {}, push[TOUCH] = {};
  for (unsigned x = 0; x < met; x++)
    for (unsigned y = 0; y <= x; y++) {
      const float *__restrict X = SZ + at[x] * row, *__restrict Y = SZ + at[y] * row;
      float both = 0;
      SIDE_BY_SIDE
      for (unsigned i = 0; i < N; i++) both += X[i] * Y[i] * UDH[i];
      gives[x][y] = gives[y][x] = both * s.norm * s.norm;
    }
  for (unsigned sweep = 0; sweep < SWEEPS; sweep++)
    for (unsigned x = 0; x < met; x++) {
      float left = deep[x];
      for (unsigned y = 0; y < met; y++)
        if (y != x) left -= gives[x][y] * push[y];
      push[x] = most(0.0f, S.Kf * left / (1.0f + S.Kf * gives[x][x]));
    }
  for (unsigned x = 0; x < met; x++) {
    const float by = push[x] * s.norm, *__restrict X = SZ + at[x] * row;
    SIDE_BY_SIDE
    for (unsigned i = 0; i < N; i++) next[i] += by * X[i] * UDH[i];
  }
}

template <bool BRIDGE> void steps(StringState &S, unsigned n, float *__restrict out) {
  const auto [K1, K2, UD, UDH, LAM, PA, PB, BR] = tablesOf(S);
  float *__restrict u = S.u.data(), *__restrict up = S.up.data(), *__restrict F = S.next.data();
  const float *__restrict PLK = S.pluck.data();
  const unsigned strings = unsigned(S.strings.size());
  for (unsigned t = 0; t < n; t++) {
    // the strings as they are: how far each is stretched, and its pull on the bridge
    float G[STRINGS] = {}, br[STRINGS] = {}, bridge = 0;
    for (unsigned k = 0; k < strings; k++) {
      const unsigned from = S.strings[k].from, to = S.strings[k].to;
      float g = 0, b = 0;
      SIDE_BY_SIDE
      for (unsigned i = from; i < to; i++) {
        g += LAM[i] * u[i] * u[i];
        if constexpr (BRIDGE) b += BR[i] * u[i];
      }
      G[k] = g;
      br[k] = b;
      bridge += b;
    }

    // the vibrato: one turning hand for all the strings, kept on the unit circle
    const float turned = S.vc * S.vibC - S.vs * S.vibS, beside = S.vc * S.vibS + S.vs * S.vibC;
    const float unit = 1.5f - 0.5f * (turned * turned + beside * beside);
    S.vc = turned * unit;
    S.vs = beside * unit;

    float flux = 0;
    for (unsigned k = 0; k < strings; k++) {
      OneString &s = S.strings[k];
      OneString::Moving &o = s.now;
      const unsigned from = s.from, along = s.along, to = s.to;

      // a finger (or pick) pulls it with a force that rises smoothly, then lets it slip, and damps it while it holds it
      float pull = 0, held = 0;
      if (o.tp < o.tr) {
        const float x = o.tp / o.tr;
        pull = o.fp * x * x * (3.0f - 2.0f * x);
        held = S.touch;
      } else if (o.tp < o.tr + o.ts) {
        const float x = 1.0f - (o.tp - o.tr) / o.ts;
        pull = o.fp * x * x * (3.0f - 2.0f * x);
        held = S.touch * x;
      }
      o.tp += S.h;
      const float kd = (o.dm + held) * S.h, ki = 1.0f / (1.0f + kd);
      // a bend glides to its tension, and pulls every mode up as more tension does (a force -dT LAM a)
      o.bt += (o.bT - o.bt) * S.bendA;
      o.vd += (o.vdT - o.vd) * S.bendA;
      const float dT = o.bt + o.vd * S.vs;
      // the bridge gives a little to the force on it, which moves the other strings' ends: by the same weights both ways, so it
      // passes energy between strings and makes none (its effect on the string itself is in its pitch and losses, as measured)
      const float give = S.give * (bridge - br[k]);

      // the string a step on, but for the frets and its stretching (F holds it)
      const float c = 4.0f * s.beta * G[k] / __builtin_sqrtf(2.0f * (s.beta * G[k] * G[k] + EPS));
      float on = 0, ease = 0;
      SIDE_BY_SIDE
      for (unsigned i = from; i < to; i++) {
        float f = PLK[i] * pull - dT * LAM[i] * u[i];
        if constexpr (BRIDGE) f += BR[i] * give;
        const float next = modeStep(u[i], up[i], K1[i], K2[i], UDH[i] * f), g = c * LAM[i] * u[i];
        F[i] = next;
        on += g * (next - up[i]);
        ease += UD[i] * g * g;
      }
      if (MARGIN * G[k] > s.lim) onFrets(S, s, LAM + from, UDH + from, u + from, F + from);

      // its stretching: V = beta G^2, r ~ sqrt(2 V) carried as its own state, so its energy can only fall however hard it is
      // plucked; then the string as it ends, damped by the hands (whatever the rate, it is stable), and where the pickups see it
      const float gy = on - o.r * ease, by = gy / (4.0f + ease), taut = o.r + by;
      o.r = most(0.0f, o.r + 0.5f * (gy - by * ease));
      const auto end = [&](unsigned i0, unsigned i1, float &a, float &b) {
        float sa = 0, sb = 0;
        SIDE_BY_SIDE
        for (unsigned i = i0; i < i1; i++) {
          const float free = F[i] - UD[i] * c * LAM[i] * u[i] * taut, next = (free + kd * up[i]) * ki;
          up[i] = u[i];
          u[i] = next;
          sa += PA[i] * next;
          sb += PB[i] * next;
        }
        a = sa;
        b = sb;
      };
      float ya, yb, za, zb;
      end(from, along, ya, yb);
      end(along, to, za, zb);

      // two magnetic pickups: a pole's flux through the string falls with their distance, 1/(r^2 + pole^2)^(3/2), r from how high the string
      // is over the pole and how far beside it; the coil makes a voltage of how fast that changes. So a wide swing sounds
      // brighter, and the swing along the body is heard only where the string is not over the pole's middle
      const auto coil = [&](float y, float yo, float z, float zo) {
        const float high = s.dist + 0.5f * (y + yo), beside = S.off + 0.5f * (z + zo), r2 = high * high + beside * beside + S.pole2;
        return (high * (y - yo) + beside * (z - zo)) / (r2 * r2 * __builtin_sqrtf(r2));
      };
      flux += s.mg * ((1.0f - s.blend) * coil(ya, o.ya, za, o.za) + s.blend * coil(yb, o.yb, zb, o.zb));
      o.ya = ya, o.za = za, o.yb = yb, o.zb = zb;
    }
    out[t] = flux;
  }
  settleTiny(u, up, unsigned(S.u.size()));
}

}  // namespace

void stringSteps(StringState &S, unsigned n, float *out) {
  if (S.t[7].empty()) steps<false>(S, n, out);
  else steps<true>(S, n, out);
}

void stringOver(const StringState &S, OneString &s) {
  const float *__restrict u = S.u.data(), *__restrict PA = S.t[5].data(), *__restrict PB = S.t[6].data();
  const auto sum = [&](const float *__restrict P, unsigned i0, unsigned i1) {
    float a = 0;
    for (unsigned i = i0; i < i1; i++) a += P[i] * u[i];
    return a;
  };
  s.now.ya = sum(PA, s.from, s.along);
  s.now.yb = sum(PB, s.from, s.along);
  s.now.za = sum(PA, s.along, s.to);
  s.now.zb = sum(PB, s.along, s.to);
}

}  // namespace resonant
