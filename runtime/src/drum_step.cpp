// The step of the drums with two heads (resonant/drum.hpp has their physics; drum_engine.cpp plays them): the kick and the toms,
// and the snare, which has wires on its bottom head (drum_wires_step.cpp) and is heard off the floor too.
//
// Both heads are lists of modes, each with its own exact frequency and decay (modeStep). A sample is:
//
//   the heads as they are     the air they push, and how far they are stretched
//   the air                   in the shell and in the room, and how it pushes the heads; the snare's wires push the bottom one
//   the heads, left alone     a step on, with all that is known by now
//   the beater, the stretch   what each does within the step, solved with how the head gives way under it
//   the heads as they end     and what the mics hear of it
#include <numbers>

#include "drum_state.hpp"
#include "step.hpp"

namespace resonant {

namespace {

constexpr float EPS = 1e-12f;
constexpr float SETTLED = 0.01f;   // s: a buzzing stick that lies on the head this long is done, and lifted off
constexpr float GRAVITY = 9.81f;

/** The heads' modes, as the loops want them: tables, motion, pushes. */
struct Modes {
  const float *__restrict K1, *__restrict K2, *__restrict UD, *__restrict UDH, *__restrict VOL, *__restrict LAM, *__restrict KIN, *__restrict TOP, *__restrict TOS;
  float *__restrict u, *__restrict up, *__restrict F;
};

/** A head as a step starts: the air it moved in the last one, and how far it is stretched. */
struct Now {
  float U, G;
};
inline Now headNow(const Modes &m, unsigned from, unsigned to) {
  const auto &[K1, K2, UD, UDH, VOL, LAM, KIN, TOP, TOS, u, up, F] = m;
  float U = 0, G = 0;
  SIDE_BY_SIDE
  for (unsigned i = from; i < to; i++) {
    U -= VOL[i] * (u[i] - up[i]);
    G += LAM[i] * u[i] * u[i];
  }
  return {U, G};
}

/** A head a step on, but for the beater and its stretching (F holds it), and how it would give way to those: pr the room's
 *  pressure on it, c how hard its stretching pulls it back. */
struct Alone {
  float pull = 0, ease = 0;               // the stretch's own
  float hit = 0, gives = 0, shared = 0;   // the head under the beater, how it gives, and with the stretch
};
template <bool BATTER> inline Alone headAlone(const Modes &m, unsigned from, unsigned to, float pr, float c) {
  const auto &[K1, K2, UD, UDH, VOL, LAM, KIN, TOP, TOS, u, up, F] = m;
  float pull = 0, ease = 0, hit = 0, gives = 0, shared = 0;
  SIDE_BY_SIDE
  for (unsigned i = from; i < to; i++) {
    const float next = modeStep(u[i], up[i], K1[i], K2[i], UDH[i] * (VOL[i] * pr + F[i])), g = c * LAM[i] * u[i];
    F[i] = next;
    pull += g * (next - up[i]);
    ease += UD[i] * g * g;
    if constexpr (BATTER) {
      hit += KIN[i] * next;
      gives += KIN[i] * UDH[i] * KIN[i];
      shared += g * UDH[i] * KIN[i];
    }
  }
  return {pull, ease, hit, gives, shared};
}

/** A head as it ends, and what a mic close over the batter hears of it (Rayleigh's integral; x: with the time it takes). */
struct Heard {
  float w = 0, x = 0;
};
template <bool BATTER, bool MIC> inline Heard headEnd(const Modes &m, unsigned from, unsigned to, float force, float c, float taut) {
  const auto &[K1, K2, UD, UDH, VOL, LAM, KIN, TOP, TOS, u, up, F] = m;
  float w = 0, x = 0;
  SIDE_BY_SIDE
  for (unsigned i = from; i < to; i++) {
    float next = F[i];
    if constexpr (BATTER) next += UDH[i] * KIN[i] * force;
    next -= UD[i] * c * LAM[i] * u[i] * taut;
    up[i] = u[i];
    u[i] = next;
    F[i] = 0;
    if constexpr (MIC) {
      w += TOP[i] * next;
      x += TOS[i] * next;
    }
  }
  return {w, x};
}

/** The force between a stick and the head a step on: d0 how deep it would be without any, give how that eases it, Fc and dprev
 *  the force and the depth a step ago. */
inline float touch(const DrumState &S, float h, float d0, float give, float Fc, float dprev) {
  float P = 0;
  if (d0 > 0) {
    float lo = 0, hi = d0 / give;
    P = Fc > 0 && Fc < hi ? Fc : 0.5f * hi;
    for (unsigned turn = 0; turn < 30; turn++) {
      const float d = d0 - give * P, rate = (d - dprev) / h, dp = power(most(d, 1e-30f), S.pb - 1.0f);
      const float damp = most(0.0f, 1.0f + S.lb * rate), off = P - S.Kb * dp * d * damp;
      (off > 0 ? hi : lo) = P;
      float to = P - off / (1.0f + S.Kb * (S.pb * dp * damp + dp * d * S.lb / h) * give);
      if (!(to > lo && to < hi)) to = 0.5f * (lo + hi);
      const float by = size(to - P), near = 1e-6f * P + 1e-9f;
      P = to;
      if (by <= near) break;
    }
  }
  return P;
}

/** What presses a buzzing stick (mb kg, at z) to the head: the fingers, which hold it there as a spring does, so that it bounces as
 *  often low as high (its weight the hand bears); or, lifted (buzz -1), as much as its weight, the other way. */
inline float pressed(const DrumParams &P, float buzz, float z, float mb) {
  return buzz > 0 ? -float(P.buzz[1]) * z : -mb * GRAVITY;
}

/** A buzzing stick's hand: it lifts the stick once it only lies there, and has it back m off the head. */
inline void bounced(float &zb, float &vb, float &buzz, float &rest, float P, float h, float back) {
  rest = P > 0 ? rest + h : 0.0f;
  if (rest > SETTLED) buzz = -1;
  if (buzz < 0 && zb < -back) buzz = vb = 0;
}

/** A sample out of a delay line, and another in. */
inline float through(std::vector<float> &line, unsigned &at, float in) {
  const float out = line[at];
  line[at] = in;
  at = at + 1 >= line.size() ? 0 : at + 1;
  return out;
}

/** FLOOR: the bottom head is heard too, off the floor (and may have wires on it). */
template <bool FLOOR, bool BUZZ> void steps(const DrumModel &K, DrumState &S, unsigned n, float *__restrict insides, float *__restrict fronts) {
  const Modes m{K.K1.data(), K.K2.data(), K.UD.data(), K.UDH.data(), K.VOL.data(), K.LAM.data(), S.KIN.data(), S.TOP.data(), S.TOS.data(),
                S.u.data(), S.up.data(), S.F.data()};
  float *__restrict F = S.F.data(), *__restrict q = S.q.data(), *__restrict qp = S.qp.data(), *__restrict z = S.z.data();
  const float *__restrict u = S.u.data(), *__restrict val = K.val.data();
  const float *__restrict CW = K.CW.data(), *__restrict B1 = K.B1.data(), *__restrict B2 = K.B2.data(), *__restrict CUDH = K.CUDH.data(), *__restrict OUT = K.OUT.data();
  // (unsigned: an index needs no widening then)
  const auto *__restrict rowPtr = reinterpret_cast<const unsigned *>(K.rowPtr.data()), *__restrict col = reinterpret_cast<const unsigned *>(K.col.data());
  const unsigned Mb = K.Mb, M = K.M, NC = K.NC;
  const float h = float(K.h), stretch = float(K.stretch), beta[2] = {float(K.betaB * K.h * K.h), float(K.betaR * K.h * K.h)};
  const float Mm = float(K.room.Mm), Rm = float(K.room.Rm), Mf = float(K.room.Mf), Rf = float(K.room.Rf), Cf = float(K.room.Cf);
  const float mb = float(K.beaterMass), leg = float(K.P.leg), back = float(K.P.back), hand = float(K.P.buzz[2]);
  const float micKeep = float(1 / (1 + 2 * std::numbers::pi * K.P.micCut * K.h)), shade = float(1 / (1 + K.P.a / C_AIR / K.h));
  const bool wired = K.wires.has_value();
  DrumState::Moving &o = S.now;

  for (unsigned t = 0; t < n; t++) {
    // the heads as they are
    const Now batter = headNow(m, 0, Mb), reso = headNow(m, Mb, M);

    // the air in the shell, squeezed by both heads, pushes back on them
    for (unsigned k = 0; k < NC; k++) {
      float s = 0;
      for (unsigned e = rowPtr[k]; e < rowPtr[k + 1]; e++) s += val[e] * u[col[e]];
      z[k] = s;
      const float p = CW[k] * q[k] + s;
      for (unsigned e = rowPtr[k]; e < rowPtr[k + 1]; e++) F[col[e]] -= val[e] * p;
    }
    if (FLOOR && wired) wiresStep(K, S);   // and the wires push the bottom head

    // the room: a mass beside a resistance on what both heads push out together, and on each face a mass beside a
    // resistance and a spring (the resistance ~ w^4 at low frequency, rho c / area above ka ~ 1)
    const float vel[2] = {batter.U / h, reso.U / h};
    const float both = Rm * (vel[0] + vel[1] - o.UMm);
    o.UMm += h * both / Mm;
    float pr[2];
    for (unsigned a = 0; a < 2; a++) {
      const float face = Rf * (vel[a] - o.UMf[a]) + o.Qf[a] / Cf;
      o.UMf[a] += h * face / Mf;
      o.Qf[a] += h * (vel[a] - o.UMf[a]);
      pr[a] = both + face;
    }

    // how hard each head's stretching pulls it back (below); the heads a step on without that or the beater
    const auto back2 = [&](unsigned a, float G) { return 4.0f * beta[a] * G / __builtin_sqrtf(2.0f * (beta[a] * G * G + EPS)); };
    const float c[2] = {back2(0, batter.G), back2(1, reso.G)};
    Alone A = headAlone<true>(m, 0, Mb, pr[0], c[0]), R = headAlone<false>(m, Mb, M, pr[1], c[1]);

    // the beater: F = K d^p (1 + lam d'), d how far it is into the head, both at the step's end: d(F) = d0 - give F (Newton's steps,
    // kept between what is too little and what is too much), so a stiff face on a tight head cannot destabilise the step
    const float on = BUZZ && o.buzz != 0 ? pressed(K.P, o.buzz, o.zb, mb) : o.hold + o.push, d0 = o.zb + h * o.vb + h * h * on / mb - A.hit, give = A.gives + h * h / mb;
    float P = 0, P2 = 0, across = 0;
    if constexpr (BUZZ) P = touch(S, h, d0, give, o.Fc, o.dprev);
    else {   // the same as touch: here the compiler rounds it as it always has
      if (d0 > 0) {
        float lo = 0, hi = d0 / give;
        P = o.Fc > 0 && o.Fc < hi ? o.Fc : 0.5f * hi;
        for (unsigned turn = 0; turn < 30; turn++) {
          const float d = d0 - give * P, rate = (d - o.dprev) / h, dp = power(most(d, 1e-30f), S.pb - 1.0f);
          const float damp = most(0.0f, 1.0f + S.lb * rate), off = P - S.Kb * dp * d * damp;
          (off > 0 ? hi : lo) = P;
          float to = P - off / (1.0f + S.Kb * (S.pb * dp * damp + dp * d * S.lb / h) * give);
          if (!(to > lo && to < hi)) to = 0.5f * (lo + hi);
          const float by = size(to - P), near = 1e-6f * P + 1e-9f;
          P = to;
          if (by <= near) break;
        }
      }
    }
    if constexpr (BUZZ) if (o.other.buzz != 0) {   // the other hand's stick still bounces: each is in the other's way, so they take turns until they agree
      DrumState::Stick &x = o.other;
      const float *__restrict OTHER = S.OTHER.data();
      const float push = pressed(K.P, x.buzz, x.zb, mb);
      float hit = 0, gives = 0, shared = 0;
      SIDE_BY_SIDE
      for (unsigned i = 0; i < Mb; i++) {
        const float w = m.UDH[i] * OTHER[i];
        hit += OTHER[i] * F[i];
        gives += OTHER[i] * w;
        across += m.KIN[i] * w;
        shared += c[0] * m.LAM[i] * u[i] * w;
      }
      const float d2 = x.zb + h * x.vb + h * h * push / mb - hit, give2 = gives + h * h / mb;
      for (unsigned turn = 0; turn < 12; turn++) {
        const float was = P2;
        P2 = touch(S, h, d2 - across * P, give2, x.Fc, x.dprev);
        if (P2 == was) break;
        P = touch(S, h, d0 - across * P2, give, o.Fc, o.dprev);
      }
      x.Fc = P2;
      x.dprev = d2 - across * P - give2 * P2;
      x.vb += (push - P2 - (x.buzz > 0 ? least(hand, mb / h) * x.vb : 0.0f)) / mb * h;
      x.zb += x.vb * h;
      bounced(x.zb, x.vb, x.buzz, x.rest, P2, h, back);
      SIDE_BY_SIDE
      for (unsigned i = 0; i < Mb; i++) F[i] += m.UDH[i] * OTHER[i] * P2;
      A.pull += shared * P2;
    }
    o.Fc = P;
    if constexpr (BUZZ) o.dprev = d0 - across * P2 - give * P;
    else o.dprev = d0 - give * P;
    // the leg behind it takes no more in a step than the beater's motion (mb/h), and catches it back m off the head
    const float drag = o.hold > 0 ? least(150.0f, mb / h) * o.vb : BUZZ && o.buzz > 0 ? least(hand, mb / h) * o.vb : o.push > 0 ? least(leg, mb / h) * o.vb : 0.0f;
    o.vb += (on - P - drag) / mb * h;
    o.zb += o.vb * h;
    if (BUZZ && o.buzz != 0) bounced(o.zb, o.vb, o.buzz, o.rest, P, h, back);
    else if (o.hold == 0 && o.zb < -back && o.vb < 0) o.vb = 0;

    // each head's stretching: V = beta G^2, r ~ sqrt(2 V) carried as its own state, so its energy can only fall however hard it is
    // hit; the skin resists being stretched too (stretch = 1 + 2 s / h), solved with the step
    const float pull[2] = {A.pull + A.shared * P, R.pull}, ease[2] = {A.ease, R.ease};
    float taut[2];
    for (unsigned a = 0; a < 2; a++) {
      const float gy = pull[a] - o.r[a] * ease[a], by = gy / (4.0f + stretch * ease[a]);
      taut[a] = o.r[a] + stretch * by;
      o.r[a] = most(0.0f, o.r[a] + 0.5f * (gy - stretch * by * ease[a]));
    }

    // the heads as they end; the mic close over the batter
    const Heard W = headEnd<true, true>(m, 0, Mb, P, c[0], taut[0]), B = headEnd<false, FLOOR>(m, Mb, M, 0, c[1], taut[1]);
    float close = (W.w - 2.0f * S.wm1 + S.wm2) / (h * h) + (W.x - S.xm1) / h;
    S.wm2 = S.wm1, S.wm1 = W.w, S.xm1 = W.x;
    if constexpr (FLOOR) {   // the bottom head faces the floor: the same mic hears it off that, later. The wires' buzz comes to it this way
      const float below = (B.w - 2.0f * S.fm1 + S.fm2) / (h * h) + (B.x - S.fx1) / h;
      S.fm2 = S.fm1, S.fm1 = B.w, S.fx1 = B.x;
      close += through(S.floor, S.floorAt, below);
    }
    close *= S.gTop;

    // the shell's air a step on; the mic in it hears its pressure as this step found it (the two terms all but cancel: read a
    // step apart, they left a hum that grew with the step, and jumped when the rate changed)
    float pin = 0;
    SIDE_BY_SIDE
    for (unsigned k = 0; k < NC; k++) {
      const float next = B1[k] * q[k] - B2[k] * qp[k] - CUDH[k] * CW[k] * z[k];
      pin += OUT[k] * (CW[k] * q[k] + z[k]);
      qp[k] = q[k];
      q[k] = next;
    }
    // that mic's diaphragm stands on a spring and the air behind it leaks round: it loses what is slower than some 40 Hz
    const float heard = pin + close;
    float inside = heard;
    if (micKeep < 1) {
      const float y = micKeep * (o.my1 + heard - o.mx);
      inside = micKeep * (o.my2 + y - o.my1);
      o.my1 = y;
      o.my2 = inside;
    }
    o.mx = heard;

    // far in front: both heads push the air out; the near one looks away, and only its rim's share bends round the shell (shade), late
    const float near = (vel[0] - o.UnPrev) / h, far = (vel[1] - o.UfPrev) / h;
    o.UnPrev = vel[0], o.UfPrev = vel[1];
    o.round += shade * (near - o.round);
    insides[t] = inside;
    fronts[t] = S.gFront * (far + through(S.around, S.aroundAt, o.round)) + close;
  }
  settleTiny(S.u.data(), S.up.data(), M);
}

}  // namespace

void drumSteps(const DrumModel &K, DrumState &S, unsigned n, float *inside, float *front) {
  const bool floor = K.wires || K.floorDelay > 0;   // (a plain stroke's step is its own, so that buzzing ones change nothing of it)
  if (S.now.buzz != 0 || S.now.other.buzz != 0) floor ? steps<true, true>(K, S, n, inside, front) : steps<false, true>(K, S, n, inside, front);
  else floor ? steps<true, false>(K, S, n, inside, front) : steps<false, false>(K, S, n, inside, front);
}

void drumStroke(const DrumModel &K, DrumState &S, float v, float hold, bool buzz) {
  DrumState::Moving &o = S.now;
  if (o.buzz != 0 && v > 0) {   // the other hand strikes: this stick bounces on, where it was (DrumEngine::setKin)
    if (S.OTHER.size() != S.KIN.size()) S.OTHER = S.KIN;
    o.other = {o.zb, o.vb, o.dprev, o.Fc, o.buzz, o.rest};
    o.Fc = 0;
    o.zb = -1;   // (from wherever the new one is: below)
  }
  o.vb = v;
  o.hold = hold;
  if (v > 0) o.push = buzz ? 0.0f : float(K.P.foot);
  o.buzz = buzz ? 1.0f : 0.0f;
  o.rest = 0;
  float at = 0;
  const float *__restrict KIN = S.KIN.data(), *__restrict u = S.u.data();
  for (unsigned i = 0; i < K.Mb; i++) at += KIN[i] * u[i];
  // it starts at most 1 mm off the head, and never in it, wherever its ringing has it now
  o.zb = least(most(o.zb, at - 0.001f), at);
  o.dprev = o.zb - at;
}

}  // namespace resonant
