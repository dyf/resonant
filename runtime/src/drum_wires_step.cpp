// The snare's wires on its bottom head, a step on (drum_wires.cpp wireModel has their numbers). WIRES strings of POINTS points, their
// ends held past the head by the strainer. A point that would end the step beyond the head is pushed back: force = touch x depth +
// its loss, never a pull, all of them at the step's end together, since a push at one point moves the head under the rest. That is
// solved in PASSES passes, each stepping every force towards what its own depth asks (GS: small enough steps to settle), then on
// again by a share of the way it came (MOMENTUM, pass by pass): 5 such passes come as near as 12 plain ones. These shares stop every
// shape short of its true force: one that passes it (0.7 each time did, by up to 14%) can put energy in, and the drum at rest
// whistled faintly at 10.6 kHz for ever.
//
// Four classes of shapes serve a quarter of the points: +x +y, -x +y, +x -y, -x -y. The head at the points, and the pushes on it, go
// through NV combinations of the rows (WV), which say all of them. The loops are laid out by hand: a row's points are whole vectors
// (ROW), and sums over the shapes are taken half a row at a time. In the page at 6 kHz the solve is about half of the work; at 17 kHz
// more than half is the shapes at the points and back (sums, pushes), all of whose table counts: no part of it is small enough to skip.
#include <utility>

#include "drum_state.hpp"
#include "step.hpp"

namespace resonant {

namespace {

constexpr unsigned HW = WIRES / 2, HP = POINTS / 2, HALF = HP / 2, ROW = 4 * ((HP + 3) / 4), QR = HW * ROW, SPAN = POINTS + 2;
constexpr unsigned CLASSES = 4, NV_MOST = HW;   // the combinations of the rows: no more than there are
constexpr float MOMENTUM[] = {1.0f, 0.0f, 0.4f, 1.0f, 0.0f};
constexpr unsigned PASSES = sizeof(MOMENTUM) / sizeof(MOMENTUM[0]);
/** A few points at once, as many as the CPU takes in one go. The solve is written in these: left to itself, clang takes the forces a
 *  point at a time in WebAssembly. */
#ifdef __AVX__
constexpr unsigned LANES = 8;
#else
constexpr unsigned LANES = 4;
#endif
typedef float Lanes __attribute__((vector_size(LANES * sizeof(float))));
inline Lanes lanes(const float *p) {
  Lanes x;
  __builtin_memcpy(&x, p, sizeof x);
  return x;
}
inline void lanes(float *p, Lanes x) { __builtin_memcpy(p, &x, sizeof x); }
static_assert(ROW % LANES == 0 && HP % 2 == 0 && HW % 2 == 0);
constexpr unsigned ACROSS = ROW / LANES;   // vectors a row
using Quarters = float[CLASSES][QR];   // a quarter's points, by class of shape or by which quarter

/** The points' rows from their combinations: compiled for each number of them there is, half as long again if not. (Rows of HP are
 *  read and written ROW at a time, in order: what is past a row's end is the next one's, or nobody's.) */
template <unsigned FIXED> inline void spreadBy(unsigned any, float *__restrict o, const float *__restrict V, const float *__restrict I) {
  const unsigned NV = FIXED ? FIXED : any;
  for (unsigned l = 0; l < HW; l++, V += NV, o += ROW)
    for (unsigned r = 0; r < ROW; r += LANES) {
      Lanes s{};
      for (unsigned v = 0; v < NV; v++) s += V[v] * lanes(I + v * HP + r);
      lanes(o + r, s);
    }
}
/** And back: the combinations from the points' rows. */
template <unsigned FIXED> inline void gatherBy(unsigned any, float *__restrict o, const float *__restrict V, const float *__restrict I) {
  const unsigned NV = FIXED ? FIXED : any;
  for (unsigned v = 0; v < NV; v++)
    for (unsigned r = 0; r < ROW; r += LANES) {
      Lanes a{}, b{};   // (two sums side by side: neither waits for the other)
      for (unsigned l = 0; l < HW; l += 2) {
        a += V[l * NV + v] * lanes(I + l * ROW + r);
        b += V[(l + 1) * NV + v] * lanes(I + (l + 1) * ROW + r);
      }
      lanes(o + v * HP + r, a + b);
    }
}
/** Either, by how many combinations there are. */
template <class F> inline void byCount(unsigned NV, const F &f) {
  switch (NV) {
    case 3: return f.template operator()<3>();
    case 4: return f.template operator()<4>();
    case 5: return f.template operator()<5>();
    case 6: return f.template operator()<6>();
    case 7: return f.template operator()<7>();
    default: return f.template operator()<0>();
  }
}
__attribute__((noinline)) void spread(unsigned NV, float *__restrict o, const float *__restrict V, const float *__restrict I) {
  byCount(NV, [&]<unsigned N>() { spreadBy<N>(NV, o, V, I); });
}
__attribute__((noinline)) void gather(unsigned NV, float *__restrict o, const float *__restrict V, const float *__restrict I) {
  byCount(NV, [&]<unsigned N>() { gatherBy<N>(NV, o, V, I); });
}
/** How far the pushes p at a row's points move them (G's rows are RP apart). */
inline void within(float *__restrict o, const float *__restrict G, const float *__restrict p, unsigned RP) {
  Lanes a[ACROSS] = {}, b[ACROSS] = {};
  for (unsigned r = 0; r < HP; r += 2, G += 2 * RP)
    for (unsigned j = 0; j < ACROSS; j++) {
      a[j] += p[r] * lanes(G + j * LANES);
      b[j] += p[r + 1] * lanes(G + RP + j * LANES);
    }
  for (unsigned j = 0; j < ACROSS; j++) lanes(o + j * LANES, a[j] + b[j]);
}

/** Sums over the classes at the four mirrored points, and back (the same). */
inline void four(Quarters &__restrict o, const Quarters &__restrict i) {
  for (unsigned q = 0; q < QR; q++) {
    const float ab = i[0][q] + i[1][q], am = i[0][q] - i[1][q], cd = i[2][q] + i[3][q], cm = i[2][q] - i[3][q];
    o[0][q] = ab + cd;
    o[1][q] = am + cm;
    o[2][q] = ab - cd;
    o[3][q] = am - cm;
  }
}

/** Every point of the wires: f(which quarter, its place in it, the wire, the point along it, up from the middle or down from it),
 *  which touches no other point. */
template <class F> inline void eachPoint(const F &f) {
  for (unsigned e = 0; e < CLASSES; e++)
    for (unsigned l = 0; l < HW; l++) {
      const unsigned w = 2 * l + e / 2, q = l * ROW;
      if (e % 2) {
        SIDE_BY_SIDE
        for (unsigned r = 0; r < HP; r++) f(e, q + r, w, HP - 1 - r);
      } else {
        SIDE_BY_SIDE
        for (unsigned r = 0; r < HP; r++) f(e, q + r, w, HP + r);
      }
    }
}

/** Half a row of sums over N shapes at once: o[j] = sum of A[j][i] e[i]. (A pointer a row, so that the loop counts one index.) */
template <unsigned... J> inline void sums(std::integer_sequence<unsigned, J...>, float *__restrict o, const float *__restrict A, const float *__restrict e, unsigned N) {
  const float *const a[HALF] = {A + J * N...};
  float s[HALF] = {};
  SIDE_BY_SIDE
  for (unsigned i = 0; i < N; i++) ((s[J] += a[J][i] * e[i]), ...);
  ((o[J] = s[J]), ...);
}
/** Half a row of pushes on N shapes at once: o[i] += sum of A[j][i] p[j]. */
template <unsigned... J> inline void pushes(std::integer_sequence<unsigned, J...>, float *__restrict o, const float *__restrict A, const float *__restrict p, unsigned N) {
  const float *const a[HALF] = {A + J * N...}, f[HALF] = {p[J]...};
  SIDE_BY_SIDE
  for (unsigned i = 0; i < N; i++) o[i] += ((a[J][i] * f[J]) + ...);
}
using Half = std::make_integer_sequence<unsigned, HALF>;

}  // namespace

void wiresStep(const DrumModel &K, DrumState &S) {
  const WireModel &W = *K.wires;
  const unsigned NV = W.NV, RP = NV * HP, first = K.Mb, last = K.M;
  const float *WV = W.WV.data(), *FQ = W.FQ.data(), *GG = W.GG.data(), *__restrict GS = W.GS.data();
  const float im = float(W.im), kc = float(W.kc), dck = float(W.dck), bend = float(W.wbend);
  float *__restrict w0 = S.w0.data(), *__restrict w1 = S.w1.data(), *__restrict wd = S.wd.data();

  // each wire's own step: free of the head
  float wn[WIRES * SPAN];
  const float s = float(W.wloss) + S.still, is = 1.0f / (1.0f + s);
  for (unsigned w = 0; w < WIRES; w++) {
    const float *__restrict x = w0 + w * SPAN, *__restrict y = w1 + w * SPAN, g = W.wc[w];
    float *__restrict z = wn + w * SPAN;
    z[0] = z[SPAN - 1] = W.wp[w];
    for (unsigned k = 1; k <= POINTS; k++) {
      const float L = x[k - 1] - 2.0f * x[k] + x[k + 1], P = y[k - 1] - 2.0f * y[k] + y[k + 1];
      z[k] = (2.0f * x[k] - (1.0f - s) * y[k] + g * L + bend * (L - P)) * is;
    }
  }

  // where the head goes without them, at the quarter's points, class by class: NV rows, spread over the wires.
  // (what is past a row's end is far off the head)
  const unsigned ends[CLASSES + 1] = {first, W.ends[0], W.ends[1], W.ends[2], last};
  float eu[WIRED_MOST], hr[NV_MOST * HP + ROW] = {}, pr[CLASSES][NV_MOST * HP + ROW];
  {
    const float *__restrict u = S.u.data(), *__restrict up = S.up.data(), *__restrict K1 = K.K1.data(), *__restrict K2 = K.K2.data();
    SIDE_BY_SIDE
    for (unsigned i = first; i < last; i++) eu[i - first] = modeStep(u[i], up[i], K1[i], K2[i], 0.0f);
  }
  Quarters hc, hd, de, wq;
  for (unsigned g = 0; g < CLASSES; g++) {
    const unsigned N = ends[g + 1] - ends[g], at = ends[g] - first;
    for (unsigned q = 0; q < RP; q += HALF) sums(Half{}, hr + q, FQ + at * RP + q * N, eu + at, N);
    spread(NV, hc[g], WV + g * HW * NV, hr);
  }
  four(hd, hc);
  for (unsigned e = 0; e < CLASSES; e++)
    for (unsigned l = 0; l < HW; l++)
      for (unsigned r = HP; r < ROW; r++) de[e][l * ROW + r] = -1.0f, wq[e][l * ROW + r] = 0;
  eachPoint([&](unsigned e, unsigned q, unsigned w, unsigned k) {
    de[e][q] = wn[w * SPAN + k + 1] - hd[e][q];
    wq[e][q] = dck * wd[w * POINTS + k];
  });
  float deepest = 0;
  for (unsigned e = 0; e < CLASSES; e++)
    for (unsigned q = 0; q < QR; q++) deepest = most(deepest, de[e][q]);

  if (deepest > 0) {
    const float kk = kc + dck;
    Quarters ff = {}, fo = {}, pc, gf;   // the forces, as they were a pass ago; by class; and how far they move the head
    float st[QR], off[CLASSES][NV_MOST * HP];
    for (unsigned q = 0; q < QR; q++) st[q] = 1.0f / (1.0f + kk * (im + GS[q]));
    for (unsigned pass = 0; pass < PASSES; pass++) {
      // (no force yet in the first pass. A combination of rows moves hardly any but itself, 7% at most: the others' share is worked
      // out once, in the last pass but one, and kept for the last)
      if (pass) {
        const bool work = pass == PASSES - 2, use = pass >= PASSES - 2;
        four(pc, ff);
        for (unsigned g = 0; g < CLASSES; g++) {
          const float *G = GG + g * RP * RP, *V = WV + g * HW * NV;
          float *__restrict p = pr[g], *__restrict o = off[g];
          gather(NV, p, V, pc[g]);
          if (work) {
            for (unsigned q = 0; q < RP; q++) o[q] = 0;
            for (unsigned r = 0; r < RP; r += HALF) pushes(Half{}, o, G + r * RP, p + r, RP);
          }
          for (unsigned v = 0; v < NV; v++) {
            float own[ROW];
            within(own, G + v * HP * (RP + 1), p + v * HP, RP);
            if (work)
              for (unsigned j = 0; j < HP; j++) o[v * HP + j] -= own[j];
            for (unsigned j = 0; j < HP; j++) hr[v * HP + j] = own[j] + (use ? o[v * HP + j] : 0.0f);
          }
          spread(NV, gf[g], V, hr);
        }
        four(hd, gf);
      } else {
        for (auto &e : hd)
          for (float &x : e) x = 0;
      }
      const float on = MOMENTUM[pass];
      for (unsigned e = 0; e < CLASSES; e++)
        for (unsigned q = 0; q < QR; q += LANES) {
          const Lanes f = lanes(ff[e] + q), d = lanes(de[e] + q) - im * f - lanes(hd[e] + q), none{};
          const Lanes pull = kk * d - lanes(wq[e] + q), want = d > none ? pull : none;
          const Lanes to = f + (want - f) * lanes(st + q), next = to > none ? to : none, past = next + on * (next - lanes(fo[e] + q));
          lanes(ff[e] + q, past > none ? past : none);
          lanes(fo[e] + q, next);
        }
    }
    eachPoint([&](unsigned e, unsigned q, unsigned w, unsigned k) {
      wn[w * SPAN + k + 1] -= im * ff[e][q];
      wd[w * POINTS + k] = de[e][q] - im * ff[e][q] - hd[e][q];
    });
    four(pc, ff);
    for (unsigned g = 0; g < CLASSES; g++) {
      const unsigned N = ends[g + 1] - ends[g];
      gather(NV, pr[g], WV + g * HW * NV, pc[g]);
      for (unsigned q = 0; q < RP; q += HALF) pushes(Half{}, S.F.data() + ends[g], FQ + (ends[g] - first) * RP + q * N, pr[g] + q, N);
    }
  } else {
    eachPoint([&](unsigned e, unsigned q, unsigned w, unsigned k) { wd[w * POINTS + k] = de[e][q]; });
  }
  for (unsigned k = 0; k < WIRES * SPAN; k++) {
    w1[k] = w0[k];
    w0[k] = wn[k];
  }
}

}  // namespace resonant
