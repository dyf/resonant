// The piano's inner loops: see piano_step.hpp. Compiled as the kernels are (runtime/CMakeLists.txt).
#include "piano_step.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace resonant {

namespace {
typedef int i8 __attribute__((vector_size(32)));
constexpr unsigned N = PIANO_NODES, J = PIANO_LONG, B = 8;
constexpr float QUIET = 9e-12f;   // (3e-6 N)^2 on the bridge: an overtone under it is left out

inline float sum(v8 a) { return ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])); }
inline v8 all(float x) { return v8{x, x, x, x, x, x, x, x}; }
inline v8 kept(v8 x) { return (v8)((i8)x & ((x > 1e-20f) | (x < -1e-20f))); }   // (numbers that small are slow)

/** The last step's end: what the bridges' move leaves the strings. */
void settle(PianoState &s, const float *moved) {
  for (std::size_t a = 0; a < s.keys.size(); a++) {
    const PianoForm &f = s.keys[a].f();
    const v8 y = all(moved[a]);
    for (unsigned l = 0; l < f.lines; l++) {
      Tone *x = &s.tones[f.at + l * f.blocks];
      for (unsigned i = 0; i < f.act; i++) {
        x[i].v -= x[i].c * y;
        x[i].u += x[i].v;
      }
    }
  }
}

/** The felt's push on each string it touches this step: it falls as it pushes, and one hammer pushes them all. */
void squeeze(const PianoState &s, const PianoKey &k, PianoHammer &m, const double *now, const double *next, const double *gives, double heavy) {
  const unsigned S = k.struck;
  for (unsigned turn = 0; turn < (S > 1 ? 6 : 1); turn++) {
    double most = 0, moved = 0;
    for (unsigned a = 0; a < S; a++) {
      double rest = 0;
      for (unsigned o = 0; o < S; o++)
        if (o != a) rest += m.f[o];
      const double free = next[a] - heavy * rest, was = m.f[a];
      double lo = 0, hi = std::max(0.0, (free + now[a]) / gives[a]), F = std::min(was, hi);   // at hi the felt is no longer squeezed
      if (hi <= 1e-6) F = 0;
      else
        for (int i = 0; i < 30; i++) {   // Newton's steps, kept between what is too little and what is too much
          const double d = free - gives[a] * F, half = 0.5 * (d + now[a]), rate = 1 + s.feltLoss * (d - now[a]) / s.h;
          double push = 0, slope = 0;
          if (half > 0 && rate > 0) {
            const double x = k.K * pianoPow(half, k.p);
            push = x * rate;
            slope = -gives[a] * (0.5 * k.p * push / half + x * s.feltLoss / s.h);
          }
          if (push > F) lo = F;
          else hi = F;
          double to = F - (push - F) / (slope - 1);
          if (!(to > lo && to < hi)) to = 0.5 * (lo + hi);
          const double by = std::fabs(to - F);
          F = to;
          if (by < 1e-7 + 1e-6 * F) break;
        }
      m.f[a] = F;
      most = std::max(most, F);
      moved = std::max(moved, std::fabs(F - was));
    }
    if (moved < 1e-6 + 1e-5 * most) break;
  }
}
}  // namespace

void pianoDamp(PianoState &s, const PianoKey &k, const PianoForm &f) {
  const v8 down = all(float(k.level * k.level)), one = all(1.f);
  for (unsigned i = f.at; i < f.at + f.lines * f.blocks; i++) {
    const Blow &b = s.blows[i];
    v8 d = b.dec + down * b.felt;
    d = (v8)(((i8)d & (d < 0.5f)) | ((i8)all(0.5f) & (d >= 0.5f)));
    // the exact pitch and decay a step: with R = e^-d, k1 = (1 - R)^2 + 2 R (1 - cos sqrt(w^2 - d^2)), k2 = 1 - R^2
    const v8 less = d * (one - d / 2 * (one - d / 3 * (one - d / 4 * (one - d / 5 * (one - d / 6))))), x = b.w * b.w - d * d;
    v8 ver = one;
    for (const float q : {380.f, 306.f, 240.f, 182.f, 132.f, 90.f, 56.f, 30.f, 12.f}) ver = one - x / q * ver;
    s.tones[i].k1 = less * less + (one - less) * x * ver;
    s.tones[i].k2 = less * (one + one - less);
  }
}

bool pianoLook(PianoState &s) {
  const double fall = PIANO_EVERY * s.h / s.land;
  bool lumped = false;
  for (PianoKey &k : s.keys)
    if (k.damped) {
      const double to = k.held || k.kept ? 0 : 1 - s.up;
      if (k.level == to) continue;
      k.level = to < k.level ? to : std::min(to, k.level + fall);   // lifted at once; it lands softly
      pianoDamp(s, k, k.f());
    }
  if (s.t % 256) return false;
  for (PianoKey &k : s.keys) {
    PianoForm &f = k.f();
    if (double(s.t - k.hit) > 0.25 * s.fs && double(s.t - s.last) > 0.05 * s.fs && f.act) {   // (once the strings have caught the blow)
      unsigned top = 0;
      for (unsigned l = 0; l < f.lines; l++)
        for (unsigned i = f.act; i-- > top;) {
          const Tone &x = s.tones[f.at + l * f.blocks + i];
          const v8 a = s.blows[f.at + l * f.blocks + i].pull, e = a * a * (x.u * x.u + x.v * x.v / (x.k1 + 1e-30f));   // (k1: (w h)^2, near enough)
          float most = 0;
          for (unsigned j = 0; j < B; j++) most = std::max(most, e[j]);
          if (most > QUIET) {
            top = i + 1;
            break;
          }
        }
      for (unsigned l = 0; l < f.lines; l++)
        for (unsigned i = top; i < f.act; i++) s.tones[f.at + l * f.blocks + i].u = s.tones[f.at + l * f.blocks + i].v = all(0.f);
      f.act = top;
    }
    if (k.now == 1 && !f.act && !k.held) {
      k.now = 0;
      PianoForm &g = k.f();
      for (unsigned i = g.at; i < g.at + g.blocks; i++) s.tones[i].u = s.tones[i].v = all(0.f);
      g.act = 0;
      pianoDamp(s, k, g);
      lumped = true;
    }
    for (unsigned l = 0; l < k.f().lines; l++)
      for (unsigned i = 0; i < k.f().act; i++) {
        Tone &x = s.tones[k.f().at + l * k.f().blocks + i];
        x.u = kept(x.u);
        x.v = kept(x.v);
      }
  }
  for (Plate &p : s.plate) {
    p.q = kept(p.q);
    p.r = kept(p.r);
  }
  return lumped;
}

void pianoSteps(PianoState &s, unsigned n, float *mid, float *side) {
  const double h = s.h, h2 = h * h;
  const std::size_t K = s.keys.size(), Q = s.plate.size();
  float moved[2 * 88] = {0};
  double own[2 * 88];
  const v8 none = all(0.f);
  Plate *const p = s.plate.data();
  for (unsigned t = 0; t < n; t++, s.t++) {
    double pull[N] = {0}, F[N] = {0}, Y[N], Y2[N];
    // each overtone alone, and its line's pull
    const v8 go = all(t ? 1.f : 0.f);
    for (std::size_t a = 0; a < K; a++) {
      const PianoForm &f = s.keys[a].f();
      const v8 y = all(moved[a]);
      v8 got = none;
      for (unsigned l = 0; l < f.lines; l++) {
        Tone *x = &s.tones[f.at + l * f.blocks];
        for (unsigned i = 0; i < f.act; i++) {   // the last step's end (settle), this one's start
          const v8 c = x[i].c, v = x[i].v - c * y, u = x[i].u + v * go, d = -x[i].k1 * u - x[i].k2 * v;
          x[i].u = u;
          x[i].v = v + d;
          got += c * d;
        }
      }
      own[a] = f.act ? sum(got) : 0;
    }
    bool pushed = false;
    for (PianoHammer &m : s.hammers) {
      PianoKey &k = s.keys[m.key];
      const PianoForm &f = k.form[1];
      const std::int64_t since = s.t - m.t0;
      double Fs = 0;
      if (m.on) {
        double most = -1, now[3], next[3], gives[3];
        const double heavy = h2 / k.kg;
        for (unsigned a = 0; a < k.struck; a++) {   // the squeeze now, what it would be next without a push, and how a push eases it
          v8 us = none, un = none;
          const unsigned z = f.at + 2 * a * f.blocks;
          for (unsigned i = 0; i < f.act; i++) {
            us += s.blows[z + i].hit * s.tones[z + i].u;
            un += s.blows[z + i].hit * s.tones[z + i].v;
          }
          const double x = sum(us);
          now[a] = m.head - x;
          next[a] = m.head + m.vh - x - sum(un);
          gives[a] = k.gs[a] + heavy;
          most = std::max(most, now[a]);
        }
        squeeze(s, k, m, now, next, gives, heavy);
        for (unsigned a = 0; a < k.struck; a++)
          if (m.f[a] > 1e-6) {
            const v8 ff = all(float(m.f[a]));
            Fs += m.f[a];
            const unsigned z = f.at + 2 * a * f.blocks;
            for (unsigned i = z; i < z + 2 * f.blocks; i++) s.tones[i].v += s.blows[i].sh * ff;
            own[m.key] += m.f[a] * (k.cs[2 * a] + k.cs[2 * a + 1]);
          }
        m.vh -= h2 * Fs / k.kg;
        m.head += m.vh;
        if (m.vh < 0 && most < -2e-3) m.on = false;
      }
      const float knock = since < std::int64_t(s.knock.size()) ? float(s.knock[std::size_t(since)] * m.speed) : 0, ff = float(Fs);
      if (knock != 0 || ff != 0) {
        if (!pushed) std::fill(s.push.begin(), s.push.end(), none);
        pushed = true;
        for (std::size_t i = 0; i < Q; i++) s.push[i] += s.knockOn[i] * all(knock) + k.frame[i] * all(ff);
      }
    }
    for (std::size_t a = 0; a < K; a++) {
      PianoKey &k = s.keys[a];
      pull[k.node] += k.share * own[a];
      pull[k.node + 1] += (1 - k.share) * own[a];
      if (!k.now || !k.loud || s.lever == 0) continue;
      // the strings stretch as they swing, and pull lengthwise: twice their slopes' products
      const PianoForm &f = k.f();
      const unsigned M = std::min(f.act, 12u);
      double Fl = 0, most = 0;
      for (unsigned c = 0; c < k.strings; c++) {
        float b[13 * B + J] = {0};
        const unsigned z = f.at + 2 * c * f.blocks;
        v8 c0 = none;
        for (unsigned i = 0; i < M; i++) {
          const v8 x = s.blows[z + i].kn * s.tones[z + i].u;
          std::memcpy(b + i * B, &x, sizeof x);
          c0 += x * x;
        }
        double g = 0.25 * sum(c0) * k.norm2;
        most += g;
        for (unsigned j = 1; j <= J; j++) {
          v8 zz = none;
          float ee = 0;
          for (unsigned i = 0; i < M; i++) {
            v8 x, y;
            std::memcpy(&x, b + i * B, sizeof x);
            std::memcpy(&y, b + i * B + j, sizeof y);
            zz += x * y;
          }
          for (unsigned i = 0; i + 1 < j; i++) ee += b[i] * b[j - 2 - i];
          const double Cj = k.norm2 * (sum(zz) + 0.5 * ee), kk = j * k.k0;
          const auto &o = k.along[j - 1];
          double &q = k.gl[c][j - 1], &v = k.vl[c][j - 1];
          v += -o[0] * q - o[1] * v - o[2] * kk * Cj;
          g += (j & 1 ? -1 : 1) * (kk * q + 0.5 * Cj);
          q += v;
        }
        Fl += k.EA * g;
      }
      if (double(s.t - k.hit) > 0.1 * s.fs && k.EA * s.lever * most < 1e-5) k.loud = false;   // (it goes with the square: gone long before the note)
      F[k.node] += s.lever * Fl * k.share;
      F[k.node + 1] += s.lever * Fl * (1 - k.share);
    }
    // the board alone, then the bridges: what they do together, by the system inverted (PianoEngine::join)
    v8 ys[N];
    for (v8 &y : ys) y = none;
    for (std::size_t i = 0; i < Q; i++) {
      v8 d = -p[i].k1 * p[i].q - p[i].k2 * p[i].r;
      if (pushed) d += s.push[i];
      p[i].r += d;
      const v8 *x = &s.ph[i * N];
      for (unsigned a = 0; a < N; a++) ys[a] += x[a] * d;
    }
    double R[N];
    for (unsigned a = 0; a < N; a++) {
      Y[a] = sum(ys[a]);
      for (unsigned d = 0; d < N; d++) Y[a] += s.Phi[a * N + d] * F[d];
      R[a] = Y[a];
      for (unsigned d = 0; d < N; d++) R[a] -= s.Phi[a * N + d] * pull[d] / h2;
    }
    for (unsigned a = 0; a < N; a++) {
      Y2[a] = 0;
      for (unsigned d = 0; d < N; d++) Y2[a] += s.inv[a * N + d] * R[d];
    }
    v8 fs[N];
    for (unsigned a = 0; a < N; a++) {
      double z = pull[a];
      for (unsigned d = 0; d < N; d++) z += s.S[a * N + d] * Y2[d];
      fs[a] = all(float(F[a] - z / h2));
    }
    v8 M = none, D = none, m2 = none, d2 = none;
    for (std::size_t i = 0; i < Q; i++) {
      const v8 *x = &s.pg[i * N];
      v8 r = p[i].r;
      for (unsigned a = 0; a < N; a++) r += x[a] * fs[a];
      p[i].r = r;
      p[i].q += r;
      M += p[i].Mb * r;
      D += p[i].Sb * r;
      m2 += p[i].Ma * r;   // (the speed's change: this sum less the last step's)
      d2 += p[i].Sa * r;
    }
    const double nowM = sum(m2), nowS = sum(d2);
    mid[t] = float((sum(M) + nowM - s.wasM) / h2);
    side[t] = float((sum(D) + nowS - s.wasS) / h2);
    s.wasM = nowM;
    s.wasS = nowS;
    for (std::size_t a = 0; a < K; a++) moved[a] = float(s.keys[a].share * Y2[s.keys[a].node] + (1 - s.keys[a].share) * Y2[s.keys[a].node + 1]);
  }
  settle(s, moved);
}

void pianoHeard(unsigned n, const float *w, const float *sx, const float *sy, const float *dist, const float *round, float *re, float *im) {
  constexpr unsigned G = 40;
  const v8 one = all(1.f);
  // e^-ix at x = turns * 2 pi
  const auto wave = [&](v8 turns, v8 &c, v8 &s) {
    const v8 x = (turns - __builtin_convertvector(__builtin_convertvector(turns + 0.5f, i8), v8)) * 6.283185307f, q = x * x;   // (turns >= 0)
    c = one;
    for (const float d : {182.f, 132.f, 90.f, 56.f, 30.f, 12.f, 2.f}) c = one - q / d * c;
    s = one;
    for (const float d : {210.f, 156.f, 110.f, 72.f, 42.f, 20.f, 6.f}) s = one - q / d * s;
    s *= x;
  };
  for (unsigned m = 0; m < n; m++) {
    const v8 k = all(w[m] / float(6.283185307 * 343));
    double a = 0, b = 0;
    for (unsigned x = 0; x < G; x++) {
      v8 A = all(0.f), Bb = all(0.f);
      for (unsigned y = 0; y < G; y += 8) {
        v8 d, o, sh, c1, s1, c2, s2;
        std::memcpy(&d, dist + x * G + y, sizeof d);
        std::memcpy(&o, round + x * G + y, sizeof o);
        std::memcpy(&sh, sy + m * G + y, sizeof sh);
        wave(k * d, c1, s1);
        wave(k * o, c2, s2);
        A += sh * (c1 / d - c2 / o);
        Bb -= sh * (s1 / d - s2 / o);
      }
      a += sx[m * G + x] * sum(A);
      b += sx[m * G + x] * sum(Bb);
    }
    re[m] = float(a);
    im[m] = float(b);
  }
}

}  // namespace resonant
