// The piano's looks between steps (its dampers, what has fallen silent) and its board as the microphones hear it: see
// piano_state.hpp. Compiled as the kernels are (runtime/CMakeLists.txt).
#include "piano_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace resonant {

namespace {
typedef float v8 __attribute__((vector_size(32)));   // (in WebAssembly, two halves)
typedef int i8 __attribute__((vector_size(32)));
constexpr float QUIET = 9e-12f;   // (3e-6 N)^2 on the bridge: an overtone under it is left out

inline float sum(v8 a) { return ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])); }
inline v8 all(float x) { return v8{x, x, x, x, x, x, x, x}; }

/** Numbers that small are slow. */
void keep(float *x, std::size_t n) {
  for (std::size_t i = 0; i < n; i++) x[i] = x[i] > 1e-20f || x[i] < -1e-20f ? x[i] : 0;
}
}  // namespace

void pianoDamp(PianoState &s, const PianoKey &k, const PianoForm &f) {
  const float down = float(k.level * k.level);
  PianoTones &x = s.tones;
  const float *__restrict w = x.w.data(), *__restrict dec = x.dec.data(), *__restrict felt = x.felt.data();
  float *__restrict k1 = x.k1.data(), *__restrict k2 = x.k2.data();
  for (unsigned i = f.at; i < f.at + f.lines * f.len; i++) {
    const float e = dec[i] + down * felt[i], d = e < 0.5f ? e : 0.5f;
    // the exact pitch and decay a step: with R = e^-d, k1 = (1 - R)^2 + 2 R (1 - cos sqrt(w^2 - d^2)), k2 = 1 - R^2
    const float less = d * (1 - d / 2 * (1 - d / 3 * (1 - d / 4 * (1 - d / 5 * (1 - d / 6))))), y = w[i] * w[i] - d * d;
    float ver = 1;
    for (const float q : {380.f, 306.f, 240.f, 182.f, 132.f, 90.f, 56.f, 30.f, 12.f}) ver = 1 - y / q * ver;
    k1[i] = less * less + (1 - less) * y * ver;
    k2[i] = less * (2 - less);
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
  PianoTones &x = s.tones;
  for (PianoKey &k : s.keys) {
    PianoForm &f = k.f();
    if (double(s.t - k.hit) > 0.25 * s.fs && double(s.t - s.last) > 0.05 * s.fs && f.act) {   // (once the strings have caught the blow)
      unsigned top = 0;
      for (unsigned l = 0; l < f.lines; l++)
        for (unsigned i = f.act; i > top; i -= 8) {
          float most = 0;
          for (unsigned j = f.at + l * f.len + i - 8; j < f.at + l * f.len + i; j++)   // (k1: (w h)^2, near enough)
            most = std::max(most, x.pull[j] * x.pull[j] * (x.u[j] * x.u[j] + x.v[j] * x.v[j] / (x.k1[j] + 1e-30f)));
          if (most > QUIET) {
            top = i;
            break;
          }
        }
      for (unsigned l = 0; l < f.lines; l++) {
        const auto at = std::ptrdiff_t(f.at + l * f.len);
        std::fill(x.u.begin() + at + top, x.u.begin() + at + f.act, 0.f);
        std::fill(x.v.begin() + at + top, x.v.begin() + at + f.act, 0.f);
      }
      f.act = top;
    }
    if (k.now == 1 && !f.act && !k.held) {
      k.now = 0;
      PianoForm &g = k.f();
      std::fill_n(x.u.begin() + g.at, g.len, 0.f);
      std::fill_n(x.v.begin() + g.at, g.len, 0.f);
      g.act = 0;
      pianoDamp(s, k, g);
      lumped = true;
    }
    const PianoForm &g = k.f();
    if (k.now && k.loud && double(s.t - k.hit) > 0.1 * s.fs) {   // what stretches it goes with the square: gone long before the note
      float a = 0;
      for (unsigned c = 0; c < k.strings; c++)
        for (unsigned i = g.at + 2 * c * g.len; i < g.at + 2 * c * g.len + std::min(g.act, PIANO_STRETCH); i++) a += x.kn[i] * x.u[i] * x.kn[i] * x.u[i];
      if (k.EA * s.lever * 0.25 * k.norm2 * a < 1e-5) k.loud = false;
    }
    for (unsigned l = 0; l < g.lines; l++) {
      keep(&x.u[g.at + l * g.len], g.act);
      keep(&x.v[g.at + l * g.len], g.act);
    }
  }
  keep(s.plate.q.data(), s.plate.q.size());
  keep(s.plate.r.data(), s.plate.r.size());
  return lumped;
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
