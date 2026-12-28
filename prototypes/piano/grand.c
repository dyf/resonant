// A whole piano: every string on the bridges, keys struck, held and let go, dampers and the pedal.
// The strings are as in note.c (modes of a string held at both ends, plus the straight line that follows the bridge). The
// bridges are a row of nodes on the plate, straight between them; a key's strings pull on the two nodes beside them, by
// how near each is, so the join is one small linear system a step, inverted once, and it never adds energy.
#include <malloc.h>
#ifndef _WIN32
#define _aligned_malloc(n, a) aligned_alloc(a, ((n) + (a) - 1) / (a) * (a))
#define _aligned_free free
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define J 8
#define EVERY 64   // steps between looks at the dampers

typedef struct {
  int keys, nodes, plate, events, knocks, steps, skip, moves;
  double h, loss, lever, decl, land, kg;     // land: s a damper takes to settle
  // a key: first mode, modes a line, lines (2 a struck string: up and down, sideways; or 1 for all its strings together), strings
  const int *first, *each, *lines, *strings, *na;
  const double *wa;                      // share of node na (the rest is na + 1's)
  const double *w, *dec, *felt, *hit, *c;   // each mode
  const double *slack;                   // each key
  const double *kn, *norm2, *EA, *mu, *kl, *wl;   // kn: each mode of the key's first line; kl, wl: J a key
  const double *Mh, *K, *p;              // each key's hammer
  const double *wq, *decq, *phi, *phk, *phf, *raL, *rbL, *raR, *rbR;   // phi: nodes x plate; phf: keys x plate
  // what is played, by step: strikes (kind 0: key, m/s), keys let go (1) and held (2)
  const int *at, *kind, *key;
  const double *vel, *knock;             // knock: N at 1 m/s, from the strike on
  const double *pedal;                   // one value (0 up, 1 down) every EVERY steps
  float *out;
} Piano;

#define B 8
typedef float v8 __attribute__((vector_size(32)));   // two halves in WebAssembly
#define ALL(x) ((v8){x, x, x, x, x, x, x, x})
static float sum8(v8 a) { return ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])); }
static void *room(size_t n) { n = (n + 127) / 64 * 64; void *b = _aligned_malloc(n, 64); memset(b, 0, n); return b; }
typedef struct { v8 u, v, k1, k2, c; } Tone;          // eight overtones of one line
typedef struct { v8 hit, sh, kn; } Blow;              // the same eight as the hammer and the string's stretch see them
typedef struct { v8 q, r, k1, k2, La, Lb, Ra, Rb; } Plate;

static void osc(double w, double dec, double h, float *k1, float *k2, double *g) {   // exact frequency and decay
  const double R = exp(-dec * h), d = w * w - dec * dec, A = 2 * R * (d >= 0 ? cos(sqrt(d) * h) : cosh(sqrt(-d) * h)), E = R * R;
  *k1 = (float)(1 + E - A); *k2 = (float)(1 - E); *g = h * h * R;
}

typedef struct { int key, on; long t0; double head, vh, comp[3], v0; } Hammer;

API int play(const Piano *P) {
  const int Kn = P->keys, G = P->nodes, Q = P->plate, QB = (Q + B - 1) / B;
  const double h = P->h, h2 = h * h;
  int *full = malloc(4 * Kn), *act = malloc(4 * Kn), *nl = malloc(4 * Kn), *bo = malloc(4 * (Kn + 1)), *n1 = malloc(4 * Kn), *loud = calloc(Kn, 4);
  bo[0] = 0;
  for (int k = 0; k < Kn; k++) {
    nl[k] = P->lines[k] > 1 ? 2 * P->strings[k] : 1;
    n1[k] = (P->first[k + 1] - P->first[k]) / nl[k];
    act[k] = full[k] = (n1[k] + B - 1) / B;
    bo[k + 1] = bo[k] + nl[k] * full[k];
  }
  Tone *T = room(sizeof(Tone) * bo[Kn]);
  Blow *W = room(sizeof(Blow) * bo[Kn]);
  v8 *pulls = room(sizeof(v8) * bo[Kn]);
  Plate *p = room(sizeof(Plate) * QB);
  v8 *ph = room(sizeof(v8) * QB * G), *pg = room(sizeof(v8) * QB * G), *pf = room(sizeof(v8) * QB * Kn), *pk = room(sizeof(v8) * QB), *aq = room(sizeof(v8) * QB);   // ph, pg: a block's nodes side by side
  double *level = malloc(8 * Kn), *held = calloc(Kn, 8), g;
  double *Phi = calloc(G * G, 8), *A = calloc(2 * G * G, 8), *S = calloc(G * G, 8);
  double (*cs)[6] = calloc(Kn, sizeof *cs), (*gs)[3] = calloc(Kn, sizeof *gs), (*long_)[J][3] = calloc(Kn, sizeof *long_);
  double (*gl)[3][J] = calloc(Kn, sizeof *gl), (*vl)[3][J] = calloc(Kn, sizeof *vl);
  Hammer H[64];
  int nh = 0, ev = 0, bad = 0;
  long long last = -(1LL << 40);
  double wasL = 0, wasR = 0;
  int done = 1;
#define AT(k, l, i) (bo[k] + (l) * full[k] + (i) / B)
#define EACH(k) for (int l = 0, m = P->first[k]; l < nl[k]; l++) for (int i = 0; i < n1[k]; i++, m++)
  for (int k = 0; k < Kn; k++) {
    level[k] = 1;
    EACH(k) {
      const int z = AT(k, l, i), j = i % B;
      float k1, k2;
      osc(P->w[m], P->dec[m] + P->felt[m], h, &k1, &k2, &g);
      T[z].k1[j] = k1; T[z].k2[j] = k2; T[z].c[j] = (float)P->c[m];
      W[z].hit[j] = (float)P->hit[m]; W[z].sh[j] = (float)(g * P->hit[m]); W[z].kn[j] = (float)P->kn[m];
      pulls[z][j] = (float)fabs(P->c[m] * P->w[m] * P->w[m]);
      if (nl[k] > 1) { cs[k][l] += P->c[m] * g * P->hit[m]; if (l % 2 == 0) gs[k][l / 2] += P->hit[m] * g * P->hit[m]; }
    }
    if (nl[k] > 1) for (int j = 0; j < J; j++) {
      float k1, k2;
      osc(P->wl[k * J + j], P->decl * P->wl[k * J] * (j + 1), h, &k1, &k2, &g);
      long_[k][j][0] = k1; long_[k][j][1] = k2; long_[k][j][2] = g * P->EA[k] / (2 * P->mu[k]);
    }
  }
  for (int i = 0; i < Q; i++) {
    const int z = i / B, j = i % B;
    float k1, k2;
    osc(P->wq[i], P->decq[i], h, &k1, &k2, &g);
    p[z].k1[j] = k1; p[z].k2[j] = k2;
    p[z].La[j] = (float)P->raL[i]; p[z].Lb[j] = (float)P->rbL[i]; p[z].Ra[j] = (float)P->raR[i]; p[z].Rb[j] = (float)P->rbR[i];
    for (int a = 0; a < G; a++) ph[z * G + a][j] = (float)P->phi[a * Q + i], pg[z * G + a][j] = (float)(g * P->phi[a * Q + i]);
    for (int k = 0; k < Kn; k++) pf[k * QB + z][j] = (float)(g * P->phf[k * Q + i]);
    pk[z][j] = (float)(g * P->phk[i]);
    for (int a = 0; a < G; a++) for (int b = 0; b < G; b++) Phi[a * G + b] += g * P->phi[a * Q + i] * P->phi[b * Q + i];
  }
  // Y2 = Y - Phi (pull + slack Y2) / h^2, slack a matrix, as a key's strings share two nodes
  for (int k = 0; k < Kn; k++) {
    const int a = P->na[k], b = a + 1 < G ? a + 1 : a;
    const double x = P->wa[k], z = 1 - x, m = P->slack[k];
    S[a * G + a] += m * x * x; S[a * G + b] += m * x * z; S[b * G + a] += m * x * z; S[b * G + b] += m * z * z;
  }
  for (int a = 0; a < G; a++) S[a * G + a] += P->kg;   // the bridge itself, by each node
  for (int a = 0; a < G; a++) for (int b = 0; b < G; b++) {
    double z = a == b;
    for (int j = 0; j < G; j++) z += Phi[a * G + j] * S[j * G + b] / h2;
    A[a * 2 * G + b] = z; A[a * 2 * G + G + b] = a == b;
  }
  for (int i = 0; i < G; i++) {   // Gauss-Jordan
    int o = i;
    for (int j = i; j < G; j++) if (fabs(A[j * 2 * G + i]) > fabs(A[o * 2 * G + i])) o = j;
    for (int j = 0; j < 2 * G; j++) { const double t = A[i * 2 * G + j]; A[i * 2 * G + j] = A[o * 2 * G + j]; A[o * 2 * G + j] = t; }
    const double d = 1 / A[i * 2 * G + i];
    for (int j = 0; j < 2 * G; j++) A[i * 2 * G + j] *= d;
    for (int j = 0; j < G; j++) if (j != i) { const double f = A[j * 2 * G + i]; for (int l = 0; l < 2 * G; l++) A[j * 2 * G + l] -= f * A[i * 2 * G + l]; }
  }
  double pull[64], Y[64], Y2[64], F[64], R[64], own[256];
  const double fall = EVERY * h / P->land;
  const v8 none = ALL(0.f), tiny = ALL(1e-20f), less = ALL(-1e-20f);
  typedef int i8 __attribute__((vector_size(32)));
#define KEEP(x) ((v8)((i8)(x) & (((x) > tiny) | ((x) < less))))
  float moved[256] = {0};
  long hit_[256] = {0};
  for (long t = 0; t < P->steps; t++) {
    if (t % EVERY == 0 || (ev < P->events && P->at[ev] <= t)) for (int k = 0; k < Kn; k++) {   // about to look at the strings: finish the last step
      const v8 y = ALL(moved[k]);
      for (int l = 0; l < nl[k]; l++) { Tone *restrict x = T + AT(k, l, 0); for (int i = 0; i < act[k]; i++) { x[i].v -= x[i].c * y; x[i].u += x[i].v; } }
      moved[k] = 0;
      done = 1;
    }
    while (ev < P->events && P->at[ev] <= t) {
      const int k = P->key[ev];
      if (P->kind[ev] == 0) {
        int j = 0;
        while (j < nh && H[j].key != k) j++;   // the same key again: its hammer comes back
        if (j == nh && nh < 64) nh++;
        if (j < 64) {
          Hammer n = {k, 1, t, 0, P->vel[ev] * h, {0, 0, 0}, P->vel[ev]};
          for (int s = 0; s < P->strings[k]; s++) {
            v8 us = none;
            for (int i = 0; i < act[k]; i++) us += W[AT(k, 2 * s, 0) + i].hit * T[AT(k, 2 * s, 0) + i].u;
            const double x = sum8(us);
            if (x < n.head) n.head = x;
          }
          H[j] = n;
        }
        held[k] = 1; last = hit_[k] = t; loud[k] = 1;
        for (int a = 0; a < Kn; a++) act[a] = full[a];
      } else held[k] = P->kind[ev] == 2;
      ev++;
    }
    if (t % EVERY == 0) {
      const double up = P->pedal[t / EVERY];
      for (int k = 0; k < Kn; k++) {
        const double to = held[k] ? 0 : 1 - up;
        if (level[k] == to) continue;
        level[k] = to < level[k] ? to : fmin(to, level[k] + fall);   // lifted at once; it lands softly
        EACH(k) { float k1, k2; osc(P->w[m], P->dec[m] + level[k] * level[k] * P->felt[m], h, &k1, &k2, &g); T[AT(k, l, i)].k1[i % B] = k1; T[AT(k, l, i)].k2[i % B] = k2; }
      }
    }
    if (t % 256 == 0) {
      for (int k = 0; k < Kn; k++) {   // nothing under a few millionths of a newton on the bridge is kept, once the strings have caught the blow
        if (t - last > .25 / h && act[k]) {
          int top = 0;
          for (int l = 0; l < nl[k]; l++) for (int i = act[k] - 1; i >= top; i--) {
            const int z = AT(k, l, 0) + i;
            float most = 0;
            for (int j = 0; j < B; j++) {
              const float a = pulls[z][j], x = T[z].u[j], y = T[z].v[j], e = T[z].k1[j];
              if (e > 0) most = fmaxf(most, a * a * (x * x + y * y / e));   // k1 is (w h)^2, near enough
            }
            if (most > 9e-12f) { top = i + 1; break; }
          }
          if (top < act[k]) {
            for (int l = 0; l < nl[k]; l++) for (int i = top; i < act[k]; i++) T[AT(k, l, 0) + i].u = T[AT(k, l, 0) + i].v = none;
            act[k] = top;
          }
        }
        for (int i = bo[k]; i < bo[k + 1]; i++) { T[i].u = KEEP(T[i].u); T[i].v = KEEP(T[i].v); }
      }
      for (int i = 0; i < QB; i++) { p[i].q = KEEP(p[i].q); p[i].r = KEEP(p[i].r); }
    }
    for (int a = 0; a < G; a++) pull[a] = 0, F[a] = 0;
    for (int k = 0; k < Kn; k++) {   // each overtone alone; its line's pull
      v8 sum = none;
      const v8 y = ALL(moved[k]), go = ALL(done ? 0.f : 1.f);
      for (int l = 0; l < nl[k]; l++) {
        Tone *restrict x = T + AT(k, l, 0);
        for (int i = 0; i < act[k]; i++) {
          const v8 c = x[i].c, v = x[i].v - c * y, u = x[i].u + v * go, d = -x[i].k1 * u - x[i].k2 * v;   // the last step's end, this one's start
          x[i].u = u; x[i].v = v + d; sum += c * d;
        }
      }
      own[k] = act[k] ? sum8(sum) : 0;
    }
    done = 0;
    int pushed = 0;
    for (int j = 0; j < nh; j++) {
      Hammer *m = H + j;
      const int k = m->key;
      const long since = t - m->t0;
      double Fs = 0;
      if (m->on) {
        double most = -1, now[3], next[3], gives[3], f[3] = {0, 0, 0};
        const int S3 = P->strings[k];
        const double heavy = h2 / P->Mh[k];
        for (int s = 0; s < S3; s++) {   // the squeeze now, what it would be next without a push, and how a push eases it
          v8 us = none, un = none;
          const int z = AT(k, 2 * s, 0);
          for (int i = 0; i < act[k]; i++) { us += W[z + i].hit * T[z + i].u; un += W[z + i].hit * T[z + i].v; }
          const double x = sum8(us);
          now[s] = m->head - x; next[s] = m->head + m->vh - x - sum8(un); gives[s] = gs[k][s] + heavy;
          if (now[s] > most) most = now[s];
        }
        for (int turn = 0; turn < (S3 > 1 ? 6 : 1); turn++) for (int s = 0; s < S3; s++) {
          double rest = 0;
          for (int o = 0; o < S3; o++) if (o != s) rest += f[o];
          const double free = next[s] - heavy * rest;
          double lo = 0, hi = fmax(0, (free + now[s]) / gives[s]);   // at hi the felt is no longer squeezed
          for (int i = 0; i < 24 && hi > 1e-6; i++) {   // the felt's push falls as the push grows: one answer
            const double F1 = .5 * (lo + hi), d1 = free - gives[s] * F1, half = .5 * (d1 + now[s]);
            const double push = half > 0 ? P->K[k] * pow(half, P->p[k]) * fmax(0, 1 + P->loss * (d1 - now[s]) / h) : 0;
            if (push > F1) lo = F1; else hi = F1;
          }
          f[s] = .5 * (lo + hi);
        }
        for (int s = 0; s < S3; s++) if (f[s] > 1e-6) {
          const v8 ff = ALL((float)f[s]);
          Fs += f[s];
          for (int i = AT(k, 2 * s, 0); i < AT(k, 2 * s, 0) + 2 * full[k]; i++) T[i].v += W[i].sh * ff;
          own[k] += f[s] * (cs[k][2 * s] + cs[k][2 * s + 1]);
        }
        m->vh -= h2 * Fs / P->Mh[k];
        m->head += m->vh;
        if (m->vh < 0 && most < -2e-3) m->on = 0;
      }
      const float kf = since < P->knocks ? (float)(P->knock[since] * m->v0) : 0, ff = (float)Fs;
      if (kf || ff) {
        if (!pushed) for (int i = 0; i < QB; i++) aq[i] = none;
        pushed = 1;
        for (int i = 0; i < QB; i++) aq[i] += pk[i] * ALL(kf) + pf[k * QB + i] * ALL(ff);
      }
    }
    for (int k = 0; k < Kn; k++) {
      const int a = P->na[k];
      pull[a] += P->wa[k] * own[k];
      if (a + 1 < G) pull[a + 1] += (1 - P->wa[k]) * own[k];
      if (nl[k] < 2 || P->lever == 0 || !loud[k]) continue;
      const int NB = act[k] < 12 ? act[k] : 12;
      double Fl = 0, most = 0;
      for (int s = 0; s < P->strings[k]; s++) {
        float b[13 * B + J] = {0};
        const int z = AT(k, 2 * s, 0);
        v8 c0 = none;
        for (int i = 0; i < NB; i++) { const v8 x = W[z + i].kn * T[z + i].u; memcpy(b + i * B, &x, sizeof x); c0 += x * x; }
        double f = 0.25 * sum8(c0) * P->norm2[k];
        most += f;
        for (int j = 1; j <= J; j++) {
          v8 zz = none;
          float ee = 0;
          for (int i = 0; i < NB; i++) { v8 x, y; memcpy(&x, b + i * B, sizeof x); memcpy(&y, b + i * B + j, sizeof y); zz += x * y; }
          for (int i = 0; i < j - 1; i++) ee += b[i] * b[j - 2 - i];
          const double Cj = P->norm2[k] * (sum8(zz) + 0.5 * ee), kk = P->kl[k * J + j - 1], *o = long_[k][j - 1];
          vl[k][s][j - 1] += -o[0] * gl[k][s][j - 1] - o[1] * vl[k][s][j - 1] - o[2] * kk * Cj;
          f += (j & 1 ? -1 : 1) * (kk * gl[k][s][j - 1] + 0.5 * Cj);
          gl[k][s][j - 1] += vl[k][s][j - 1];
        }
        Fl += P->EA[k] * f;
      }
      if (t - hit_[k] > .1 / h && P->EA[k] * P->lever * most < 1e-5) loud[k] = 0;   // the lengthwise pull goes with the square: gone long before the note
      F[a] += P->lever * Fl * P->wa[k];
      if (a + 1 < G) F[a + 1] += P->lever * Fl * (1 - P->wa[k]);
    }
    v8 ys[64];
    for (int a = 0; a < G; a++) ys[a] = none;
    for (int i = 0; i < QB; i++) {
      v8 d = -p[i].k1 * p[i].q - p[i].k2 * p[i].r;
      if (pushed) d += aq[i];
      p[i].r += d;
      const v8 *x = ph + i * G;
      for (int a = 0; a < G; a++) ys[a] += x[a] * d;
    }
    for (int a = 0; a < G; a++) { Y[a] = sum8(ys[a]); for (int d = 0; d < G; d++) Y[a] += Phi[a * G + d] * F[d]; }
    for (int a = 0; a < G; a++) { R[a] = Y[a]; for (int d = 0; d < G; d++) R[a] -= Phi[a * G + d] * pull[d] / h2; }
    for (int a = 0; a < G; a++) { Y2[a] = 0; for (int d = 0; d < G; d++) Y2[a] += A[a * 2 * G + G + d] * R[d]; }
    v8 fs[64];
    for (int a = 0; a < G; a++) {
      double z = pull[a];
      for (int d = 0; d < G; d++) z += S[a * G + d] * Y2[d];
      const float f = (float)(F[a] - z / h2);
      fs[a] = ALL(f);
    }
    v8 L = none, Ri = none, l2 = none, r2 = none;
    for (int i = 0; i < QB; i++) {   // r has what the board does alone: this is the strings' part
      const v8 *x = pg + i * G;
      v8 d = none;
      for (int a = 0; a < G; a++) d += x[a] * fs[a];
      const v8 r = p[i].r + d;
      p[i].r = r;
      p[i].q += r;
      L += p[i].Lb * r; Ri += p[i].Rb * r;
      l2 += p[i].La * r; r2 += p[i].Ra * r;   // the change of the speed: this sum less the last step's
    }
    const double nowL = sum8(l2), nowR = sum8(r2), Lo = sum8(L) + nowL - wasL, Ro = sum8(Ri) + nowR - wasR;
    wasL = nowL; wasR = nowR;
    for (int k = 0; k < Kn; k++) { const int a = P->na[k]; moved[k] = (float)(P->wa[k] * Y2[a] + (a + 1 < G ? (1 - P->wa[k]) * Y2[a + 1] : 0)); }
    if (t % P->skip == 0) { P->out[2 * (t / P->skip)] = (float)(Lo / h2); P->out[2 * (t / P->skip) + 1] = (float)(Ro / h2); }
    if (!(fabs(Lo) < 1e9)) { bad = 1; break; }
  }
  void *all[] = {T, W, pulls, p, ph, pg, pf, pk, aq}, *more[] = {full, act, nl, bo, n1, loud, level, held, Phi, A, S, cs, gs, long_, gl, vl};
  for (int i = 0; i < 9; i++) _aligned_free(all[i]);
  for (int i = 0; i < 16; i++) free(more[i]);
  return bad;
}
