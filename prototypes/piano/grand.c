// A whole piano: every string on the bridges, keys struck, held and let go, dampers and the pedal.
// The strings are as in note.c (modes of a string held at both ends, plus the straight line that follows the bridge). The
// bridges are a row of nodes on the plate, straight between them; a key's strings pull on the two nodes beside them, by
// how near each is, so the join is one small linear system a step, inverted once, and it never adds energy.
#include <malloc.h>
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

static float *zero(int n) { float *b = _aligned_malloc(4 * (size_t)n + 64, 64); memset(b, 0, 4 * (size_t)n + 64); return b; }
static float *fl(const double *a, int n) { float *b = zero(n); for (int i = 0; i < n; i++) b[i] = (float)a[i]; return b; }
static void osc(double w, double dec, double h, float *k1, float *k2, double *g) {   // exact frequency and decay
  const double R = exp(-dec * h), d = w * w - dec * dec, A = 2 * R * (d >= 0 ? cos(sqrt(d) * h) : cosh(sqrt(-d) * h)), B = R * R;
  *k1 = (float)(1 + B - A); *k2 = (float)(1 - B); *g = h * h * R;
}

typedef struct { int key, on; long t0; double head, vh, comp[3], v0; } Hammer;

API int play(const Piano *P) {
  const int Kn = P->keys, G = P->nodes, Q = P->plate, M = P->first[Kn];
  const double h = P->h, h2 = h * h;
  float *restrict u = zero(M), *restrict v = zero(M), *restrict au = zero(M), *restrict s1 = zero(M), *restrict s2 = zero(M), *restrict sh = zero(M), *restrict c = fl(P->c, M);
  float *restrict q = zero(Q), *restrict r = zero(Q), *restrict aq = zero(Q), *restrict p1 = zero(Q), *restrict p2 = zero(Q);
  float *restrict La = fl(P->raL, Q), *restrict Lb = fl(P->rbL, Q), *restrict Ra = fl(P->raR, Q), *restrict Rb = fl(P->rbR, Q);
  float *restrict ph = fl(P->phi, G * Q), *restrict pg = zero(G * Q), *restrict pf = zero(Kn * Q), *restrict pk = zero(Q);
  double *level = malloc(8 * Kn), *held = calloc(Kn, 8), g;
  double *Phi = calloc(G * G, 8), *A = calloc(2 * G * G, 8), *S = calloc(G * G, 8);
  double (*gl)[3][J] = calloc(Kn, sizeof *gl), (*vl)[3][J] = calloc(Kn, sizeof *vl);
  Hammer H[64];
  int nh = 0, ev = 0, bad = 0;
  for (int k = 0; k < Kn; k++) {
    level[k] = 1;
    for (int i = P->first[k]; i < P->first[k + 1]; i++) { osc(P->w[i], P->dec[i] + P->felt[i], h, &s1[i], &s2[i], &g); sh[i] = (float)(g * P->hit[i]); }
  }
  for (int i = 0; i < Q; i++) {
    osc(P->wq[i], P->decq[i], h, &p1[i], &p2[i], &g);
    for (int a = 0; a < G; a++) pg[a * Q + i] = (float)(g * P->phi[a * Q + i]);
    for (int k = 0; k < Kn; k++) pf[k * Q + i] = (float)(g * P->phf[k * Q + i]);
    pk[i] = (float)(g * P->phk[i]);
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
  double pull[64], Y[64], Y2[64], F[64], R[64];
  float b[112 + J];
  const double fall = EVERY * h / P->land;
  for (long t = 0; t < P->steps; t++) {
    while (ev < P->events && P->at[ev] <= t) {
      const int k = P->key[ev];
      if (P->kind[ev] == 0) {
        int j = 0;
        while (j < nh && H[j].key != k) j++;   // the same key again: its hammer comes back
        if (j == nh && nh < 64) nh++;
        if (j < 64) {
          Hammer n = {k, 1, t, 0, P->vel[ev] * h, {0, 0, 0}, P->vel[ev]};
          for (int s = 0; s < P->strings[k]; s++) {
            const int a = P->first[k] + 2 * s * P->each[k];
            double us = 0;
            for (int i = 0; i < P->each[k]; i++) us += P->hit[a + i] * u[a + i];
            if (us < n.head) n.head = us;
          }
          H[j] = n;
        }
        held[k] = 1;
      } else held[k] = P->kind[ev] == 2;
      ev++;
    }
    if (t % EVERY == 0) {
      const double up = P->pedal[t / EVERY];
      for (int k = 0; k < Kn; k++) {
        const double to = held[k] ? 0 : 1 - up;
        if (level[k] == to) continue;
        level[k] = to < level[k] ? to : fmin(to, level[k] + fall);   // lifted at once; it lands softly
        for (int i = P->first[k]; i < P->first[k + 1]; i++) osc(P->w[i], P->dec[i] + level[k] * level[k] * P->felt[i], h, &s1[i], &s2[i], &g);
      }
    }
    for (int a = 0; a < G; a++) pull[a] = 0, Y[a] = 0, F[a] = 0;
#pragma clang loop vectorize(enable)
    for (int i = 0; i < Q; i++) aq[i] = -p1[i] * q[i] - p2[i] * r[i];
#pragma clang loop vectorize(enable)
    for (int i = 0; i < M; i++) au[i] = -s1[i] * u[i] - s2[i] * v[i];
    for (int j = 0; j < nh; j++) {
      Hammer *m = H + j;
      const int k = m->key, N = P->each[k], f0 = P->first[k];
      const long since = t - m->t0;
      double Fs = 0;
      if (m->on) {
        double most = -1, now[3], next[3], gives[3], f[3] = {0, 0, 0};
        const int S3 = P->strings[k];
        const double heavy = h2 / P->Mh[k];
        for (int s = 0; s < S3; s++) {   // the squeeze now, what it would be next without a push, and how a push eases it
          const int a = f0 + 2 * s * N;
          double us = 0, un = 0, g = 0;
          for (int i = a; i < a + N; i++) us += P->hit[i] * u[i], un += P->hit[i] * (u[i] + v[i] + au[i]), g += P->hit[i] * sh[i];
          now[s] = m->head - us; next[s] = m->head + m->vh - un; gives[s] = g + heavy;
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
          const int a = f0 + 2 * s * N;
          const float ff = (float)f[s];
          Fs += f[s];
          for (int i = a; i < a + 2 * N; i++) au[i] += sh[i] * ff;
        }
        m->vh -= h2 * Fs / P->Mh[k];
        m->head += m->vh;
        if (m->vh < 0 && most < -2e-3) m->on = 0;
      }
      const float kf = since < P->knocks ? (float)(P->knock[since] * m->v0) : 0, ff = (float)Fs;
      if (kf || ff) { const float *z = pf + k * Q; for (int i = 0; i < Q; i++) aq[i] += pk[i] * kf + z[i] * ff; }
    }
    for (int k = 0; k < Kn; k++) {
      float z = 0;
      const int e = P->first[k + 1];
#pragma clang loop vectorize(enable)
      for (int i = P->first[k]; i < e; i++) z += c[i] * au[i];
      const int a = P->na[k];
      pull[a] += P->wa[k] * z;
      if (a + 1 < G) pull[a + 1] += (1 - P->wa[k]) * z;
      if (P->lines[k] < 2 || P->lever == 0) continue;
      const int N = P->each[k], NL = N < 96 ? N : 96;
      const double *kn = P->kn + P->first[k];
      double Fl = 0;
      for (int s = 0; s < P->strings[k]; s++) {
        const float *U = u + P->first[k] + 2 * s * N;
        double c0 = 0;
        for (int i = 0; i < 112 + J; i++) b[i] = 0;
        for (int i = 0; i < NL; i++) { b[i] = (float)(kn[i] * U[i]); c0 += b[i] * b[i]; }
        double f = 0.25 * c0 * P->norm2[k];
        for (int j = 1; j <= J; j++) {
          float zz = 0, ee = 0;
#pragma clang loop vectorize(enable)
          for (int i = 0; i < NL; i++) zz += b[i] * b[i + j];
          for (int i = 0; i < j - 1; i++) ee += b[i] * b[j - 2 - i];
          const double Cj = P->norm2[k] * (zz + 0.5 * ee), kk = P->kl[k * J + j - 1];
          float k1, k2;
          double gg;
          static double tab[88][J][3];
          static int have[88];
          if (t == 0) have[k] = 0;
          if (have[k] < J) { osc(P->wl[k * J + j - 1], P->decl * P->wl[k * J] * j, h, &k1, &k2, &gg); tab[k][j - 1][0] = k1; tab[k][j - 1][1] = k2; tab[k][j - 1][2] = gg; have[k]++; }
          const double *o = tab[k][j - 1];
          vl[k][s][j - 1] += -o[0] * gl[k][s][j - 1] - o[1] * vl[k][s][j - 1] - o[2] * P->EA[k] / (2 * P->mu[k]) * kk * Cj;
          f += (j & 1 ? -1 : 1) * (kk * gl[k][s][j - 1] + 0.5 * Cj);
          gl[k][s][j - 1] += vl[k][s][j - 1];
        }
        Fl += P->EA[k] * f;
      }
      F[a] += P->lever * Fl * P->wa[k];
      if (a + 1 < G) F[a + 1] += P->lever * Fl * (1 - P->wa[k]);
    }
    for (int a = 0; a < G; a++) {
      const float *x = pg + a * Q, *y = ph + a * Q, f = (float)F[a];
      if (f) for (int i = 0; i < Q; i++) aq[i] += x[i] * f;
      (void)y;
    }
    for (int a = 0; a < G; a++) {
      const float *y = ph + a * Q;
      float z = 0;
#pragma clang loop vectorize(enable)
      for (int i = 0; i < Q; i++) z += y[i] * aq[i];
      Y[a] = z;
    }
    for (int a = 0; a < G; a++) { R[a] = Y[a]; for (int d = 0; d < G; d++) R[a] -= Phi[a * G + d] * pull[d] / h2; }
    for (int a = 0; a < G; a++) { Y2[a] = 0; for (int d = 0; d < G; d++) Y2[a] += A[a * 2 * G + G + d] * R[d]; }
    for (int a = 0; a < G; a++) {
      double z = pull[a];
      for (int d = 0; d < G; d++) z += S[a * G + d] * Y2[d];
      const float f = (float)(-z / h2), *x = pg + a * Q;
      for (int i = 0; i < Q; i++) aq[i] += x[i] * f;
    }
    float L = 0, Ri = 0;
#pragma clang loop vectorize(enable)
    for (int i = 0; i < Q; i++) { r[i] += aq[i]; q[i] += r[i]; L += La[i] * aq[i] + Lb[i] * r[i]; Ri += Ra[i] * aq[i] + Rb[i] * r[i]; }
    for (int k = 0; k < Kn; k++) {
      const int a = P->na[k], e = P->first[k + 1];
      const float y = (float)(P->wa[k] * Y2[a] + (a + 1 < G ? (1 - P->wa[k]) * Y2[a + 1] : 0));
#pragma clang loop vectorize(enable)
      for (int i = P->first[k]; i < e; i++) { v[i] += au[i] - c[i] * y; u[i] += v[i]; }
    }
    if (t % P->skip == 0) { P->out[2 * (t / P->skip)] = (float)(L / h2); P->out[2 * (t / P->skip) + 1] = (float)(Ri / h2); }
    if (!(fabsf(L) < 1e9f)) { bad = 1; break; }
  }
  float *all[] = {u, v, au, s1, s2, sh, c, q, r, aq, p1, p2, La, Lb, Ra, Rb, ph, pg, pf, pk};
  for (int i = 0; i < 20; i++) _aligned_free(all[i]);
  free(level); free(held); free(Phi); free(A); free(S); free(gl); free(vl);
  return bad;
}
