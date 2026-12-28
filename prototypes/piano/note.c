// One piano note: a felt hammer, up to three stiff strings (each up and down, and sideways), a bridge on an orthotropic
// ribbed plate. The strings' modes are those of a string held still at both ends, plus the straight line that follows the
// bridge: u = y x/L + sum a_n psi_n. That line and the modes share no stretch energy, only mass, so the join is one scalar a
// step and never adds energy.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

typedef struct { double k1, k2, g; } Osc;   // u+ = 2u - u- - k1 u - k2 (u - u-) + g f
static Osc osc(double w, double dec, double h) {   // exact frequency and decay
  Osc o;
  double R = exp(-dec * h), A = 2 * R * cos(sqrt(fmax(w * w - dec * dec, 0)) * h), B = R * R;
  // u+ = A u - B u- : k2 = 1 - B, k1 = 1 + B - A  (from u+ = 2u - u- - k1 u - k2 (u-)*(-1) ...)
  o.k1 = 1 + B - A; o.k2 = 1 - B; o.g = h * h * R;
  return o;
}

// strings: S of them, N modes each a direction; w[2*S*N], dec[], hit[] (hammer's shape, up and down only), c[] (mass shared
// with the bridge, already times the direction's lean); plate: P modes wq, decq, phi (at the bridge), and four mic weights
// out L = sum ra q'' + rb q' (w), the same for R.
// O more modes of strings that aren't struck (the undamped top, the lengths behind the bridge); knock: a force on the plate at phk
// lengthwise: the string's stretch (EA/2) u_x^2 drives its lengthwise modes g_j; what is left at the bridge is
// EA (c0/2 + sum (-1)^j (k_j g_j + C_j/2)), of which `lever` pushes on the plate as the bridge rocks.
//   C_j = norm^2 (sum b_n b_(n+j) + 1/2 sum b_n b_(j-n)), b_n = k_n a_n;  g_j'' = -wl_j^2 g_j - (EA / 2 mu) k_j C_j
#define J 8
API int note(int S, int N, int O, const double *knock, int nk, const double *phk, const double *phf, const double *kn, double norm2, double EA, double mu, const double *kl, const double *wl, double decl, double lever, const double *w, const double *dec, const double *hit, const double *c, double slack,
         int P, const double *wq, const double *decq, const double *phi, const double *raL, const double *rbL, const double *raR,
         const double *rbR, double Mh, double K, double p, double loss, double vel, double h, int n, int skip, float *out,
         double *force, int nf) {
  const int M = 2 * S * N + O;
  Osc *so = malloc(sizeof(Osc) * M), *po = malloc(sizeof(Osc) * P);
  double *u = calloc(M, 8), *v = calloc(M, 8), *q = calloc(P, 8), *r = calloc(P, 8);   // v, r: the last step's change
  double *au = calloc(M, 8), *aq = calloc(P, 8);
  for (int i = 0; i < M; i++) so[i] = osc(w[i], dec[i], h);
  for (int i = 0; i < P; i++) po[i] = osc(wq[i], decq[i], h);
  double Phi = 0, cc = 0;
  for (int i = 0; i < P; i++) Phi += phi[i] * phi[i] * po[i].g;
  for (int i = 0; i < M; i++) cc += c[i] * c[i] * so[i].g;
  // everything in steps: d2 = change of the change; the bridge's: Y = sum phi dq2
  const double h2 = h * h, D = 1 / (1 + Phi * (slack / h2 + 0) );
  double xh[3], vh = vel * h, y = 0;
  double comp0[3];
  double head = 0;
  for (int s = 0; s < 3; s++) comp0[s] = 0, xh[s] = 0;
  int hot = 1, bad = 0;
  double gl[3][J] = {{0}}, vl[3][J] = {{0}}, lastFl = 0;
  Osc lo[J];
  for (int j = 0; j < J; j++) lo[j] = osc(wl[j], decl * (j + 1), h);
  const int NL = N < 96 ? N : 96;
  double b[112 + J];
  for (int t = 0; t < n; t++) {
    double F[3] = {0, 0, 0}, Fs = 0;
    if (hot) {
      double most = -1;
      for (int s = 0; s < S; s++) {
        double us = 0;
        const double *H = hit + 2 * s * N, *U = u + 2 * s * N;
        for (int i = 0; i < N; i++) us += H[i] * U[i];
        const double d = head - us, rate = (d - comp0[s]) / h;
        comp0[s] = d;
        if (d > most) most = d;
        if (d > 0) { F[s] = K * pow(d, p) * (1 + loss * rate); if (F[s] < 0) F[s] = 0; Fs += F[s]; }
      }
      if (t < nf) force[t] = Fs;
      vh -= h2 * Fs / Mh;
      head += vh;
      if (vh < 0 && most < -2e-3) hot = 0;
    }
    // what each would do alone; ca: the pull the strings' masses give the bridge
    double ca = 0, Y = 0;
    for (int s = 0; s < S; s++) {
      const int a = 2 * s * N;
      const double f = F[s];
      double z = 0;
#pragma clang loop vectorize(enable)
      for (int i = a; i < a + 2 * N; i++) {
        au[i] = -so[i].k1 * u[i] - so[i].k2 * v[i] + so[i].g * hit[i] * f;
        z += c[i] * au[i];
      }
      ca += z;
    }
#pragma clang loop vectorize(enable)
    for (int i = 2 * S * N; i < M; i++) { au[i] = -so[i].k1 * u[i] - so[i].k2 * v[i]; ca += c[i] * au[i]; }
    double Fl = 0;
    if (lever != 0) for (int s = 0; s < S; s++) {
      const double *U = u + 2 * s * N;
      double c0 = 0;
      for (int i = 0; i < 112 + J; i++) b[i] = 0;
      for (int i = 0; i < NL; i++) { b[i] = kn[i] * U[i]; c0 += b[i] * b[i]; }
      double f = 0.5 * c0 * norm2 * 0.5;
      for (int j = 1; j <= J; j++) {
        double z = 0, e = 0;
#pragma clang loop vectorize(enable)
        for (int i = 0; i < NL; i++) z += b[i] * b[i + j];
        for (int i = 0; i < j - 1; i++) e += b[i] * b[j - 2 - i];
        const double Cj = norm2 * (z + 0.5 * e), k = kl[j - 1];
        const double d = -lo[j - 1].k1 * gl[s][j - 1] - lo[j - 1].k2 * vl[s][j - 1] - lo[j - 1].g * EA / (2 * mu) * k * Cj;
        f += (j & 1 ? -1 : 1) * (k * gl[s][j - 1] + 0.5 * Cj);
        vl[s][j - 1] += d;
        gl[s][j - 1] += vl[s][j - 1];
      }
      Fl += EA * f;
    }
    lastFl = lever * Fl;
    const double kf = t < nk ? knock[t] : 0;
#pragma clang loop vectorize(enable)
    for (int i = 0; i < P; i++) { aq[i] = po[i].g * (phk[i] * kf + phf[i] * Fs + phi[i] * lastFl) + -po[i].k1 * q[i] - po[i].k2 * r[i]; Y += phi[i] * aq[i]; }
    // bridge: B = force x h^2 on the plate = -(sum c a'' + m Y''), a'' = au - c Y''
    const double e = Phi / h2;
    const double Y2 = (Y - e * ca) / (1 + e * slack);
    const double B = -(ca + slack * Y2) / h2;
    double L = 0, Ri = 0;
    for (int i = 0; i < M; i++) { v[i] += au[i] - c[i] * Y2; u[i] += v[i]; }
    for (int i = 0; i < P; i++) {
      const double d = aq[i] + po[i].g * phi[i] * B;
      r[i] += d; q[i] += r[i];
      L += raL[i] * d + rbL[i] * r[i];
      Ri += raR[i] * d + rbR[i] * r[i];
    }
    y += Y2;
    if (t % skip == 0) { out[2 * (t / skip)] = (float)(L / h2); out[2 * (t / skip) + 1] = (float)(Ri / h2); }
    if (!(fabs(L) < 1e9)) { bad = 1; break; }
  }
  (void)D; (void)cc; (void)y;
  free(so); free(po); free(u); free(v); free(q); free(r); free(au); free(aq);
  return bad;
}
