// One piano note: a felt hammer, up to three stiff strings (each up and down, and sideways), a bridge on an orthotropic
// ribbed plate. The strings' modes are those of a string held still at both ends, plus the straight line that follows the
// bridge: u = y x/L + sum a_n psi_n. That line and the modes share no stretch energy, only mass, so the join is one scalar a
// step and never adds energy.
#include <malloc.h>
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
static float *fl(const double *a, int n) { float *b = _aligned_malloc(4 * n + 64, 64); for (int i = 0; i < n; i++) b[i] = (float)a[i]; return b; }
static float *zero(int n) { float *b = _aligned_malloc(4 * n + 64, 64); memset(b, 0, 4 * n + 64); return b; }
API int note(int S, int N, int O, const double *knock, int nk, const double *phk, const double *phf, const double *kn, double norm2, double EA, double mu, const double *kl, const double *wl, double decl, double lever, const double *w, const double *dec, const double *hit, const double *c, double slack,
         int P, const double *wq, const double *decq, const double *phi, const double *raL, const double *rbL, const double *raR,
         const double *rbR, double Mh, double K, double p, double loss, double vel, double h, int n, int skip, float *out,
         double *force, int nf) {
  const int M = 2 * S * N + O;
  Osc *so = malloc(sizeof(Osc) * M), *po = malloc(sizeof(Osc) * P);
  float *restrict u = zero(M), *restrict v = zero(M), *restrict q = zero(P), *restrict r = zero(P);   // v, r: the last step's change
  float *restrict au = zero(M), *restrict aq = zero(P);
  for (int i = 0; i < M; i++) so[i] = osc(w[i], dec[i], h);
  for (int i = 0; i < P; i++) po[i] = osc(wq[i], decq[i], h);
  double Phi = 0, cc = 0;
  for (int i = 0; i < P; i++) Phi += phi[i] * phi[i] * po[i].g;
  for (int i = 0; i < M; i++) cc += c[i] * c[i] * so[i].g;
  float *restrict s1 = zero(M), *restrict s2 = zero(M), *restrict sh = zero(M), *restrict p1 = zero(P), *restrict p2 = zero(P), *restrict pg = zero(P);
  for (int i = 0; i < M; i++) s1[i] = so[i].k1, s2[i] = so[i].k2, sh[i] = i < 2 * S * N ? so[i].g * hit[i] : 0;
  for (int i = 0; i < P; i++) p1[i] = po[i].k1, p2[i] = po[i].k2, pg[i] = po[i].g * phi[i];
  float *restrict cf = fl(c, M), *restrict ph = fl(phi, P), *restrict La = fl(raL, P), *restrict Lb = fl(rbL, P), *restrict Ra = fl(raR, P), *restrict Rb = fl(rbR, P);
  float *restrict kk = zero(P), *restrict kr = zero(P);
  for (int i = 0; i < P; i++) kk[i] = po[i].g * phk[i], kr[i] = po[i].g * phf[i];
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
        const double *H = hit + 2 * s * N, *U0 = 0; const float *U = u + 2 * s * N; (void)U0;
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
      const float f = F[s];
      float z = 0;
#pragma clang loop vectorize(enable)
      for (int i = a; i < a + 2 * N; i++) {
        au[i] = sh[i] * f - s1[i] * u[i] - s2[i] * v[i];
        z += cf[i] * au[i];
      }
      ca += z;
    }
float zo = 0;
    for (int i = 2 * S * N; i < M; i++) { au[i] = -s1[i] * u[i] - s2[i] * v[i]; zo += cf[i] * au[i]; }
    ca += zo;
    double Fl = 0;
    if (lever != 0) for (int s = 0; s < S; s++) {
      const float *U = u + 2 * s * N;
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
const float kF = kf, fF = Fs, lF = lastFl;
    float Yf = 0;
    for (int i = 0; i < P; i++) { aq[i] = kk[i] * kF + kr[i] * fF + pg[i] * lF - p1[i] * q[i] - p2[i] * r[i]; Yf += ph[i] * aq[i]; }
    Y = Yf;
    // bridge: B = force x h^2 on the plate = -(sum c a'' + m Y''), a'' = au - c Y''
    const double e = Phi / h2;
    const double Y2 = (Y - e * ca) / (1 + e * slack);
    const double B = -(ca + slack * Y2) / h2;
    const float Yy = Y2, Bf = B;
    float L = 0, Ri = 0;
    for (int i = 0; i < M; i++) { v[i] += au[i] - cf[i] * Yy; u[i] += v[i]; }
    for (int i = 0; i < P; i++) {
      const float d = aq[i] + pg[i] * Bf;
      r[i] += d; q[i] += r[i];
      L += La[i] * d + Lb[i] * r[i];
      Ri += Ra[i] * d + Rb[i] * r[i];
    }
    y += Y2;
    if (t % skip == 0) { out[2 * (t / skip)] = (float)(L / h2); out[2 * (t / skip) + 1] = (float)(Ri / h2); }
    if (!(fabs(L) < 1e9)) { bad = 1; break; }
  }
  (void)D; (void)cc; (void)y;
  free(so); free(po);
  float *all[] = {u, v, q, r, au, aq, s1, s2, sh, p1, p2, pg, cf, ph, La, Lb, Ra, Rb, kk, kr};
  for (int i = 0; i < 20; i++) _aligned_free(all[i]);
  return bad;
}
