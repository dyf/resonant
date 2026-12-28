#include <stdio.h>
#include <time.h>
#include "grand.c"
static void *take(FILE *f, size_t n) { void *p = malloc(n + 64); if (fread(p, 1, n, f) != n) { puts("short file"); exit(1); } return p; }
int main(int argc, char **argv) {
  for (int a = 1; a < argc; a++) {
    FILE *f = fopen(argv[a], "rb");
    if (!f) { puts("no file"); return 1; }
    Piano P;
    int n[8]; double d[6];
    fread(n, 4, 8, f); fread(d, 8, 6, f);
    P.keys = n[0]; P.nodes = n[1]; P.plate = n[2]; P.events = n[3]; P.knocks = n[4]; P.steps = n[5]; P.skip = n[6]; P.moves = n[7];
    P.h = d[0]; P.loss = d[1]; P.lever = d[2]; P.decl = d[3]; P.land = d[4]; P.kg = d[5];
    const int K = n[0], N = n[1], Q = n[2];
    P.first = take(f, 4 * (K + 1));
    const int M = P.first[K];
#define I(x, n) P.x = take(f, 4 * (size_t)(n));
#define D(x, n) P.x = take(f, 8 * (size_t)(n));
    I(each, K) I(lines, K) I(strings, K) I(na, K) D(wa, K) D(w, M) D(dec, M) D(felt, M) D(hit, M) D(c, M) D(slack, K) D(kn, M) D(norm2, K) D(EA, K) D(mu, K) D(kl, 8 * K) D(wl, 8 * K) D(Mh, K) D(K, K) D(p, K)
    D(wq, Q) D(decq, Q) D(phi, N * Q) D(phk, Q) D(phf, K * Q) D(raL, Q) D(rbL, Q) D(raR, Q) D(rbR, Q) I(at, P.events) I(kind, P.events) I(key, P.events) D(vel, P.events) D(knock, P.knocks) D(pedal, P.steps / 64 + 2)
    fclose(f);
    P.out = calloc(2 * P.steps + 8, 4);
    clock_t t0, t1;
    t0 = clock();
    const int bad = play(&P);
    t1 = clock();
    double s = (double)(t1 - t0) / CLOCKS_PER_SEC, e = 0;
    for (int i = 0; i < 2 * P.steps; i++) e += P.out[i] * P.out[i];
    printf("%s: %.2f times real time, %d string modes, energy %.4g%s\n", argv[a], P.steps * P.h / s, M, e, bad ? " BLEW UP" : "");
  }
}
