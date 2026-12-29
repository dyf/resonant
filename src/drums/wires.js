/**
 * The snare's wires on its bottom head (runtime/src/drum_wires.cpp wireModel), the one piece of a program written in C: its loops are laid
 * out by hand, four classes of shapes at once and a row's points as whole vectors, which the language cannot say. WIRES strings of POINTS points, their ends held WP past the head by the
 * strainer. A point that would end the step beyond the head is pushed back: force = touch x depth + its loss, never a pull, all of
 * them at the step's end together, since a push at one point moves the head under the rest. That is solved in PASSES passes, each
 * stepping every force towards what its own depth asks (GS: small enough steps to settle), then on again by a share of the
 * way it came (MOMENTUM, pass by pass): 5 such passes come as near as 12 plain ones. These shares stop every shape short of its true
 * force: one that passes it (0.7 each time did, by up to 14%) can put energy in, and the drum at rest whistled faintly at 10.6 kHz for ever. Four classes of shapes and a quarter of the points: +x +y, -x +y, +x -y, -x -y.
 * The head at the points and the pushes on it go through NV combinations of the rows (WV), which say all of them.
 * wset: a loss that stills the wires as they are first laid on the head (0: they play). QP 0: thrown off.
 */
export const MOMENTUM = [1, 0, 0.4, 1, 0], PASSES = MOMENTUM.length;
export const wires = ({ WIRES, POINTS }) => {
  const HP = POINTS / 2, MV = WIRES / 2, RP = MV * HP, HALF = HP / 2, ROW = 4 * Math.ceil(HP / 4), QR = (WIRES / 2) * ROW, S = POINTS + 2, f = (x) => `${x}f`;
  const half = (code, by = ' ') => Array.from({ length: HALF }, (_, j) => code(j)).join(by);
  return {
    /* the points' rows from their NV combinations: compiled for each NV there is, half as long again if not */
    helpers: `static inline __attribute__((always_inline)) void wires_spread_(const unsigned NV, float *__restrict o, const float *__restrict V, const float *__restrict I) {
  for (unsigned l = 0; l < ${WIRES / 2}; l++, V += NV, o += ${ROW}) for (unsigned r = 0; r < ${ROW}; r++) { float s = 0; for (unsigned v = 0; v < NV; v++) s += V[v]*I[v*${HP} + r]; o[r] = s; }
}
static __attribute__((noinline)) void wires_spread(unsigned NV, float *__restrict o, const float *__restrict V, const float *__restrict I) {
  switch (NV) { ${[3, 4, 5, 6, 7].map((n) => `case ${n}: wires_spread_(${n}, o, V, I); return;`).join(' ')} default: wires_spread_(NV, o, V, I); }
}
`,
    code: `
if (QP) {
  /* each wire's own step: free of the head */
  float wn[${WIRES * S}];
  { const float s = wloss + wset, is = 1.0f/(1.0f + s);
    for (unsigned w = 0; w < ${WIRES}; w++) {
      const float *x = w0 + w*${S}, *y = w1 + w*${S}; float *z = wn + w*${S}; const float g = WC[w];
      z[0] = z[${S - 1}] = WP[w];
      for (unsigned k = 1; k <= ${POINTS}; k++) {
        const float L = x[k-1] - 2.0f*x[k] + x[k+1], P = y[k-1] - 2.0f*y[k] + y[k+1];
        z[k] = (2.0f*x[k] - (1.0f - s)*y[k] + g*L + wbend*(L - P))*is;
      }
    } }
  /* where the head goes without them, at the quarter's points, class by class: NV rows, spread over the ${WIRES / 2} (half a row's sums at once) */
  const unsigned RP = NV*${HP};
  const unsigned cb[5] = { e0, ce0, ce1, ce2, e1 };
  /* (rows of points ROW apart: whole vectors, what is past the row's end far off the head) */
  float hc[4][${QR}], pc[4][${QR}], gf[4][${QR}], de[4][${QR}], wq[4][${QR}], ff[4][${QR}], fo[4][${QR}], hr[${RP + ROW}] = {0}, pr[4][${RP + ROW}];
  float eu[4096];   /* (no more: runtime/src/drum_parts.hpp WIRED_MOST) */
  for (unsigned i = e0; i < e1; i++) eu[i - e0] = pa_step(u[i], up[i], K1[i], K2[i], 0.0f);
  #define SPREAD(o, g) wires_spread(NV, o, WV + (g)*${WIRES / 2}*NV, hr);
  #define GATHER(o, g) { const float *V_ = WV + (g)*${WIRES / 2}*NV; for (unsigned v = 0; v < NV; v++) { float A_[${ROW}] = {0}; for (unsigned l = 0; l < ${WIRES / 2}; l++) { const float v_ = V_[l*NV + v], *I_ = pc[g] + l*${ROW}; for (unsigned r = 0; r < ${ROW}; r++) A_[r] += v_*I_[r]; } for (unsigned r = 0; r < ${HP}; r++) (o)[v*${HP} + r] = A_[r]; } }
  for (unsigned g = 0; g < 4; g++) {
    const unsigned N = cb[g+1] - cb[g]; const float *A = FQ + (cb[g] - e0)*RP, *e = eu + (cb[g] - e0);
    for (unsigned q = 0; q < RP; q += ${HALF}) {
      ${half((j) => `const float *a${j} = A + (q + ${j})*N; float s${j} = 0;`)}
      for (unsigned i = 0; i < N; i++) { const float z = e[i]; ${half((j) => `s${j} += a${j}[i]*z;`)} }
      ${half((j) => `hr[q + ${j}] = s${j};`)}
    }
    SPREAD(hc[g], g)
  }
  /* sums over the classes at the four mirrored points, and back */
  #define FOUR(o, i, q) { const float A_ = i[0][q], B_ = i[1][q], C_ = i[2][q], D_ = i[3][q], ab = A_ + B_, am = A_ - B_, cd = C_ + D_, cm = C_ - D_; o[0][q] = ab + cd; o[1][q] = am + cm; o[2][q] = ab - cd; o[3][q] = am - cm; }
  /* a quarter's points on the wires: up from the middle, or down from it */
  #define EACH(up_, down_) for (unsigned e = 0; e < 4; e++) for (unsigned l = 0; l < ${WIRES / 2}; l++) { const unsigned w_ = 2*l + e/2, o_ = l*${ROW}; if (e%2) for (unsigned r = 0; r < ${HP}; r++) { const unsigned q = o_ + r, k_ = ${HP - 1} - r; down_ } else for (unsigned r = 0; r < ${HP}; r++) { const unsigned q = o_ + r, k_ = ${HP} + r; up_ } }
  #define ALL4(x_) EACH(x_, x_)
  float hd[4][${QR}]; int any = 0;
  for (unsigned q = 0; q < ${QR}; q++) FOUR(hd, hc, q)
  for (unsigned e = 0; e < 4; e++) for (unsigned l = 0; l < ${WIRES / 2}; l++) for (unsigned r = ${HP}; r < ${ROW}; r++) { de[e][l*${ROW} + r] = -1.0f; wq[e][l*${ROW} + r] = 0; }
  ALL4(de[e][q] = wn[w_*${S} + k_ + 1] - hd[e][q]; wq[e][q] = wdck*wd[w_*${POINTS} + k_];)
  { float most = 0; for (unsigned e = 0; e < 4; e++) for (unsigned q = 0; q < ${QR}; q++) most = pa_max(most, de[e][q]); any = most > 0.0f; }
  if (any) {
    const float kk = wkc + wdck;
    float st[${QR}], off[4][${RP}];
    for (unsigned q = 0; q < ${QR}; q++) st[q] = 1.0f/(1.0f + kk*(wim + GS[q]));
    for (unsigned e = 0; e < 4; e++) for (unsigned q = 0; q < ${QR}; q++) ff[e][q] = fo[e][q] = 0;
    for (unsigned it = 0; it < ${PASSES}; it++) {
      /* (no force yet in the first pass. A combination of rows moves hardly any but itself, 7% at most: the others' share is worked
         out once, in the last pass but one, and kept for the last) */
      if (it) {
        for (unsigned q = 0; q < ${QR}; q++) FOUR(pc, ff, q)
        for (unsigned g = 0; g < 4; g++) {
          const float *G = GG + g*RP*RP, *p = pr[g]; float *o = off[g];
          GATHER(pr[g], g)
          if (it == ${PASSES - 2}) {
            for (unsigned q = 0; q < RP; q++) o[q] = 0;
            for (unsigned r = 0; r < RP; r += ${HALF}) { ${half((j) => `const float *z${j} = G + (r + ${j})*RP, p${j} = p[r + ${j}];`)} for (unsigned q = 0; q < RP; q++) o[q] += ${half((j) => `z${j}[q]*p${j}`, ' + ')}; }
          }
          for (unsigned v = 0; v < NV; v++) {
            const float *z = G + v*${HP}*(RP + 1), *y = p + v*${HP}; float own[${ROW}] = {0};
            for (unsigned r = 0; r < ${HP}; r++) { const float f_ = y[r]; for (unsigned s = 0; s < ${ROW}; s++) own[s] += z[r*RP + s]*f_; }
            if (it == ${PASSES - 2}) for (unsigned s = 0; s < ${HP}; s++) o[v*${HP} + s] -= own[s];
            for (unsigned s = 0; s < ${HP}; s++) hr[v*${HP} + s] = own[s] + (it >= ${PASSES - 2} ? o[v*${HP} + s] : 0.0f);
          }
          SPREAD(gf[g], g)
        }
        for (unsigned q = 0; q < ${QR}; q++) FOUR(hd, gf, q)
      } else for (unsigned e = 0; e < 4; e++) for (unsigned q = 0; q < ${QR}; q++) hd[e][q] = 0;
      static const float MO[${PASSES}] = { ${MOMENTUM.map((m) => f(m.toFixed(1))).join(', ')} };
      const float on = MO[it];
      for (unsigned e = 0; e < 4; e++) for (unsigned q = 0; q < ${QR}; q++) {
        const float d = de[e][q] - wim*ff[e][q] - hd[e][q], want = d > 0.0f ? kk*d - wq[e][q] : 0.0f;
        const float n_ = pa_max(0.0f, ff[e][q] + (want - ff[e][q])*st[q]);
        ff[e][q] = pa_max(0.0f, n_ + on*(n_ - fo[e][q])); fo[e][q] = n_;
      }
    }
    for (unsigned q = 0; q < ${QR}; q++) FOUR(pc, ff, q)
    ALL4(wn[w_*${S} + k_ + 1] -= wim*ff[e][q]; wd[w_*${POINTS} + k_] = de[e][q] - wim*ff[e][q] - hd[e][q];)
    for (unsigned g = 0; g < 4; g++) {
      const unsigned N = cb[g+1] - cb[g]; const float *A = FQ + (cb[g] - e0)*RP; float *o = F_ + cb[g];
      GATHER(pr[g], g)
      for (unsigned q = 0; q < RP; q += ${HALF}) {
        ${half((j) => `const float *a${j} = A + (q + ${j})*N, p${j} = pr[g][q + ${j}];`)}
        for (unsigned i = 0; i < N; i++) o[i] += ${half((j) => `a${j}[i]*p${j}`, ' + ')};
      }
    }
  } else ALL4(wd[w_*${POINTS} + k_] = de[e][q];)
  #undef FOUR
  #undef SPREAD
  #undef GATHER
  #undef EACH
  #undef ALL4
  for (unsigned k = 0; k < ${WIRES * S}; k++) { w1[k] = w0[k]; w0[k] = wn[k]; }
}`,
  };
};
