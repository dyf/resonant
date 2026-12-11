/**
 * The modal engine's C code, compiled into the same WebAssembly module as the
 * instruments. Instrument-agnostic: a bank of independent two-state
 * recursions whose coefficients src/modal/bank.js derives from the
 * instrument's explicit scheme. Every function takes plain pointers, to wherever
 * the engine allocated them.
 */
export const MODAL_C = `
/* ===== modal engine (src/modal) ===== */
/*
 * Advance n audio samples. Mode i has state x[i] (displacement at the first step
 * of the sample) and y[i] (one simulation step earlier). C holds six arrays of M:
 * the per-sample transition [p00 p01; p10 p11] and the mic weights o0, o1.
 * Up to nh hits: proj[h*M + i] spatial weight, F[(h*n + t)*K + s] kick at step s
 * of sample t; kin[(2s + c)*M + i] carries a kick at step s to the next sample's
 * state, kout[s*M + i] to this sample's mic output.
 */
EXPORT void md_run(unsigned n, unsigned M, unsigned K, float *x, float *y, const float *C, unsigned nh,
                   const float *proj, const float *F, const float *kin, const float *kout, float *tape) {
  const float *p00 = C, *p01 = C + M, *p10 = C + 2*M, *p11 = C + 3*M, *o0 = C + 4*M, *o1 = C + 5*M;
  for (unsigned t = 0; t < n; t++) {
    float out = 0;
    for (unsigned i = 0; i < M; i++) {
      const float a = x[i], b = y[i];
      out += o0[i]*a + o1[i]*b;
      x[i] = p00[i]*a + p01[i]*b;
      y[i] = p10[i]*a + p11[i]*b;
    }
    for (unsigned h = 0; h < nh; h++) {
      const float *f = F + (h*n + t)*K, *pr = proj + h*M;
      for (unsigned s = 0; s < K; s++) {
        const float fs = f[s];
        if (fs == 0) continue;
        const float *ka = kin + (2*s)*M, *kb = kin + (2*s + 1)*M, *ko = kout + s*M;
        for (unsigned i = 0; i < M; i++) { const float g = fs*pr[i]; x[i] += ka[i]*g; y[i] += kb[i]*g; out += ko[i]*g; }
      }
    }
    tape[t] = out;
  }
  /* flush values heading for subnormal floats: WebAssembly doesn't flush them, and arithmetic on them is ~100x slower */
  for (unsigned i = 0; i < M; i++) { if (__builtin_fabsf(x[i]) < 1e-25f && __builtin_fabsf(y[i]) < 1e-25f) { x[i] = 0; y[i] = 0; } }
}
/* q[i] = phi_i . u  (phi: M rows of NI) */
EXPORT void md_project(unsigned M, unsigned NI, const float *phi, const float *u, float *q) {
  for (unsigned i = 0; i < M; i++) {
    const float *p = phi + i*NI; float s = 0;
    for (unsigned c = 0; c < NI; c++) s += p[c]*u[c];
    q[i] = s;
  }
}
/* u = sum_i q[i] phi_i, or sum_i q[i] phi_i^2 when squared */
EXPORT void md_expand(unsigned M, unsigned NI, const float *phi, const float *q, float *u, int squared) {
  for (unsigned c = 0; c < NI; c++) u[c] = 0;
  for (unsigned i = 0; i < M; i++) {
    const float w = q[i]; const float *p = phi + i*NI;
    if (w == 0) continue;
    if (squared) for (unsigned c = 0; c < NI; c++) u[c] += w*p[c]*p[c];
    else for (unsigned c = 0; c < NI; c++) u[c] += w*p[c];
  }
}
`;
