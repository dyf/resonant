/**
 * The kick drum's C code (src/kick/model.js describes the physics), compiled
 * into the same WebAssembly module as the instruments. One explicit step per
 * sample:
 *   - every mode advances with its own exact frequency and decay;
 *   - the air modes and the room push on the modes with forces computed from
 *     the current state (explicit);
 *   - the beater contact is implicit: its force is solved (Newton) together with
 *     where it leaves the head and the beater, so a stiff felt or plastic face
 *     on a tight head cannot destabilise the step;
 *   - tension modulation enters through a scalar auxiliary variable (SAV), so
 *     the modified energy can only fall however hard the beater hits.
 * The state and parameters live in one block on the heap: a header of 64
 * words (below) followed by the arrays it points to (word offsets).
 */
export const KK = {
  // u32 words
  M: 0, Mb: 1, NC: 2, DLEN: 3, DPOS: 4,
  // f32 words
  h: 8, betaB: 9, betaR: 10, r: 11, eps: 12,
  Mm: 13, Rm: 14, Mf: 15, Rf: 16, Cf: 17, UMm: 18, UMf0: 19, UMf1: 20, Qf0: 21, Qf1: 22,
  zb: 23, vb: 24, mb: 25, Kb: 26, pb: 27, lb: 28, hold: 29, dprev: 30, gFront: 31, UrPrev: 32, UbPrev: 33,
  Fc: 34, Gb: 35, wm1: 36, wm2: 37, gTop: 38,   // the close mic: its last two head readings, its gain
  // u32 word offsets of the arrays
  A1: 40, A2: 41, UD: 42, UDH: 43, LAM: 44, KIN: 45, VOL: 46, u: 47, up: 48, F: 49,
  CW: 50, B1: 51, B2: 52, CUDH: 53, OUT: 54, q: 55, qp: 56, z: 57, rowPtr: 58, col: 59, val: 60, dbuf: 61, TOP: 62,
  HEADER: 64,
};

export const KICK_C = `
/* ===== kick drum (src/kick) ===== */
static float kk_powf(float x, float p) {   /* x > 0; exp(p log x) by bit tricks + polynomials (no libm) */
  union { float f; unsigned u; } v = { x };
  float e = (float)(int)((v.u >> 23) & 255u) - 127.0f;
  v.u = (v.u & 0x007fffffu) | 0x3f800000u;            /* mantissa in [1, 2) */
  float m = v.f, t = (m - 1.0f) / (m + 1.0f), t2 = t * t;
  float lg = 2.0f * t * (1.0f + t2 * (0.33333333f + t2 * (0.2f + t2 * (0.14285714f + t2 * 0.11111111f))));
  float y = p * (lg + e * 0.69314718f);               /* p * ln x */
  if (y < -80.0f) return 0.0f;
  if (y > 80.0f) y = 80.0f;
  float k = __builtin_floorf(y * 1.44269504f), f = y - k * 0.69314718f;
  float ex = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.04166667f + f * (0.00833333f + f * 0.00138889f)))));
  union { float f; unsigned u; } s; s.u = (unsigned)((int)k + 127) << 23;
  return ex * s.f;
}

/* Run n samples; inside-mic pressure to tin[t], the outside mics' to tfr[t]: gFront times the front mic's (far
   field, 1 m) plus gTop times the close mic's (Rayleigh's integral over the batter: sum TOP_i a_i'', no travel time). */
EXPORT void kk_run(unsigned *H, unsigned n, float *tin, float *tfr) {
  float *Hf = (float *)H, *base = (float *)H;
  const unsigned M = H[0], Mb = H[1], NC = H[2], DLEN = H[3];
  const float h = Hf[8], betaB = Hf[9], betaR = Hf[10], eps = Hf[12];
  const float Mm = Hf[13], Rm = Hf[14], Mf = Hf[15], Rf = Hf[16], Cf = Hf[17];
  const float mb = Hf[25], Kb = Hf[26], pb = Hf[27], lb = Hf[28], gFront = Hf[31];
  const float *A1 = base + H[40], *A2 = base + H[41], *UD = base + H[42], *UDH = base + H[43], *LAM = base + H[44],
              *KIN = base + H[45], *VOL = base + H[46], *CW = base + H[50], *B1 = base + H[51], *B2 = base + H[52],
              *CUDH = base + H[53], *OUT = base + H[54], *val = base + H[60];
  float *u = base + H[47], *up = base + H[48], *F = base + H[49], *q = base + H[55], *qp = base + H[56], *z = base + H[57], *dbuf = base + H[61];
  const float *TOP = base + H[62], gTop = Hf[38];
  float wm1 = Hf[36], wm2 = Hf[37];
  const unsigned *rowPtr = H + H[58], *col = H + H[59];
  float r = Hf[11], UMm = Hf[18], UMf0 = Hf[19], UMf1 = Hf[20], Qf0 = Hf[21], Qf1 = Hf[22];
  float zb = Hf[23], vb = Hf[24], hold = Hf[29], dprev = Hf[30], UrPrev = Hf[32], UbPrev = Hf[33];
  unsigned dpos = H[4];
  float Fc = 0, Gb = 0;
  for (unsigned t = 0; t < n; t++) {
    /* the state's tension measures, the head under the beater, each face's outward volume velocity */
    float Gr = 0, wb = 0, Ub = 0, Ur = 0;
    Gb = 0;
    for (unsigned i = 0; i < Mb; i++) { const float a = u[i]; Gb += LAM[i]*a*a; wb += KIN[i]*a; Ub -= VOL[i]*(a - up[i]); }
    for (unsigned i = Mb; i < M; i++) { const float a = u[i]; Gr += LAM[i]*a*a; Ur -= VOL[i]*(a - up[i]); }
    Ub /= h; Ur /= h;
    /* air: z_k = c_k . u, and the pressure force -c_k (w_k q_k + z_k) */
    for (unsigned k = 0; k < NC; k++) {
      float s = 0;
      for (unsigned o = rowPtr[k]; o < rowPtr[k + 1]; o++) s += val[o]*u[col[o]];
      z[k] = s;
      const float tk = CW[k]*q[k] + s;
      for (unsigned o = rowPtr[k]; o < rowPtr[k + 1]; o++) F[col[o]] -= val[o]*tk;
    }
    (void)wb;
    /* room: a mass in parallel with a resistance on the total volume velocity (monopole), and per face a mass in
       parallel with resistance + compliance (resistance ~ w^4 at low frequency, rho c / area above ka ~ 1) */
    const float pm = Rm*(Ub + Ur - UMm); UMm += h*pm/Mm;
    const float pfb = Rf*(Ub - UMf0) + Qf0/Cf; UMf0 += h*pfb/Mf; Qf0 += h*(Ub - UMf0);
    const float pfr = Rf*(Ur - UMf1) + Qf1/Cf; UMf1 += h*pfr/Mf; Qf1 += h*(Ur - UMf1);
    /* tension modulation (SAV): V = h^2 (betaB Gb^2 + betaR Gr^2), g = grad V / sqrt(2 (V + eps)) */
    const float V = betaB*Gb*Gb + betaR*Gr*Gr, rinv = 1.0f / __builtin_sqrtf(2.0f*(V + eps));
    const float cb = 4.0f*betaB*Gb*rinv, cr = 4.0f*betaR*Gr*rinv;
    const float prb = pm + pfb, prr = pm + pfr;
    float p1 = 0, p2 = 0, wp = 0, ck = 0, s1 = 0;
    for (unsigned i = 0; i < Mb; i++) {
      const float a = u[i], f = F[i] + VOL[i]*prb;
      const float ul = A1[i]*a - A2[i]*up[i] + UDH[i]*f, g = cb*LAM[i]*a, kd = UDH[i]*KIN[i];
      p1 += g*(ul - up[i]); p2 += UD[i]*g*g; F[i] = ul;
      wp += KIN[i]*ul; ck += KIN[i]*kd; s1 += g*kd;
    }
    /* beater contact F = K d^p (1 + lam d'), d = beater - head under it, solved at the new step:
       d'(F) = d0 - c F (the head gives way through every mode, the beater through its mass) */
    {
      const float zp = zb + h*vb + h*h*hold/mb, d0 = zp - wp, c = ck + h*h/mb;
      Fc = 0;
      if (d0 > 0) {
        float lo = 0, hi = d0 / c, F = Hf[34] > 0 && Hf[34] < hi ? Hf[34] : 0.5f*hi;
        for (int it = 0; it < 30; it++) {
          const float d = d0 - c*F, dr = (d - dprev) / h, dp = kk_powf(d, pb - 1.0f);
          float damp = 1.0f + lb*dr; if (damp < 0) damp = 0;
          const float phi = Kb*dp*d*damp, res = F - phi;
          if (res > 0) hi = F; else lo = F;
          const float dphi = Kb*(pb*dp*damp + dp*d*lb/h) * c;      /* -d phi / dF */
          float Fn = F - res / (1.0f + dphi);
          if (!(Fn > lo && Fn < hi)) Fn = 0.5f*(lo + hi);
          if (__builtin_fabsf(Fn - F) <= 1e-6f*F + 1e-9f) { F = Fn; break; }
          F = Fn;
        }
        Fc = F;
      }
      dprev = d0 - c*Fc;
      /* a held beater: the foot and leg behind it soak up its motion (about 150 N s/m) */
      vb += (hold - Fc - (hold > 0 ? 150.0f*vb : 0.0f)) / mb * h; zb += vb*h;
      if (hold == 0 && zb < -0.01f && vb < 0) vb = 0;   /* back on the pedal */
      p1 += s1*Fc;
    }
    for (unsigned i = Mb; i < M; i++) {
      const float a = u[i], f = F[i] + VOL[i]*prr;
      const float ul = A1[i]*a - A2[i]*up[i] + UDH[i]*f, g = cr*LAM[i]*a;
      p1 += g*(ul - up[i]); p2 += UD[i]*g*g; F[i] = ul;
    }
    const float gy = p1 - r*p2, bt = gy / (4.0f + p2), corr = r + bt;
    r = r + 0.5f*(gy - bt*p2); if (r < 0) r = 0;    /* r >= 0: clamping only removes energy */
    float wm = 0;
    for (unsigned i = 0; i < Mb; i++) { const float un = F[i] + UDH[i]*KIN[i]*Fc - UD[i]*cb*LAM[i]*u[i]*corr; up[i] = u[i]; u[i] = un; F[i] = 0; wm += TOP[i]*un; }
    for (unsigned i = Mb; i < M; i++) { const float un = F[i] - UD[i]*cr*LAM[i]*u[i]*corr; up[i] = u[i]; u[i] = un; F[i] = 0; }
    float pin = 0;
    for (unsigned k = 0; k < NC; k++) {
      const float qn = B1[k]*q[k] - B2[k]*qp[k] - CUDH[k]*CW[k]*z[k];
      qp[k] = q[k]; q[k] = qn;
      pin += OUT[k]*(CW[k]*qn + z[k]);
    }
    /* front: far-field monopoles of each face's volume acceleration, the batter's delayed by the shell */
    const float aB = (Ub - UbPrev) / h, aR = (Ur - UrPrev) / h;
    UbPrev = Ub; UrPrev = Ur;
    const float aBd = dbuf[dpos]; dbuf[dpos] = aB; dpos = dpos + 1 == DLEN ? 0 : dpos + 1;
    const float top = (wm - 2.0f*wm1 + wm2) / (h*h); wm2 = wm1; wm1 = wm;
    tin[t] = pin; tfr[t] = gFront*(aR + aBd) + gTop*top;
  }
  for (unsigned i = 0; i < M; i++) { if (__builtin_fabsf(u[i]) < 1e-20f && __builtin_fabsf(up[i]) < 1e-20f) { u[i] = 0; up[i] = 0; } }
  Hf[11] = r; Hf[18] = UMm; Hf[19] = UMf0; Hf[20] = UMf1; Hf[21] = Qf0; Hf[22] = Qf1;
  Hf[23] = zb; Hf[24] = vb; Hf[29] = hold; Hf[30] = dprev; Hf[32] = UrPrev; Hf[33] = UbPrev; Hf[34] = Fc; Hf[35] = Gb; H[4] = dpos; Hf[36] = wm1; Hf[37] = wm2;
}
`;
