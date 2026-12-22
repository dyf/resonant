/* ===== signal processing after the simulation (src/dsp) =====
 *
 * What runs per sample after the simulations: a pickup's derivative and gain, a string instrument's amp, the
 * sample-rate converter, and the master bus (a small room, a DC blocker, the gain, a look-ahead limiter).
 * Each object is a struct the engine allocates and sets up through the functions below (runtime/src/dsp.cpp);
 * filter designs and the resampler's table are worked out there, at control rate, and handed over.
 */

/* ---- maths (no libm here) ---- */
/* tanh to float precision (about 1e-7): what the clipping stages need, at a fraction of a double exp's cost */
static inline float dsp_expf(float x) {
  if (x > 80.0f) x = 80.0f;
  const float kf = __builtin_floorf(x * 1.44269504f + 0.5f);
  const float r = (x - kf * 0.693145752f) - kf * 1.42860677e-6f;
  float p = 1.0f / 5040.0f;
  p = p * r + 1.0f / 720.0f; p = p * r + 1.0f / 120.0f; p = p * r + 1.0f / 24.0f; p = p * r + 1.0f / 6.0f;
  p = p * r + 0.5f; p = p * r + 1.0f; p = p * r + 1.0f;
  union { float f; unsigned u; } s;
  s.u = (unsigned)((int)kf + 127) << 23;
  return p * s.f;
}
static inline double dsp_tanh(double xd) {
  const float x = (float)xd, a = x < 0 ? -x : x;
  float t;
  if (a > 9.0f) t = 1.0f;
  else if (a < 0.004f) { const float a2 = a * a; t = a * (1.0f - a2 * (1.0f / 3.0f - a2 * (2.0f / 15.0f))); }
  else { const float e = dsp_expf(2.0f * a); t = 1.0f - 2.0f / (e + 1.0f); }
  return x < 0 ? -t : t;
}

/* ---- a biquad (transposed direct form II) ---- */
typedef struct { double b0, b1, b2, a1, a2; } dsp_bq;
static inline double dsp_bq_run(const dsp_bq *f, double *z, double v) {
  const double y = f->b0 * v + z[0];
  z[0] = f->b1 * v - f->a1 * y + z[1];
  z[1] = f->b2 * v - f->a2 * y;
  return y;
}

/* ---- a pickup: displacement, velocity or acceleration (differences), times a gain; to an acceleration, lows times the
   velocity: a mic close to a plate hears its long, low waves more (the short ones cancel before they reach it). cancel:
   a bare plate's lowest tones hardly sound, as the air runs round its rim from one face to the other: two one-pole
   high-passes, cancel their coefficient (0: none). l1 and l2, what they take away, outlive a new rate or gain ---- */
typedef struct { int kind; float g, a1, a2, lows, cancel, l1, l2; } dsp_pickup;
EXPORT unsigned dsp_pickup_size(void) { return sizeof(dsp_pickup); }
EXPORT void dsp_pickup_init(dsp_pickup *p, int kind, float g, float lows, float cancel) { p->kind = kind; p->g = g; p->lows = lows; p->cancel = cancel; p->a1 = 0; p->a2 = 0; }
/* the two samples before the next one */
EXPORT void dsp_pickup_past(dsp_pickup *p, float before, float last) { p->a2 = before; p->a1 = last; }
EXPORT void dsp_pickup_run(dsp_pickup *p, float *x, unsigned n) {
  float a1 = p->a1, a2 = p->a2;
  const float g = p->g, lows = p->lows;
  for (unsigned i = 0; i < n; i++) {
    const float v = x[i];
    x[i] = (p->kind == 2 ? v - 2 * a1 + a2 + lows * (v - a1) : p->kind == 1 ? v - a1 : v) * g;
    a2 = a1; a1 = v;
  }
  p->a1 = a1; p->a2 = a2;
  if (p->cancel == 0) return;
  float l1 = p->l1, l2 = p->l2;
  for (unsigned i = 0; i < n; i++) {
    l1 += p->cancel * (x[i] - l1);
    const float y = x[i] - l1;
    l2 += p->cancel * (y - l2);
    x[i] = y - l2;
  }
  p->l1 = l1; p->l2 = l2;
}

/* ---- a string instrument's amp: filters, one or two clipping stages (two at twice the rate), filters ---- */
#define AMP_BQ 16
typedef struct {
  dsp_bq f[AMP_BQ];            /* pre[npre], os[nos] (around the clipping, at twice the rate), post[npost] */
  double z[2 * AMP_BQ];
  int npre, nos, npost, stages;
  double g, bias, b0, post, in, out;
} dsp_amp;
EXPORT unsigned dsp_amp_size(void) { return sizeof(dsp_amp); }
EXPORT void dsp_amp_reset(dsp_amp *a) { for (int i = 0; i < 2 * AMP_BQ; i++) a->z[i] = 0; }
EXPORT void dsp_amp_cfg(dsp_amp *a, int npre, int nos, int npost, int stages, double g, double bias, double post, double in, double out) {
  a->npre = npre; a->nos = nos; a->npost = npost; a->stages = stages;
  a->g = g; a->bias = bias; a->b0 = dsp_tanh(bias); a->post = post; a->in = in; a->out = out;
}
EXPORT void dsp_amp_bq(dsp_amp *a, int k, double b0, double b1, double b2, double a1, double a2) {
  if (k < 0 || k >= AMP_BQ) return;
  a->f[k].b0 = b0; a->f[k].b1 = b1; a->f[k].b2 = b2; a->f[k].a1 = a1; a->f[k].a2 = a2;
}
/* x in place: in gain, the amp, out gain */
EXPORT void dsp_amp_run(dsp_amp *a, float *x, unsigned n) {
  const int np = a->npre, no = a->nos, nq = a->npost;
  for (unsigned i = 0; i < n; i++) {
    double v = x[i] * a->in;
    int k = 0;
    for (; k < np; k++) v = dsp_bq_run(&a->f[k], &a->z[2 * k], v);
    if (a->stages == 1) v = a->post * (dsp_tanh(a->g * v + a->bias) - a->b0);
    else {
      /* twice the rate: the sample and a zero (the low-passes fill in), clip, low-pass, keep the first;
         both sub-samples go through the same filters' state, one after the other */
      double o = 0;
      for (int s = 0; s < 2; s++) {
        double u = dsp_bq_run(&a->f[k], &a->z[2 * k], s == 0 ? 2 * v : 0);
        u = dsp_tanh(a->g * u);                              /* the first stage: soft */
        u = dsp_tanh(1.8 * u + a->bias) - a->b0;             /* the second: harder, a little lopsided */
        u = dsp_bq_run(&a->f[k + 1], &a->z[2 * (k + 1)], u);
        if (s == 0) o = u;
      }
      v = a->post * o;
    }
    k = np + no;
    for (int q = 0; q < nq; q++, k++) v = dsp_bq_run(&a->f[k], &a->z[2 * k], v);
    x[i] = (float)(v * a->out);
  }
}

/* ---- streaming sample-rate converter: windowed sinc from a polyphase table (made in JavaScript) ---- */
#define RS_TAPS 32
#define RS_PHASES 256
#define RS_HIST 16384
#define RS_IN 4096                 /* the most input one call takes (dsp.js splits longer) */
typedef struct {
  float table[(RS_PHASES + 1) * RS_TAPS];
  float hist[RS_HIST];
  double pos, step;
  unsigned len;
} dsp_rs;
EXPORT unsigned dsp_rs_size(void) { return sizeof(dsp_rs); }
EXPORT unsigned dsp_rs_in_max(void) { return RS_IN; }
EXPORT float *dsp_rs_table(dsp_rs *r) { return r->table; }
EXPORT void dsp_rs_init(dsp_rs *r, double step) {
  r->step = step; r->len = RS_TAPS; r->pos = RS_TAPS;
  for (unsigned i = 0; i < RS_HIST; i++) r->hist[i] = 0;
}
/* n <= RS_IN inputs; writes up to ceil(n/step) + 2 outputs; returns how many */
EXPORT unsigned dsp_rs_push(dsp_rs *r, const float *x, unsigned n, float *out) {
  if (n > RS_IN) n = RS_IN;
  float *all = r->hist;
  for (unsigned i = 0; i < n; i++) all[r->len + i] = x[i];
  r->len += n;
  const float *T = r->table;
  const double last = (double)r->len - RS_TAPS / 2;
  double pos = r->pos;
  unsigned no = 0;
  while (pos + RS_TAPS / 2 - 1 < last) {
    const int m = (int)pos;                       /* pos >= 0 */
    const double f = (pos - m) * RS_PHASES;
    const int p = (int)f;
    const float a = (float)(f - p);
    const float *t0 = T + p * RS_TAPS, *t1 = t0 + RS_TAPS;
    const int base = m - (RS_TAPS / 2 - 1);
    float s = 0;
    for (int t = 0; t < RS_TAPS; t++) {
      const int i = base + t;
      if (i >= 0) s += all[i] * (t0[t] + a * (t1[t] - t0[t]));
    }
    out[no++] = s; pos += r->step;
  }
  /* keep enough history for the next call */
  int keep = (int)pos - (RS_TAPS - 1);
  if (keep < 0) keep = 0;
  for (unsigned i = keep; i < r->len; i++) all[i - keep] = all[i];
  r->len -= keep; r->pos = pos - keep;
  return no;
}

/* ---- look-ahead peak limiter, stereo-linked ---- */
#define LIM_MAX 2048
typedef struct {
  float dl[2][LIM_MAX];
  float qg[LIM_MAX + 2];
  long long qt[LIM_MAX + 2];
  long long t;
  int L, di, qh, qn;
  float ceiling, g, att, rel, minGain;
} dsp_lim;
EXPORT unsigned dsp_lim_size(void) { return sizeof(dsp_lim); }
EXPORT int dsp_lim_init(dsp_lim *z, int L, float ceiling, float att, float rel) {
  if (L < 1) L = 1;
  if (L > LIM_MAX) L = LIM_MAX;
  z->L = L; z->ceiling = ceiling; z->att = att; z->rel = rel;
  z->di = 0; z->qh = 0; z->qn = 0; z->t = 0; z->g = 1; z->minGain = 1;
  for (int c = 0; c < 2; c++) for (int i = 0; i < LIM_MAX; i++) z->dl[c][i] = 0;
  return L;
}
EXPORT float dsp_lim_min(dsp_lim *z, int clear) { const float m = z->minGain; if (clear) z->minGain = 1; return m; }
EXPORT float dsp_lim_gain(dsp_lim *z) { return z->g; }
static inline float dsp_knee(float x) {
  const float a = x < 0 ? -x : x;
  if (a < 0.97f) return x;
  const float y = 0.97f + 0.03f * (float)dsp_tanh((a - 0.97f) / 0.03f);
  return x < 0 ? -y : y;
}
EXPORT void dsp_lim_run(dsp_lim *z, float *l, float *r, unsigned n) {
  const int L = z->L, Q = L + 2;
  for (unsigned i = 0; i < n; i++) {
    const float a = l[i], b = r[i];
    const float aa = a < 0 ? -a : a, bb = b < 0 ? -b : b, pk = aa > bb ? aa : bb;
    const float need = pk > z->ceiling ? z->ceiling / pk : 1.0f;
    const long long t = z->t++;
    /* push: drop queued gains no smaller than this one (they can never be the window's minimum again) */
    while (z->qn > 0 && z->qg[(z->qh + z->qn - 1) % Q] >= need) z->qn--;
    z->qg[(z->qh + z->qn) % Q] = need; z->qt[(z->qh + z->qn) % Q] = t; z->qn++;
    while (z->qt[z->qh] <= t - L - 1) { z->qh = (z->qh + 1) % Q; z->qn--; }
    const float target = z->qg[z->qh];
    z->g += (target - z->g) * (target < z->g ? z->att : z->rel);
    if (z->g < z->minGain) z->minGain = z->g;
    /* the delayed sample, at the gain worked out for it */
    const int j = z->di;
    const float y0 = z->dl[0][j] * z->g, y1 = z->dl[1][j] * z->g;
    z->dl[0][j] = a; z->dl[1][j] = b; z->di = (j + 1) % L;
    l[i] = dsp_knee(y0); r[i] = dsp_knee(y1);
  }
}

/* ---- the master bus: a small room (Freeverb's combs and allpasses), a DC blocker, the gain, the limiter ---- */
#define ROOM_LEN 8192
typedef struct { float b[ROOM_LEN]; int n, i; float f; } dsp_line;
typedef struct {
  dsp_line c[2][8], a[2][4];
  float fb, damp, send, gain;
  float x1[2], y1[2];
  dsp_lim lim;
} dsp_bus;
EXPORT unsigned dsp_bus_size(void) { return sizeof(dsp_bus); }
EXPORT dsp_lim *dsp_bus_lim(dsp_bus *b) { return &b->lim; }
EXPORT void dsp_bus_init(dsp_bus *b, float sr) {
  static const int combs[8] = { 1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617 }, aps[4] = { 556, 441, 341, 225 };
  const float k = sr / 44100.0f;
  for (int ch = 0; ch < 2; ch++) {
    for (int i = 0; i < 8; i++) {
      dsp_line *d = &b->c[ch][i];
      int n = (int)((combs[i] + 23 * ch) * k + 0.5f); if (n < 1) n = 1; if (n > ROOM_LEN) n = ROOM_LEN;
      d->n = n; d->i = 0; d->f = 0; for (int j = 0; j < ROOM_LEN; j++) d->b[j] = 0;
    }
    for (int i = 0; i < 4; i++) {
      dsp_line *d = &b->a[ch][i];
      int n = (int)((aps[i] + 23 * ch) * k + 0.5f); if (n < 1) n = 1; if (n > ROOM_LEN) n = ROOM_LEN;
      d->n = n; d->i = 0; d->f = 0; for (int j = 0; j < ROOM_LEN; j++) d->b[j] = 0;
    }
    b->x1[ch] = 0; b->y1[ch] = 0;
  }
  b->fb = 0.8f; b->damp = 0.3f; b->send = 0.15f; b->gain = 1;
}
EXPORT void dsp_bus_set(dsp_bus *b, float gain, float send) { b->gain = gain; b->send = send; }
/* l, r: the dry mix, in place; wet: the mono send to the room (before b->send) */
EXPORT void dsp_bus_run(dsp_bus *b, float *l, float *r, const float *wet, unsigned n) {
  for (unsigned i = 0; i < n; i++) {
    const float x = wet[i] * b->send;
    for (int ch = 0; ch < 2; ch++) {
      float y = 0;
      for (int k = 0; k < 8; k++) {
        dsp_line *c = &b->c[ch][k];
        const float v = c->b[c->i];
        c->f = v * (1 - b->damp) + c->f * b->damp;
        c->b[c->i] = x + c->f * b->fb; c->i = c->i + 1 == c->n ? 0 : c->i + 1; y += v;
      }
      for (int k = 0; k < 4; k++) {
        dsp_line *a = &b->a[ch][k];
        const float v = a->b[a->i];
        a->b[a->i] = y + v * 0.5f; a->i = a->i + 1 == a->n ? 0 : a->i + 1; y = v - y;
      }
      float *o = ch ? r : l;
      const float s = o[i] + y * 0.03f;
      const float d = s - b->x1[ch] + 0.996f * b->y1[ch];   /* DC blocker */
      b->x1[ch] = s; b->y1[ch] = d;
      o[i] = d * b->gain;
    }
  }
  dsp_lim_run(&b->lim, l, r, n);
}
