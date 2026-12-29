/* What runs per sample after the simulations (dsp_blocks.c), as the rest of the engine calls it (dsp.cpp, which works out the
 * filters and the tables). Each block's memory is the caller's: its _size() in bytes, on a 16-byte boundary, all 0 before the block
 * is set up. */
#ifndef RESONANT_DSP_BLOCKS_H
#define RESONANT_DSP_BLOCKS_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct dsp_pickup dsp_pickup;
typedef struct dsp_amp dsp_amp;
typedef struct dsp_rs dsp_rs;
typedef struct dsp_lim dsp_lim;
typedef struct dsp_bus dsp_bus;

unsigned dsp_pickup_size(void);
void dsp_pickup_init(dsp_pickup *p, int kind, float g, float lows);
void dsp_pickup_past(dsp_pickup *p, float before, float last);   /* the two samples before the next one */
void dsp_pickup_run(dsp_pickup *p, float *x, unsigned n);

unsigned dsp_amp_size(void);
void dsp_amp_reset(dsp_amp *a);
void dsp_amp_cfg(dsp_amp *a, int npre, int nos, int npost, int stages, double g, double bias, double post, double in, double out);
void dsp_amp_bq(dsp_amp *a, int k, double b0, double b1, double b2, double a1, double a2);   /* its k-th filter */
void dsp_amp_run(dsp_amp *a, float *x, unsigned n);

unsigned dsp_rs_size(void);
unsigned dsp_rs_in_max(void);                                    /* the most input one push takes */
float *dsp_rs_table(dsp_rs *r);
void dsp_rs_init(dsp_rs *r, double step);
unsigned dsp_rs_push(dsp_rs *r, const float *x, unsigned n, float *out);   /* returns how many came out */

unsigned dsp_lim_size(void);
int dsp_lim_init(dsp_lim *z, int L, float ceiling, float att, float rel);
float dsp_lim_min(dsp_lim *z, int clear);                        /* its least gain since it was last cleared */
float dsp_lim_gain(dsp_lim *z);
void dsp_lim_run(dsp_lim *z, float *l, float *r, unsigned n);

unsigned dsp_bus_size(void);
dsp_lim *dsp_bus_lim(dsp_bus *b);
void dsp_bus_init(dsp_bus *b, float sr);
void dsp_bus_set(dsp_bus *b, float gain, float send);
void dsp_bus_run(dsp_bus *b, float *l, float *r, const float *wet, unsigned n);

#ifdef __cplusplus
}
#endif
#endif
