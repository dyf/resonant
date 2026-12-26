// A C interface to the runtime's modules for the differential tests (test/runtime): Node drives this, built by
// Emscripten, and the JavaScript module on the same inputs. Test-only: the engine's real interface is messages.
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "resonant/params.hpp"
#include "resonant/pmath.hpp"
#include "resonant/spec.hpp"

using namespace resonant;

#define API extern "C" __attribute__((used, visibility("default")))

namespace {
const Layout &layoutOf(int s) {
  static std::vector<Layout> all;
  if (all.empty())
    for (const Spec &x : specs()) all.push_back(layout(x));
  return all[std::size_t(s)];
}
}  // namespace

API int rs_spec_count() { return int(specs().size()); }
API const char *rs_spec_id(int s) { return specs()[std::size_t(s)].id.c_str(); }
// module 9: the controls as physics (src/lang/control.js); in: the inputs in order (rs_control_input)
API int rs_control_inputs(int s) { return int(specs()[std::size_t(s)].control.inputs.size()); }
API const char *rs_control_input(int s, int i) { return specs()[std::size_t(s)].control.inputs[std::size_t(i)].first.c_str(); }
API double rs_control_default(int s, int i) { return specs()[std::size_t(s)].control.inputs[std::size_t(i)].second; }
API int rs_control_outputs(int s) { const Spec &x = specs()[std::size_t(s)]; return int(x.params.size() + x.control.extra.size()); }
API double rs_control_steps(int s, const double *in, double fs, double R) { return specs()[std::size_t(s)].control.steps(in, fs, R); }
API void rs_control_params(int s, const double *in, double fs, double K, double R, double *out) { specs()[std::size_t(s)].control.params(in, fs, K, R, out); }
// a setting function from names and values (nan: unset), through stepsFor and paramsFor
API unsigned rs_steps_for(int s, const char *names, const double *v, int n, double fs, double R) {
  std::vector<std::string> ns; std::string cur;
  for (const char *c = names;; c++) { if (*c == ',' || !*c) { ns.push_back(cur); cur.clear(); if (!*c) break; } else cur += *c; }
  const Setting ui = [&](std::string_view k) -> std::optional<double> {
    for (int i = 0; i < n; i++) if (ns[std::size_t(i)] == k && v[i] == v[i]) return v[i];
    return std::nullopt;
  };
  return stepsFor(specs()[std::size_t(s)], ui, fs, R);
}
API unsigned rs_params_for(int s, const char *names, const double *v, int n, double fs, unsigned K, double R, double *out) {
  std::vector<std::string> ns; std::string cur;
  for (const char *c = names;; c++) { if (*c == ',' || !*c) { ns.push_back(cur); cur.clear(); if (!*c) break; } else cur += *c; }
  const Setting ui = [&](std::string_view k) -> std::optional<double> {
    for (int i = 0; i < n; i++) if (ns[std::size_t(i)] == k && v[i] == v[i]) return v[i];
    return std::nullopt;
  };
  const std::vector<double> P = paramsFor(specs()[std::size_t(s)], ui, fs, K, R);
  std::copy(P.begin(), P.end(), out);
  return unsigned(P.size());
}
API double rs_pm_log(double x) { return pm::log(x); }
API double rs_pm_pow(double a, double b) { return pm::pow(a, b); }

API unsigned rs_layout_size(int s) { return unsigned(layoutOf(s).size); }
API int rs_layout_off(int s, const char *name) { return layoutOf(s).off(name); }

API Excitation *rs_ex_new() { return new Excitation(); }
API void rs_ex_free(Excitation *ex) { delete ex; }

// fields, by number (test/runtime/params.test.js FIELDS)
enum { F_FINGER, F_FX, F_FY, F_FRAD, F_PRESS, F_RUB, F_MK, F_SEED, F_SAMP, F_AZ, F_AV, F_AT, F_AW, F_NHITS, F_LASTHIT };
API void rs_ex_set(Excitation *ex, int f, double v) {
  switch (f) {
    case F_FINGER: ex->finger = v != 0; break;
    case F_FX: ex->fpos[0] = v; break;
    case F_FY: ex->fpos[1] = v; break;
    case F_FRAD: ex->frad = v; break;
    case F_PRESS: ex->press = v; break;
    case F_RUB: ex->rub = v; break;
    case F_MK: ex->mk = std::uint32_t(v); break;
    case F_SEED: ex->seed = std::uint32_t(v); break;
    case F_SAMP: ex->samp = v; break;
    case F_AZ: ex->act.z = v; break;
    case F_AV: ex->act.v = v; break;
    case F_AT: ex->act.T = v; break;
    case F_AW: ex->act.w = v; break;
  }
}
API double rs_ex_get(const Excitation *ex, int f) {
  switch (f) {
    case F_FINGER: return ex->finger;
    case F_FX: return ex->fpos[0];
    case F_FY: return ex->fpos[1];
    case F_FRAD: return ex->frad;
    case F_PRESS: return ex->press;
    case F_RUB: return ex->rub;
    case F_MK: return ex->mk;
    case F_SEED: return ex->seed;
    case F_SAMP: return ex->samp;
    case F_AZ: return ex->act.z;
    case F_AV: return ex->act.v;
    case F_AT: return ex->act.T;
    case F_AW: return ex->act.w;
    case F_NHITS: return double(ex->hits.size());
    case F_LASTHIT: return ex->lastHit;
  }
  return 0;
}
// the excitation's ramps in spec.ramps order (n of them), each from, to, t0, t1 (as src/engine/params.js keeps them)
API void rs_ex_ramps(Excitation *ex, const double *r, unsigned n) {
  ex->ramps.clear();
  for (unsigned i = 0; i < n; i++) ex->ramps.push_back({r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]});
}
// lastHit (samples)
API void rs_ex_last_hit(Excitation *ex, double v) { ex->lastHit = v; }
API int rs_ex_active(const Excitation *ex) { return fingerActive(*ex); }

API void rs_add_hit(Excitation *ex, double x, double y, double w, double amp, double durS, double startS) {
  addHit(*ex, {x, y, w, amp, durS, startS});
}
API void rs_ramp_to(int s, Excitation *ex, const double *P, const double *prev, double fs, int stepsChanged, double over) {
  rampTo(*ex, specs()[std::size_t(s)], P, prev, fs, stepsChanged != 0, over);
}
API void rs_pack(int s, Excitation *ex, const double *P, unsigned K, unsigned k, double fs, void *out) {
  packParams(specs()[std::size_t(s)], layoutOf(s), *ex, P, K, k, fs, out);
}
API void rs_advance(Excitation *ex, unsigned k, double fs) { advance(*ex, k, fs); }
API void rs_retime(const float *cur, const float *prev, float *out, unsigned n, double ratio) { retime(cur, prev, out, n, ratio); }
API void rs_laplacian(unsigned G, const std::uint32_t *ix, unsigned nix, const float *v, float *out, unsigned n) {
  gridLaplacian(G, ix, nix, v, out, n);
}

// ---- module 2: grids
#include "resonant/grid.hpp"

API Grid *rs_grid_new(int s, unsigned G, double R, const char *shape) { return new Grid(buildGrid(specs()[std::size_t(s)], G, R, shape)); }
API void rs_grid_free(Grid *g) { delete g; }
API unsigned rs_grid_nix(const Grid *g) { return unsigned(g->ix.size()); }
// what: 0 inside (u8), 1 ix (u32), 2 tex (u8), 3 lo (u32), 4 hi (u32), 10 + f field f (f32)
API const void *rs_grid_data(const Grid *g, int what) {
  switch (what) {
    case 0: return g->inside.data();
    case 1: return g->ix.data();
    case 2: return g->tex.data();
    case 3: return g->lo.data();
    case 4: return g->hi.data();
  }
  return g->fields[std::size_t(what - 10)].data();
}
API unsigned rs_grid_nearest(const Grid *g, double x, double y) { return nearestInside(*g, x, y); }

// ---- module 3: the DSP's design, and its blocks
#include <cmath>

#include "resonant/dsp.hpp"

namespace {
AmpKnobs knobs(double tone, double drive, double mid, double inGain) {
  AmpKnobs k;   // NaN: unset
  if (!std::isnan(tone)) k.tone = tone;
  if (!std::isnan(drive)) k.drive = drive;
  if (!std::isnan(mid)) k.mid = mid;
  if (!std::isnan(inGain)) k.inGain = inGain;
  return k;
}
}  // namespace

// out: npre, nos, npost, stages, g, bias, level, then each biquad's b0 b1 b2 a1 a2; returns how many written
API unsigned rs_amp_design(double fs, int guitar, double tone, double drive, double mid, double inGain, double *out) {
  const AmpDesign c = ampDesign(fs, guitar ? AmpKind::guitar : AmpKind::bass, knobs(tone, drive, mid, inGain));
  unsigned n = 0;
  for (double v : {double(c.pre.size()), double(c.os.size()), double(c.post.size()), double(c.stages), c.g, c.bias, c.level}) out[n++] = v;
  for (const auto *list : {&c.pre, &c.os, &c.post})
    for (const Biquad &f : *list)
      for (double v : {f.b0, f.b1, f.b2, f.a1, f.a2}) out[n++] = v;
  return n;
}
API double rs_amp_gain(int guitar, double tone, double drive, double mid, double inGain) {
  return ampGain(guitar ? AmpKind::guitar : AmpKind::bass, knobs(tone, drive, mid, inGain));
}
API double rs_pickup_gain(int kind, double gain, double ref, double fs) { return pickupGain(kind, gain, ref, fs); }
API void rs_resample_table(double inRate, double outRate, float *out) {
  const std::vector<float> t = resampleTable(inRate, outRate);
  std::memcpy(out, t.data(), t.size() * sizeof(float));
}

// the blocks, end to end: x in place
API void rs_amp_run(double fs, int guitar, double tone, double drive, double mid, double inGain, double out, float *x, unsigned n) {
  StringAmp a(fs, guitar ? AmpKind::guitar : AmpKind::bass);
  a.set(knobs(tone, drive, mid, inGain), out);
  a.run(x, n);
}
API void rs_pickup_run(int kind, float g, float *x, unsigned n) { Pickup(kind, g).run(x, n); }
// returns the output length (out must hold n * outRate / inRate + 64)
API unsigned rs_resample_run(double inRate, double outRate, const float *x, unsigned n, unsigned chunk, float *out) {
  Resampler r(inRate, outRate);
  std::vector<float> got;
  for (unsigned i = 0; i < n; i += chunk) r.push(x + i, std::min(chunk, n - i), got);
  std::memcpy(out, got.data(), got.size() * sizeof(float));
  return unsigned(got.size());
}
API void rs_limiter_run(double sr, float *l, float *r, unsigned n) { Limiter(sr).run(l, r, n); }
API void rs_bus_run(double sr, float gain, float send, float *l, float *r, const float *wet, unsigned n) {
  Bus b(sr);
  b.set(gain, send);
  for (unsigned i = 0; i < n; i += 1024) b.run(l + i, r + i, wet + i, std::min(1024u, n - i));
}

// the blocks as objects, their state carried from call to call (for test/engine.js's stand-ins)
API StringAmp *rs_dsp_amp_new(double fs, int guitar) { return new StringAmp(fs, guitar ? AmpKind::guitar : AmpKind::bass); }
// NaN: a knob (or the output level) left as it is
API void rs_dsp_amp_set(StringAmp *a, double tone, double drive, double mid, double inGain, double out) {
  a->set(knobs(tone, drive, mid, inGain), std::isnan(out) ? std::optional<double>() : std::optional<double>(out));
}
API void rs_dsp_amp_run(StringAmp *a, float *x, unsigned n) { a->run(x, n); }
API void rs_dsp_amp_free(StringAmp *a) { delete a; }
struct RsBox { Resampler r; std::vector<float> out; };
API RsBox *rs_dsp_rs_new(double inRate, double outRate) { return new RsBox{Resampler(inRate, outRate), {}}; }
// returns how many samples came out (then rs_dsp_rs_out)
API unsigned rs_dsp_rs_push(RsBox *b, const float *x, unsigned n) { b->out.clear(); b->r.push(x, n, b->out); return unsigned(b->out.size()); }
API const float *rs_dsp_rs_out(RsBox *b) { return b->out.data(); }
API void rs_dsp_rs_free(RsBox *b) { delete b; }
#include <cstdlib>
#include <sstream>
#include "kit.h"

// the limiter and the bus as raw C blocks, so a test can read the limiter's least gain (and the bus's limiter's);
// rs_dsp_lim_new writes the look-ahead to *L
API void *rs_dsp_lim_new(double sr, int *L) { void *p = std::malloc(dsp_lim_size()); *L = Limiter::init(p, sr); return p; }
API void rs_dsp_lim_run(void *q, float *l, float *r, unsigned n) { dsp_lim_run(q, l, r, n); }
API float rs_dsp_lim_gain(void *q) { return dsp_lim_gain(q); }
API float rs_dsp_lim_min(void *q, int clear) { return dsp_lim_min(q, clear); }
API void *rs_dsp_bus_new(double sr) { void *b = std::malloc(dsp_bus_size()); dsp_bus_init(b, float(sr)); Limiter::init(dsp_bus_lim(b), sr); return b; }
API void *rs_dsp_bus_lim(void *b) { return dsp_bus_lim(b); }
API void rs_dsp_bus_set(void *b, float gain, float send) { dsp_bus_set(b, gain, send); }
API void rs_dsp_bus_run(void *b, float *l, float *r, const float *wet, unsigned n) { dsp_bus_run(b, l, r, wet, n); }
API void rs_dsp_free(void *p) { std::free(p); }
API Pickup *rs_dsp_pickup_new(int kind, float g, float lows, float cancel) { return new Pickup(kind, g, lows, cancel); }
API void rs_dsp_pickup_run(Pickup *p, float *x, unsigned n) { p->run(x, n); }
API void rs_dsp_pickup_free(Pickup *p) { delete p; }
// ---- module 4: the grid core
#include "resonant/core.hpp"

API Core *rs_core_new(int s) { return new Core(specs()[std::size_t(s)]); }
API void rs_core_free(Core *c) { delete c; }
API void rs_core_setup(Core *c, const Grid *g) { c->setup(*g); }
API void rs_core_reset(Core *c) { c->reset(); }
// na == ~0u: switch the coupling off (nullptr)
API void rs_core_stress(Core *c, unsigned na, unsigned NI, const float *psi) {
  if (na == ~0u) { c->setStress(nullptr); return; }
  StressModes m;
  m.na = na;
  m.NI = NI;
  m.psi.assign(psi, psi + std::size_t(na) * NI);
  c->setStress(&m);
}
// the k samples into out; returns how many
API unsigned rs_core_run(Core *c, unsigned k, const double *P, Excitation *ex, unsigned K, double fs, float *out) {
  const auto got = c->run(k, P, *ex, K, fs);
  std::copy(got.begin(), got.end(), out);
  return unsigned(got.size());
}
// which: 0 now, 1 one step earlier, 2 energy
// the state struct and the parameter block the last run wrote, as bytes (test/native/trace.js)
API const void *rs_core_raw(const Core *c) { return c->raw(); }
API unsigned rs_core_raw_size(const Core *c) { return c->spec().kernels.size(); }
API const void *rs_core_params(Core *c) { return c->params(); }
API float *rs_core_state(Core *c, int which) { return (which == 0 ? c->cur() : which == 1 ? c->prev() : c->energy()).data(); }
// carry: the first carried value's cells (nullptr: none), e: energy (nullptr: kept)
API void rs_core_set_state(Core *c, const float *cur, const float *prev, const float *carry, const float *e) {
  const std::size_t NN = c->grid().NN;
  std::map<std::string, std::vector<float>> carries;
  if (carry && !c->spec().carries.empty()) carries[c->spec().carries[0]] = std::vector<float>(carry, carry + NN);
  c->setState({cur, NN}, {prev, NN}, carries, e ? std::span<const float>(e, NN) : std::span<const float>());
}
API void rs_core_retime_sticks(Core *c, double ratio) { c->retimeSticks(ratio); }

// ---- module 5: mode shapes, the bank, the policy, the modal engine
#include <cstdlib>
#include "resonant/coupling.hpp"
#include "resonant/modal.hpp"
#include "resonant/modes.hpp"

namespace {
template <class T>
std::shared_ptr<const T> borrow(const T *p) { return p ? std::shared_ptr<const T>(p, [](const T *) {}) : nullptr; }
const Spec &specAt(int s) { return specs()[std::size_t(s)]; }
}  // namespace

API double rs_hypot(const double *v, unsigned n) { return jsHypot(v, n); }
// n values, then n x n vectors (rows), in a buffer the caller frees
API double *rs_eigh(const double *A, unsigned n) {
  const Eigen e = eigh(A, n);
  double *out = static_cast<double *>(std::malloc(sizeof(double) * (n + std::size_t(n) * n + 1)));
  std::copy(e.values.begin(), e.values.end(), out);
  std::copy(e.vectors.begin(), e.vectors.end(), out + n);
  return out;
}

API Csr *rs_csr_new(unsigned n, const std::int32_t *ptr, const std::int32_t *col, const double *val) {
  Csr *M = new Csr();
  M->n = n;
  M->ptr.assign(ptr, ptr + n + 1);
  M->col.assign(col, col + ptr[n]);
  M->val.assign(val, val + ptr[n]);
  return M;
}
API void rs_csr_free(Csr *M) { delete M; }
// what: 0 rows, 1 entries
API unsigned rs_csr_size(const Csr *M, int what) { return what == 0 ? M->n : unsigned(M->col.size()); }
// what: 0 ptr, 1 col, 2 val
API const void *rs_csr_data(const Csr *M, int what) {
  return what == 0 ? static_cast<const void *>(M->ptr.data()) : what == 1 ? static_cast<const void *>(M->col.data()) : M->val.data();
}

API Operators *rs_probe(Core *c, const Grid *g) { return new Operators(probeOperators(*c, *g)); }
API const Csr *rs_ops_get(const Operators *o, const char *name) { auto it = o->find(name); return it == o->end() ? nullptr : &it->second; }
API void rs_ops_free(Operators *o) { delete o; }

API Modes *rs_solve(const Csr *B, const Csr *L, const Grid *g, double lambdaMax) { return new Modes(solveModes(*B, *L, *g, lambdaMax)); }
API void rs_modes_free(Modes *m) { delete m; }
API unsigned rs_modes_size(const Modes *m, int what) { return what == 0 ? m->count : m->NI; }
// what: 0 lambda, 1 ell (doubles), 2 phi (floats)
API const void *rs_modes_data(const Modes *m, int what) {
  return what == 0 ? static_cast<const void *>(m->lambda.data()) : what == 1 ? static_cast<const void *>(m->ell.data()) : m->phi.data();
}
API const char *rs_modes_symmetry(const Modes *m) { return m->symmetry.c_str(); }
API double rs_lambda_bound(int s) { return lambdaBound(specAt(s)); }

// kind: 1 stretch, 2 von Karman
API StressModes *rs_airy(const Csr *L, const Grid *g, unsigned want, int kind) { return new StressModes(airyModes(*L, *g, want, CouplingKind(kind))); }
API void rs_airy_free(StressModes *a) { delete a; }
API unsigned rs_airy_na(const StressModes *a) { return a->na; }
API const float *rs_airy_psi(const StressModes *a) { return a->psi.data(); }
API double rs_coupling_energy(const StressModes *a, const Grid *g, const float *u, double gamma) { return couplingEnergy(a, *g, u, gamma); }
API double rs_linear_energy(const Csr *B, double k, const Grid *g, const float *u, const float *up) { return linearEnergy(*B, k, *g, u, up); }

API Bank *rs_bank(const Modes *m, int s, const double *P, unsigned K, double fs) { return new Bank(makeBank(*m, modalCoef(specAt(s), P), K, fs)); }
API void rs_bank_free(Bank *b) { delete b; }
API unsigned rs_bank_m(const Bank *b) { return b->M; }
// what: 0 C, 1 kin, 2 kout, 3 cos, 4 inv
API const float *rs_bank_data(const Bank *b, int what) {
  const std::vector<float> *v[5] = {&b->C, &b->kin, &b->kout, &b->cos, &b->inv};
  return v[what]->data();
}

API int rs_needs_grid(int s, const double *P, const Excitation *ex, unsigned k) { return needsGrid(specAt(s), P, *ex, k); }
API double rs_crash_level(int s, const double *P, const Grid *g, const float *u, const float *up, const StressModes *a, const Csr *B) {
  return crashLevel(specAt(s), P, *g, u, up, {a, B});
}
API int rs_can_use_modes(int s, const double *P, const Grid *g, const Excitation *ex, const float *u, const float *up, double since,
                         unsigned k, const StressModes *a, const Csr *B) {
  return canUseModes(specAt(s), P, *g, *ex, u, up, since, k, {a, B});
}

API ModalEngine *rs_modal_new(int s) { return new ModalEngine(specAt(s)); }
API void rs_modal_free(ModalEngine *e) { delete e; }
// the modes, operators and stress modes are borrowed: the caller keeps them alive
API void rs_modal_set_modes(ModalEngine *e, const Modes *m, const Grid *g, const Operators *o, const StressModes *a) {
  e->setModes(borrow(m), *g, borrow(o), borrow(a));
}
API void rs_modal_set_params(ModalEngine *e, const double *P, unsigned K, double fs) { e->setParams(P, K, fs); }
API void rs_modal_set_mic(ModalEngine *e, int mk) { e->setMic(mk); }
API void rs_modal_reset(ModalEngine *e) { e->reset(); }
API unsigned rs_modal_count(const ModalEngine *e) { return e->count(); }
API unsigned rs_modal_run(ModalEngine *e, unsigned n, const Excitation *ex, float *out) {
  const auto got = e->run(n, *ex);
  std::copy(got.begin(), got.end(), out);
  return unsigned(got.size());
}
API float *rs_modal_xy(ModalEngine *e, int which) { return which == 0 ? e->x().data() : e->y().data(); }
API void rs_modal_from_grid(ModalEngine *e, const float *cur, const float *prev) { e->fromGrid(cur, prev); }
API GridState *rs_modal_to_grid(ModalEngine *e) { return new GridState(e->toGrid()); }
API void rs_gridstate_free(GridState *s) { delete s; }
// what: 0 cur, 1 prev, 2 e, 3 the named carry
API const float *rs_gridstate_data(const GridState *s, int what, const char *carry) {
  if (what == 3) { auto it = s->carries.find(carry); return it == s->carries.end() ? nullptr : it->second.data(); }
  return (what == 0 ? s->cur : what == 1 ? s->prev : s->e).data();
}
API double rs_gridstate_r(const GridState *s) { return s->r; }
API void rs_modal_field(ModalEngine *e, double decay, float *u, float *env) {
  const auto [fu, fe] = e->field(decay);
  std::copy(fu.begin(), fu.end(), u);
  std::copy(fe.begin(), fe.end(), env);
}
API void rs_modal_retime(ModalEngine *e, double ratio) { e->retime(ratio); }
API void rs_modal_set_glow(ModalEngine *e, const float *g) { e->setGlow(g); }

// ---- module 6: assemblies, the kick
#include "resonant/assembly.hpp"
#include "resonant/kick.hpp"

API int rs_asm_word(const char *id, const char *name) {
  const AssemblyDef *a = assembly(id);
  if (!a) return -2;
  const AsmLayout L = asmLayout(*a);
  if (std::string(name) == "header") return int(L.header);
  auto it = L.words.find(name);
  return it == L.words.end() ? -1 : int(it->second);
}

API void rs_bessel_all(double x, unsigned M, double *out) {
  const auto J = besselJAll(x, M);
  std::copy(J.begin(), J.end(), out);
}

API KickParams *rs_kickp_new() { return new KickParams(); }
API void rs_kickp_free(KickParams *p) { delete p; }
API int rs_kickp_set(KickParams *p, const char *name, double v) {
  const std::string n = name;
  double *f = n == "a" ? &p->a : n == "L" ? &p->L : n == "sigB" ? &p->sigB : n == "sigR" ? &p->sigR : n == "HB" ? &p->HB
    : n == "HR" ? &p->HR : n == "E" ? &p->E : n == "nu" ? &p->nu : n == "fB" ? &p->fB : n == "fR" ? &p->fR
    : n == "portR" ? &p->portR : n == "portX" ? &p->portX : n == "fmaxB" ? &p->fmaxB : n == "fmaxR" ? &p->fmaxR
    : n == "fmaxCav" ? &p->fmaxCav : n == "beatX" ? &p->beatX : n == "beatRad" ? &p->beatRad : n == "t60" ? &p->t60
    : n == "hfDb" ? &p->hfDb : n == "cavQ" ? &p->cavQ : n == "radOff" ? &p->radOff : n == "portQ" ? &p->portQ : n == "keep" ? &p->keep
    : n == "maxModes" ? &p->maxModes : n == "beaterMass" ? &p->beaterMass : n == "frontDist" ? &p->frontDist
    : n == "whole" ? &p->whole : n == "lugSpread" ? &p->lugSpread : n == "lugTurn" ? &p->lugTurn : n == "hfLevel" ? &p->hfLevel : n == "friction" ? &p->friction
    : n == "airMass" ? &p->airMass : n == "t60R" ? &p->t60R : n == "portLoss" ? &p->portLoss : n == "direct" ? &p->direct : n == "foot" ? &p->foot : n == "leg" ? &p->leg : n == "back" ? &p->back
    : n == "micCut" ? &p->micCut : nullptr;
  if (!f) return 0;
  *f = v;
  return 1;
}
// strikeAt (n values), mic (3), topMic (3, or 0: none)
API int rs_kickp_list(KickParams *p, const char *name, const double *v, unsigned n) {
  const std::string s = name;
  if (s == "strikeAt") p->strikeAt.assign(v, v + n);
  else if (s == "mic") std::copy_n(v, 3, p->mic.begin());
  else if (s == "mount") std::copy_n(v, 3, p->mount.begin());
  else if (s == "pillow") std::copy_n(v, 3, p->pillow.begin());
  else if (s == "airLoss") std::copy_n(v, 2, p->airLoss.begin());
  else if (s == "floor") std::copy_n(v, 2, p->floor.begin());
  else if (s == "wires") std::copy_n(v, 9, p->wires.begin());
  else if (s == "topMic") { if (n) p->topMic = std::array<double, 3>{v[0], v[1], v[2]}; else p->topMic.reset(); }
  else return 0;
  return 1;
}

using KickPtr = std::shared_ptr<const KickModel>;
API KickPtr *rs_kick_model(const KickParams *p, double fs) { return new KickPtr(kickModel(*p, fs)); }
API void rs_kick_free(KickPtr *m) { delete m; }
// what: 0 M, 1 Mb, 2 Mr, 3 NC, 4 nnz, 5 port, 6 kept, 7 ids; the wires': 8 QP (0: none), 9 NV, 10 to 13 ends
API unsigned rs_kick_size(const KickPtr *m, int what) {
  const KickModel &k = **m;
  const unsigned v[] = {k.M, k.Mb, k.Mr, k.NC, unsigned(k.val.size()), k.port, unsigned(k.kept.size()), unsigned(k.ids.size())};
  if (what >= 8) return !k.wires ? 0 : what == 8 ? k.wires->QP : what == 9 ? k.wires->NV : k.wires->ends[std::size_t(what - 10)];
  return v[what];
}
API const float *rs_kick_array(const KickPtr *m, const char *name) {
  const KickModel &k = **m;
  const std::map<std::string, const std::vector<float> *> a = {{"A1", &k.A1}, {"A2", &k.A2}, {"K1", &k.K1}, {"K2", &k.K2},
    {"UD", &k.UD}, {"UDH", &k.UDH}, {"LAM", &k.LAM}, {"KIN", &k.KIN}, {"VOL", &k.VOL}, {"W", &k.W}, {"TOP0", &k.TOP0}, {"TOS0", &k.TOS0}, {"TOS", &k.TOS},
    {"TOP", &k.TOP}, {"CW", &k.CW}, {"B1", &k.B1}, {"B2", &k.B2}, {"CUDH", &k.CUDH}, {"OUT", &k.OUT}, {"val", &k.val}};
  if (const WireModel *w = k.wires ? &*k.wires : nullptr) {
    const std::map<std::string, const std::vector<float> *> b = {{"WV", &w->WV}, {"FQ", &w->FQ}, {"GG", &w->GG}, {"GS", &w->GS}, {"wc", &w->wc}, {"wp", &w->wp}};
    if (auto it = b.find(name); it != b.end()) return it->second->data();
  }
  auto it = a.find(name);
  return it == a.end() ? nullptr : it->second->data();
}
API const std::int32_t *rs_kick_index(const KickPtr *m, int what) { return what == 0 ? (*m)->rowPtr.data() : (*m)->col.data(); }
API double rs_kick_scalar(const KickPtr *m, const char *name) {
  const KickModel &k = **m;
  const std::string n = name;
  if (k.wires) {
    const WireModel &w = *k.wires;
    const std::map<std::string, double> b = {{"im", w.im}, {"kc", w.kc}, {"dck", w.dck}, {"wloss", w.wloss}, {"wbend", w.wbend}};
    if (auto it = b.find(n); it != b.end()) return it->second;
  }
  if (n == "floorDelay") return k.floorDelay;
  return n == "h" ? k.h : n == "betaB" ? k.betaB : n == "betaR" ? k.betaR : n == "stretch" ? k.stretch : n == "Mm" ? k.room.Mm : n == "Rm" ? k.room.Rm
    : n == "Mf" ? k.room.Mf : n == "Rf" ? k.room.Rf : n == "Cf" ? k.room.Cf : n == "beaterMass" ? k.beaterMass
    : n == "delay" ? k.front.delay : n == "gain" ? k.front.gain : -12345;
}
// a kept mode's field: 0 head, 1 m, 2 j, 3 w, 4 norm, 5 Jm1, 6 kin, 7 reach, 8 lam, 9 vol, 10 sg
API double rs_kick_kept(const KickPtr *m, unsigned i, int f) {
  const HeadMode &d = (*m)->kept[i];
  const double v[] = {double(d.head), double(d.m), d.j, d.w, d.norm, d.Jm1, d.kin, d.reach, d.lam, d.vol, double(d.sg)};
  return v[f];
}
// an air mode's field: 0 m, 1 s, 2 p, 3 w, 4 Js, 5 sk, 6 sg
API double rs_kick_cav(const KickPtr *m, unsigned k, int f) {
  const AirMode &c = (*m)->cav[k];
  const double v[] = {double(c.m), c.s, double(c.p), c.w, c.Js, c.sk, double(c.sg)};
  return v[f];
}
API const char *rs_kick_id(const KickPtr *m, unsigned i) { return (*m)->ids[i].c_str(); }
// valid while the model lives (its cache keeps them)
API const float *rs_strike_weights(const KickPtr *m, double f, double phi) { return strikeWeights(**m, f, phi)->data(); }
API const float *rs_mic_weights(const KickPtr *m, double phi) { auto w = micWeights(**m, phi); return w ? w->data() : nullptr; }

API KickDisplay *rs_kick_display(const KickPtr *m, const Grid *g, double fmax) { return new KickDisplay(kickDisplay(**m, *g, fmax)); }
API void rs_kick_display_free(KickDisplay *d) { delete d; }
API unsigned rs_kick_display_count(const KickDisplay *d) { return unsigned(d->idx.size()); }
API const void *rs_kick_display_data(const KickDisplay *d, int what) { return what == 0 ? static_cast<const void *>(d->idx.data()) : d->basis.data(); }

API KickEngine *rs_kicke_new() { return new KickEngine(); }
API void rs_kicke_free(KickEngine *e) { delete e; }
API void rs_kicke_set_model(KickEngine *e, const KickPtr *m) { e->setModel(*m); }
API void rs_kicke_set_beater(KickEngine *e, double K, double p, double lam) { e->setBeater({K, p, lam}); }
API void rs_kicke_set_kin(KickEngine *e, const float *w, unsigned n) { e->setKin({w, n}); }
API void rs_kicke_set_top(KickEngine *e, const float *w, unsigned n) { e->setTop({w, n}); }
API void rs_kicke_set_outside(KickEngine *e, double front, double top) { e->setOutside({front, top}); }
API void rs_kicke_stroke(KickEngine *e, double v, double hold) { e->stroke(v, hold); }
API void rs_kicke_release(KickEngine *e) { e->release(); }
API int rs_kicke_holding(const KickEngine *e) { return e->holding(); }
// the drum2 assembly under the engine, driven directly (test/unit/parts.test.js): its arrays and scalars by name, and
// a run with events written one to a line, "name at key value key value ..." (at: samples from the run's start),
// cut into OUT_MAX pieces as the engine's runs are; inside and front (n each) to out
API float *rs_kicke_array(KickEngine *e, const char *name, unsigned *n) { auto a = e->assembly().array(name); *n = unsigned(a.size()); return a.data(); }
API void rs_kicke_aset(KickEngine *e, const char *name, double v) { e->assembly().set(name, v); }
API double rs_kicke_aget(KickEngine *e, const char *name) { return e->assembly().get(name); }
API void rs_kicke_asm_run(KickEngine *e, unsigned n, const char *events, float *out) {
  std::vector<AsmEventAt> all;
  std::istringstream lines(events);
  for (std::string line; std::getline(lines, line);) {
    std::istringstream w(line);
    AsmEventAt ev;
    if (!(w >> ev.name >> ev.at)) continue;
    for (std::string k; w >> k;) { double v; w >> v; ev.args[k] = v; }
    all.push_back(ev);
  }
  for (unsigned t0 = 0; t0 < n; t0 += OUT_MAX) {
    const unsigned m = std::min(OUT_MAX, n - t0);
    std::vector<AsmEventAt> here;
    for (const auto &ev : all) if (ev.at >= t0 && ev.at < t0 + m) { here.push_back(ev); here.back().at -= t0; }
    const auto o = e->assembly().run(m, here);
    std::copy(o[0].begin(), o[0].end(), out + t0);
    std::copy(o[1].begin(), o[1].end(), out + n + t0);
  }
}
API void rs_kicke_reset(KickEngine *e) { e->reset(); }
API unsigned rs_kicke_count(const KickEngine *e) { return e->count(); }
API void rs_kicke_run(KickEngine *e, unsigned n, float *inside, float *front) {
  const auto [a, b] = e->run(n);
  std::copy(a.begin(), a.end(), inside);
  std::copy(b.begin(), b.end(), front);
}
API void rs_kicke_field(const KickEngine *e, const KickDisplay *d, float *out, unsigned NI) { e->field(*d, {out, NI}); }
API double rs_kicke_beater(const KickEngine *e, int which) { const auto [Fc, zb] = e->beaterState(); return which == 0 ? Fc : zb; }
// the assembly's whole block (words), to compare with the JavaScript's
API const std::uint32_t *rs_kicke_block(KickEngine *e, unsigned *words) {
  const auto b = e->assembly().block();
  *words = unsigned(b.size());
  return b.data();
}
// a grid from its inside cells (the kick's drawing grid: not one of the grid instruments')
API Grid *rs_grid_from(unsigned G, double R, const std::uint32_t *ix, unsigned nix) {
  Grid *g = new Grid();
  g->G = G;
  g->R = R;
  g->NN = std::size_t(G) * G;
  g->ix.assign(ix, ix + nix);
  g->inside.assign(g->NN, 0);
  for (unsigned k : g->ix) g->inside[k] = 1;
  return g;
}
// the platform's maths library, to compare with JavaScript's: 0 sin, 1 cos, 2 atan2, 3 exp, 4 acos, 5 pow
#include <cmath>
API double rs_libm(int f, double x, double y) {
  switch (f) {
    case 0: return std::sin(x);
    case 1: return std::cos(x);
    case 2: return std::atan2(x, y);
    case 3: return std::exp(x);
    case 4: return std::acos(x);
    default: return std::pow(x, y);
  }
}
// the portable maths (resonant/pmath.hpp): 0 sin, 1 cos, 2 exp
#include "resonant/pmath.hpp"
API double rs_pmath(int f, double x) { return f == 0 ? pm::sin(x) : f == 1 ? pm::cos(x) : pm::exp(x); }

// --- module 7: the strings ---
#include <string_view>
#include "resonant/strings.hpp"

API StringParams *rs_strp_new(int guitar) { return new StringParams(guitar ? guitarDefaults() : bassDefaults()); }
API void rs_strp_free(StringParams *p) { delete p; }
API int rs_strp_set(StringParams *p, const char *name, double v) {
  const std::string_view n = name;
  double *x = n == "scale" ? &p->scale : n == "muRef" ? &p->muRef : n == "s0" ? &p->s0 : n == "s1" ? &p->s1 : n == "sn" ? &p->sn : n == "give" ? &p->give : n == "s2" ? &p->s2
            : n == "vertical" ? &p->vertical : n == "split" ? &p->split : n == "fmax" ? &p->fmax
            : n == "E_steel" ? &p->E_steel : n == "neck" ? &p->pickups.neck : n == "bridge" ? &p->pickups.bridge
            : n == "aperture" ? &p->pickups.aperture : n == "offCentre" ? &p->pickups.offCentre : n == "relief" ? &p->relief : n == "touch" ? &p->touch : nullptr;
  if (n == "frets") { p->frets = int(v); return 1; }
  if (n == "reach") { p->reach = int(v); return 1; }
  if (!x) return 0;
  *x = v;
  return 1;
}
API void rs_strp_string(StringParams *p, unsigned i, double f, double T, double B, double core, double pole) {
  p->strings[i].f = f;
  p->strings[i].T = T;
  p->strings[i].B = B;
  p->strings[i].core = core;
  p->strings[i].pole = pole;
}
API void rs_strp_neck(StringParams *p, unsigned i, double f, double Q, double kg) { p->necks[i] = {f, Q, kg}; }
API double rs_fret_length(double fret, double scale) { return fretLength(fret, scale); }
API unsigned rs_mode_counts(const StringParams *p, unsigned *out) {
  const auto c = modeCounts(*p);
  std::copy(c.begin(), c.end(), out);
  return unsigned(c.size());
}
/** The frets' shared tables one after another (SZ, FH, QF, FR, BF, NW); returns how many floats. */
API unsigned rs_fret_tables(const StringParams *p, unsigned row, float *out) {
  const FretTables t = fretTables(*p, row);
  float *o = out;
  for (const auto *v : {&t.SZ, &t.FH, &t.QF, &t.FR, &t.BF, &t.NW}) o = std::copy(v->begin(), v->end(), o);
  return unsigned(o - out);
}
API double rs_neck_mobility(const StringParams *p, double w) { return neckMobility(*p, w); }
API double rs_string_pickup_gain(const StringParams *p, unsigned si) { return pickupGain(*p, si); }
API void rs_pluck_weights(const StringParams *p, unsigned si, unsigned N, double L, double x, double width,
                          double angle, float *out) {
  pluckWeights(*p, si, N, L, x, width, angle, std::span<float>(out, 2 * N));
}
API double rs_point_stiffness(const StringParams *p, unsigned si, double L, double x) {
  return pointStiffness(*p, si, L, x);
}
API unsigned rs_slide_steps(int from, int to, double dur, double *out) {
  const auto s = slideSteps(from, to, dur);
  for (std::size_t i = 0; i < s.size(); i++) { out[2 * i] = s[i].fret; out[2 * i + 1] = s[i].t; }
  return unsigned(s.size());
}
API double rs_bend_tension(const StringModel *m, unsigned s, double semis) { return bendTension(*m, s, semis); }

static TableOpts optsOf(const double *o) { return o ? TableOpts{o[0], o[1], o[2]} : TableOpts{}; }
// a model: frets (n of them; 0: all open), opts: age, pickup, action (null: defaults)
API StringModel *rs_str_model(const StringParams *p, double fs, const int *frets, unsigned n, const double *opts) {
  return new StringModel(stringModel(*p, fs, std::vector<int>(frets, frets + n), optsOf(opts)));
}
API void rs_str_free(StringModel *m) { delete m; }
API unsigned rs_str_M(const StringModel *m) { return m->M; }
API unsigned rs_str_N(const StringModel *m, unsigned s) { return m->Ns[s]; }
API unsigned rs_str_start(const StringModel *m, unsigned s) { return m->starts[s]; }
API double rs_str_beta(const StringModel *m, unsigned s) { return m->betas[s]; }
API const float *rs_str_table(const StringModel *m, unsigned k) { return m->t[k].data(); }

API StringEngine *rs_stre_new() { return new StringEngine(); }
API void rs_stre_free(StringEngine *e) { delete e; }
API void rs_stre_set_model(StringEngine *e, const StringModel *m) { e->setModel(*m); }
API void rs_stre_set_opts(StringEngine *e, const double *opts) { e->model().opts = optsOf(opts); }
API void rs_stre_fret(StringEngine *e, unsigned s, int fret, int at) { e->fret(s, fret, at); }
API void rs_stre_pluck(StringEngine *e, unsigned s, double x, double width, double angle, double force, double time,
                       double slip, int at) {
  e->pluck(s, Pluck{x, width, angle, force, time, slip}, at);
}
API void rs_stre_damp(StringEngine *e, unsigned s, double rate, int at) { e->damp(s, rate, at); }
API void rs_stre_bend(StringEngine *e, unsigned s, double semis, double vib, int at) { e->bend(s, semis, vib, at); }
API void rs_stre_slide(StringEngine *e, unsigned s, int to, double dur, int at) { e->slide(s, to, dur, at); }
API void rs_stre_run(StringEngine *e, unsigned n, float *out) {
  const auto o = e->run(n);
  std::copy(o.begin(), o.end(), out);
}
API void rs_stre_shape(StringEngine *e, unsigned s, float *out, unsigned points) {
  e->shape(s, std::span<float>(out, points));
}
API int rs_stre_fret_of(StringEngine *e, unsigned s) { return e->model().frets[s]; }
API double rs_stre_beta(StringEngine *e, unsigned s) { return e->model().betas[s]; }
API const std::uint32_t *rs_stre_block(StringEngine *e, unsigned *words) {
  const auto b = e->assembly().block();
  *words = unsigned(b.size());
  return b.data();
}
API unsigned rs_stre_pending(StringEngine *e) { return unsigned(e->pending()); }
// the assembly's arrays and scalars by name (test/engine.js's stand-ins: e.c.array, e.c.set, e.c.get)
API float *rs_stre_array(StringEngine *e, const char *name, unsigned *n) { auto a = e->assembly().array(name); *n = unsigned(a.size()); return a.data(); }
API void rs_stre_set(StringEngine *e, const char *name, double v) { e->assembly().set(name, v); }
API double rs_stre_get(StringEngine *e, const char *name) { return e->assembly().get(name); }

// --- module 8: the simulating voices ---
#include "resonant/sim.hpp"

namespace {
// a voice, the clock its host reads (set by the test), and the reports it posted
struct SimBox {
  double now = 0;
  std::unique_ptr<Sim> sim;
  GridSim *g = nullptr;
  KickSim *k = nullptr;
  StringSim *s = nullptr;
  std::vector<Report> reports;
};
Host hostOf(SimBox *b, double rate) { return Host{rate, [b] { return b->now; }}; }
Post postOf(SimBox *b) { return [b](const Report &r) { b->reports.push_back(r); }; }
std::optional<double> opt(double v) { return std::isnan(v) ? std::nullopt : std::optional<double>(v); }
AmpKnobs knobsOf(const double *k) { return k ? AmpKnobs{opt(k[0]), opt(k[1]), opt(k[2]), opt(k[3])} : AmpKnobs{}; }
TableOpts tablesOf(const double *t) { return t ? TableOpts{t[0], t[1], t[2]} : TableOpts{}; }
}  // namespace

API double rs_peak_of(const float *x, unsigned n) { return peakOf(std::span<const float>(x, n)); }
API double rs_quiet_after(double quiet, double peak, double seconds, int pushing) {
  return quietAfter(quiet, peak, seconds, pushing != 0);
}

API void rs_sim_free(SimBox *b) { delete b; }
API void rs_sim_now(SimBox *b, double t) { b->now = t; }
API void rs_sim_mix(SimBox *b, float *mix, unsigned L) { b->sim->mixInto(mix, L); }
API int rs_sim_asleep(SimBox *b) { return b->sim->asleep(); }
API unsigned rs_sim_queued(SimBox *b) { return b->sim->queued(); }
API void rs_sim_clear(SimBox *b) {
  if (b->g) b->g->onMessage(Clear{});
  if (b->k) b->k->onMessage(Clear{});
  if (b->s) b->s->onMessage(Clear{});
}
API unsigned rs_sim_reports(SimBox *b) { return unsigned(b->reports.size()); }
API void rs_sim_reports_clear(SimBox *b) { b->reports.clear(); }
API const char *rs_report_engine(SimBox *b, unsigned i) { return b->reports[i].engine.c_str(); }
API int rs_report_asleep(SimBox *b, unsigned i) { return b->reports[i].asleep; }
API unsigned rs_report_modes(SimBox *b, unsigned i) { return b->reports[i].modes; }
// what: 0 u, 1 e
API unsigned rs_report_n(SimBox *b, unsigned i, int what) {
  const Report &r = b->reports[i];
  return unsigned(what == 0 ? r.u.size() : what == 1 ? r.e.size() : r.strings.size());
}
API const float *rs_report_data(SimBox *b, unsigned i, int what) {
  return what == 0 ? b->reports[i].u.data() : b->reports[i].e.data();
}
API double rs_report_beater(SimBox *b, unsigned i, int j) {
  const auto &bt = b->reports[i].beater;
  return !bt ? -1e300 : j == 0 ? bt->first : bt->second;
}
API const float *rs_report_string(SimBox *b, unsigned i, unsigned s, int *fret) {
  const auto &st = b->reports[i].strings[s];
  *fret = st.fret;
  return st.y.data();
}

// a grid voice; act: z, v, T, w (NaN: unset)
API SimBox *rs_gsim_new(const char *inst, double fs, unsigned G, double R, const char *shape, unsigned K, double frad,
                        unsigned mk, const double *act, int cfg, double rate) {
  auto *b = new SimBox();
  GridSetup d;
  d.inst = inst;
  d.fs = fs;
  d.G = G;
  d.R = R;
  d.shape = shape;
  d.K = K;
  d.frad = frad;
  d.mk = mk;
  if (act) {
    d.actZ = opt(act[0]);
    d.actV = opt(act[1]);
    d.actT = opt(act[2]);
    d.actW = opt(act[3]);
  }
  d.cfg = cfg;
  auto g = std::make_unique<GridSim>(postOf(b), d, hostOf(b, rate));
  b->g = g.get();
  b->sim = std::move(g);
  return b;
}
API void rs_gsim_modes(SimBox *b, int cfg, const Modes *m, const Operators *o, const StressModes *a) {
  b->g->onMessage(GridModes{cfg, std::make_shared<Modes>(*m), std::make_shared<Operators>(*o),
                            a ? std::make_shared<StressModes>(*a) : nullptr});
}
API void rs_gsim_params(SimBox *b, unsigned K, const double *P, unsigned n) {
  b->g->onMessage(GridParams{K, std::vector<double>(P, P + n)});
}
API void rs_gsim_hit(SimBox *b, double x, double y, double w, double amp, double durS, double at) {
  b->g->onMessage(GridHit{Hit{x, y, w, amp, durS, 0}, opt(at)});
}
API void rs_gsim_finger(SimBox *b, int on, double px, double py, double rub) {
  b->g->onMessage(GridFinger{on != 0, {px, py}, rub});
}
API void rs_gsim_mic(SimBox *b, unsigned mk) { b->g->onMessage(GridMic{mk}); }
API void rs_gsim_act(SimBox *b, const double *act) {
  b->g->onMessage(GridAct{opt(act[0]), opt(act[1]), opt(act[2]), opt(act[3])});
}
API const char *rs_gsim_engine(SimBox *b) { return b->g->engine().c_str(); }

// the kick; beater: K, p, lam (null: none); gain NaN: none
static KickModelMsg kickMsg(const KickPtr *m, const double *beater, double gain, const KickDisplay *d,
                            const std::uint32_t *ix, unsigned nix, double scale, unsigned NN) {
  KickModelMsg x;
  x.model = *m;
  if (beater) x.beater = Beater{beater[0], beater[1], beater[2]};
  x.gain = opt(gain);
  x.display = KickShow{*d, std::vector<std::uint32_t>(ix, ix + nix), scale, NN};
  return x;
}
API SimBox *rs_ksim_new(const KickPtr *m, const double *beater, double gain, const KickDisplay *d, const std::uint32_t *ix,
                        unsigned nix, double scale, unsigned NN, double rate) {
  auto *b = new SimBox();
  auto k = std::make_unique<KickSim>(postOf(b), kickMsg(m, beater, gain, d, ix, nix, scale, NN), hostOf(b, rate));
  b->k = k.get();
  b->sim = std::move(k);
  return b;
}
API void rs_ksim_model(SimBox *b, const KickPtr *m, const double *beater, double gain, const KickDisplay *d,
                       const std::uint32_t *ix, unsigned nix, double scale, unsigned NN) {
  b->k->onMessage(kickMsg(m, beater, gain, d, ix, nix, scale, NN));
}
API void rs_ksim_stroke(SimBox *b, double v, double hold, const float *kin, unsigned nk, const float *top, unsigned nt,
                        double at) {
  KickStroke s{v, hold, nullptr, nullptr, opt(at)};
  if (kin) s.kin = std::make_shared<std::vector<float>>(kin, kin + nk);
  if (top) s.top = std::make_shared<std::vector<float>>(top, top + nt);
  b->k->onMessage(s);
}
API void rs_ksim_release(SimBox *b) { b->k->onMessage(KickRelease{}); }
API void rs_ksim_beater(SimBox *b, double K, double p, double lam) { b->k->onMessage(KickBeater{Beater{K, p, lam}}); }
API void rs_ksim_mic(SimBox *b, const char *mic, double gain, const double *outside) {
  KickMic m{mic, gain, std::nullopt};
  if (outside) m.outside = Outside{outside[0], outside[1]};
  b->k->onMessage(m);
}

// a string instrument; tables: age, pickup, action; knobs: tone, drive, mid, inGain (NaN: unset)
API SimBox *rs_ssim_new(const char *inst, double fs, const double *tables, double gain, int guitarAmp,
                        const double *knobs, double rate) {
  auto *b = new SimBox();
  StringSetup d{inst, fs, tablesOf(tables), gain, guitarAmp ? AmpKind::guitar : AmpKind::bass, knobsOf(knobs), std::nullopt};
  auto s = std::make_unique<StringSim>(postOf(b), d, hostOf(b, rate));
  b->s = s.get();
  b->sim = std::move(s);
  return b;
}
// how: x, width, angle, force, time, slip (null: no pluck); hold, at, later NaN: none
API void rs_ssim_note(SimBox *b, unsigned s, int fret, const double *how, double hold, double at, double later) {
  StringNote n{s, fret, std::nullopt, opt(hold), opt(at), opt(later)};
  if (how) n.how = Pluck{how[0], how[1], how[2], how[3], how[4], how[5]};
  b->s->onMessage(n);
}
API void rs_ssim_off(SimBox *b, unsigned s, double damp, double at, double later) {
  b->s->onMessage(StringOff{s, damp, opt(at), opt(later)});
}
API void rs_ssim_tables(SimBox *b, const double *tables, double at, double later) {
  b->s->onMessage(StringTablesMsg{tablesOf(tables), opt(at), opt(later)});
}
API void rs_ssim_bend(SimBox *b, unsigned s, double semis, double vib, double at, double later) {
  b->s->onMessage(StringBendMsg{s, semis, vib, opt(at), opt(later)});
}
API void rs_ssim_amp(SimBox *b, const double *knobs) { b->s->onMessage(StringAmpMsg{knobsOf(knobs)}); }
API int rs_ssim_fret(SimBox *b, unsigned s) { return b->s->strings().model().frets[s]; }

/* --------------------------- module 9: instruments --------------------------- */

#include <cstdio>

#include "resonant/instruments.hpp"

namespace {
std::string json(double v) {
  if (v != v) return "null";
  char b[32];
  std::snprintf(b, sizeof b, "%.17g", v);
  return b;
}
std::string json(const std::string &s) { return "\"" + s + "\""; }
std::string json(const Value &v) { return std::holds_alternative<double>(v) ? json(std::get<double>(v)) : json(std::get<std::string>(v)); }
template <class T> std::string jsonList(const T &xs) {
  std::string o = "[";
  for (const auto &x : xs) o += (o.size() > 1 ? "," : "") + json(x);
  return o + "]";
}
std::string json(const std::optional<std::array<double, 2>> &a) { return a ? jsonList(*a) : "null"; }
thread_local std::string out;
}  // namespace

// every instrument's controls and the kit's pieces, as JSON
API const char *rs_instruments_json() {
  out = "{\"instruments\":[";
  for (const InstrumentDef &i : instruments()) {
    out += (out.back() == '[' ? "" : ",") + std::string("{\"id\":") + json(i.id) + ",\"name\":" + json(i.name) + ",\"kind\":" + json(i.kind) + ",\"cpuOnly\":" + (i.cpuOnly ? "true" : "false") + ",\"detail\":" +
           (i.detail ? jsonList(std::array<double, 4>{double(i.detail->live), double(i.detail->fine), double(i.detail->min), double(i.detail->max)}) : std::string("null")) + ",\"controls\":[";
    for (const ControlDef &c : i.controls)
      out += (out.back() == '[' ? "" : ",") + std::string("{\"kind\":") + json(c.kind) + ",\"id\":" + json(c.id) + ",\"def\":" + (c.def ? json(*c.def) : "null") +
             ",\"on\":" + json(c.on) + ",\"min\":" + json(c.min) + ",\"max\":" + json(c.max) + ",\"options\":" + jsonList(c.options) + "}";
    out += "]}";
  }
  out += "],\"pieces\":[";
  for (const Piece &p : pieces()) {
    out += (out.back() == '[' ? "" : ",") + std::string("{\"id\":") + json(p.id) + ",\"inst\":" + json(p.inst) + ",\"name\":" + json(p.name) + ",\"preset\":{";
    for (const auto &[k, v] : p.preset) out += (out.back() == '{' ? "" : ",") + json(k) + ":" + json(v);
    out += "},\"mic\":" + json(p.mic) + ",\"at\":" + json(p.at) + ",\"gain\":" + json(p.gain) + ",\"pan\":" + json(p.pan) + "}";
  }
  return (out += "]}").c_str();
}

// settings: an instrument's defaults (inst: "" for none), then values set one at a time
API Settings *rs_settings_new(const char *inst) {
  auto *s = new Settings();
  if (*inst) defaultsFor(*instrument(inst), *s);
  return s;
}
API void rs_settings_free(Settings *s) { delete s; }
API void rs_settings_num(Settings *s, const char *id, double v) { s->set(id, v); }
API void rs_settings_word(Settings *s, const char *id, const char *w) { s->set(id, std::string(w)); }
API const char *rs_settings_json(const Settings *s) {
  out = "{";
  for (const auto &[k, v] : s->own()) out += (out.size() > 1 ? "," : "") + json(k) + ":" + json(v);
  return (out += "}").c_str();
}

API const char *rs_kick_params_json(const char *inst, const Settings *ui) {
  const KickParams P = kickModelParams(inst, *ui);
  out = "{\"a\":" + json(P.a) + ",\"L\":" + json(P.L) + ",\"sigB\":" + json(P.sigB) + ",\"sigR\":" + json(P.sigR) + ",\"HB\":" + json(P.HB) +
        ",\"HR\":" + json(P.HR) + ",\"E\":" + json(P.E) + ",\"nu\":" + json(P.nu) + ",\"fB\":" + json(P.fB) + ",\"fR\":" + json(P.fR) +
        ",\"portR\":" + json(P.portR) + ",\"portX\":" + json(P.portX) + ",\"fmaxB\":" + json(P.fmaxB) + ",\"fmaxR\":" + json(P.fmaxR) +
        ",\"fmaxCav\":" + json(P.fmaxCav) + ",\"beatX\":" + json(P.beatX) + ",\"beatRad\":" + json(P.beatRad) + ",\"t60\":" + json(P.t60) +
        ",\"hfDb\":" + json(P.hfDb) + ",\"cavQ\":" + json(P.cavQ) + ",\"portQ\":" + json(P.portQ) + ",\"strikeAt\":" +
        (P.strikeAt.empty() ? std::string("null") : jsonList(P.strikeAt)) + ",\"keep\":" + json(P.keep) + ",\"maxModes\":" + json(P.maxModes) +
        ",\"beaterMass\":" + json(P.beaterMass) + ",\"mic\":" + jsonList(P.mic) + ",\"radOff\":" + json(P.radOff) + ",\"topMic\":" + (P.topMic ? jsonList(*P.topMic) : "null") +
        ",\"frontDist\":" + json(P.frontDist) + ",\"micCut\":" + json(P.micCut) + ",\"whole\":" + json(P.whole) + ",\"lugSpread\":" + json(P.lugSpread) + ",\"lugTurn\":" + json(P.lugTurn) +
        ",\"mount\":" + jsonList(P.mount) + ",\"hfLevel\":" + json(P.hfLevel) + ",\"friction\":" + json(P.friction) +
        ",\"airMass\":" + json(P.airMass) + ",\"t60R\":" + json(P.t60R) + ",\"portLoss\":" + json(P.portLoss) + ",\"airLoss\":" + jsonList(P.airLoss) +
        ",\"pillow\":" + jsonList(P.pillow) + ",\"foot\":" + json(P.foot) + ",\"leg\":" + json(P.leg) + ",\"back\":" + json(P.back) + ",\"direct\":" + json(P.direct) +
        ",\"floor\":" + jsonList(P.floor) + ",\"wires\":" + jsonList(P.wires) + "}";
  return out.c_str();
}
// out: K, p, lam; speed; hold; out gain for mic
API void rs_kick_beater(const char *inst, double hard, double *o) { const Beater b = kickBeater(inst, hard); o[0] = b.K; o[1] = b.p; o[2] = b.lam; }
API double rs_kick_speed(const char *inst, double vel) { return kickSpeed(inst, vel); }
API double rs_kick_hold(const char *inst) { return kickHold(inst); }
API double rs_kick_out_gain(const char *inst, const char *mic) { return kickOutGain(inst, mic); }
API const char *rs_kick_mic_default(const char *inst) { return (out = kickMicDefault(inst)).c_str(); }

// out: age, pickup, action / tone, drive, mid, inGain (nan: unset) / x, width, angle, force, time
API void rs_string_tables_for(const char *inst, const Settings *ui, double *o) { const TableOpts t = stringTablesFor(inst, *ui); o[0] = t.age; o[1] = t.pickup; o[2] = t.action; }
API void rs_string_amp_for(const char *inst, const Settings *ui, double *o) {
  const AmpKnobs k = stringAmpFor(inst, *ui);
  o[0] = k.tone.value_or(NAN); o[1] = k.drive.value_or(NAN); o[2] = k.mid.value_or(NAN); o[3] = k.inGain.value_or(NAN);
}
API void rs_string_pluck_how(const char *inst, const Settings *ui, unsigned s, int fret, double vel, int pull, double *o) {
  const Pluck p = pull ? pullHow(inst, *ui, s, fret) : pluckHow(inst, *ui, s, fret, vel);
  o[0] = p.x; o[1] = p.width; o[2] = p.angle; o[3] = p.force; o[4] = p.time; o[5] = p.slip;
}
API double rs_string_hold_damp(const char *inst, const Settings *ui) { return holdDamp(inst, *ui); }
// busy: a mask of strings; out: s, fret, cost (s -1: none)
API void rs_string_place(const char *inst, int pitch, double hand, int last, unsigned busy, int legato, double *o) {
  std::vector<bool> b(8);
  for (unsigned i = 0; i < 8; i++) b[i] = (busy >> i) & 1;
  const auto p = placeNote(inst, pitch, hand, last, b, legato);
  o[0] = p ? double(p->s) : -1; o[1] = p ? p->fret : 0; o[2] = p ? p->cost : 0;
}
API const char *rs_chords_json() {
  out = "{";
  for (const auto &[n, c] : chords()) {
    out += (out.size() > 1 ? "," : "") + json(n) + ":[";
    for (unsigned i = 0; i < c.size(); i++) out += (i ? "," : "") + (c[i] ? json(double(*c[i])) : std::string("null"));
    out += "]";
  }
  return (out += "}").c_str();
}
API void rs_pedal_rates(double *o) { const PedalRates &r = pedalRates(); o[0] = r.calm; o[1] = r.follow; o[2] = r.stamp; o[3] = r.release; }

/* ---------------------- module 9: the session and the offline renderer ---------------------- */
#include "resonant/session.hpp"

namespace {
struct Rendered {
  Offline::Result r;
  std::vector<std::string> stems;
  std::string err;
};
}  // namespace

/**
 * Render a score (JSON) at a rate with a seed; stems: each piece's output too; wire: the session's messages cross the
 * wire to the mix and back (resonant/wire.hpp loopback). Read it with rs_rendered_*.
 */
API Rendered *rs_offline_render(const char *score, double rate, unsigned seed, int stems, int wire) {
  auto *o = new Rendered();
  try {
    Offline off(rate, seed, nullptr, wire != 0);
    o->r = off.render(Json::parse(score), stems != 0);
    for (const auto &[p, x] : o->r.stems) o->stems.push_back(p);
  } catch (const std::exception &e) {
    o->err = e.what();
  }
  return o;
}
API const char *rs_rendered_error(const Rendered *o) { return o->err.c_str(); }
API unsigned rs_rendered_length(const Rendered *o) { return unsigned(o->r.left.size()); }
API const float *rs_rendered_left(const Rendered *o) { return o->r.left.data(); }
API const float *rs_rendered_right(const Rendered *o) { return o->r.right.data(); }
API unsigned rs_rendered_stems(const Rendered *o) { return unsigned(o->stems.size()); }
API const char *rs_rendered_stem_name(const Rendered *o, unsigned i) { return o->stems[i].c_str(); }
API const float *rs_rendered_stem(const Rendered *o, unsigned i) { return o->r.stems.at(o->stems[i]).data(); }
API void rs_rendered_free(Rendered *o) { delete o; }

namespace {
std::uint64_t fnv(const void *p, std::size_t n) {
  std::uint64_t h = 1469598103934665603ull;
  for (std::size_t i = 0; i < n; i++) h = (h ^ static_cast<const std::uint8_t *>(p)[i]) * 1099511628211ull;
  return h;
}
std::string hex(std::uint64_t h) {
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(h));
  return b;
}
}  // namespace

/**
 * What each voice would draw after a score (its View, from its sims' reports), as JSON: { piece: { engine, engines
 * (each engine it reported, in turn), asleep, modes, u, e (hashes of the surface), n (its size), strings (hash),
 * beater } }. wire: the reports cross the wire. delay >= 0: the modes are solved elsewhere, each answer arriving
 * `delay` chunks after it was asked for (as the page's modes worker's); -1: beside the session, as offline.
 */
API char *rs_views(const char *score, double rate, unsigned seed, int wire, int delay) {
  std::string out;
  try {
    const Json sc = Json::parse(score);
    Offline off(rate, seed, nullptr, wire != 0);
    Session &s = off.session();
    struct Ask {
      std::string key;
      const Spec *spec;
      Grid grid;
      int due;
    };
    std::vector<Ask> asks;
    int chunk = 0;
    if (delay >= 0)
      s.solveElsewhere([&](const std::string &key, const Spec &spec, const Grid &grid, const std::string &) {
        asks.push_back({key, &spec, grid, chunk + delay});
      });
    std::map<std::string, std::vector<std::string>> engines;
    off.start(sc, false);
    while (off.advance()) {
      off.mix();
      chunk++;
      for (std::size_t i = 0; i < asks.size();) {
        if (asks[i].due > chunk) { i++; continue; }
        const Ask a = asks[i];
        asks.erase(asks.begin() + std::ptrdiff_t(i));
        s.provide(a.key, solveFor(*a.spec, a.grid));
      }
      for (const std::string &p : s.pieces()) {
        auto &e = engines[p];
        const std::string &now = s.voice(p)->view.engine;
        if (!now.empty() && (e.empty() || e.back() != now)) e.push_back(now);
      }
    }
    off.finish();
    out = "{";
    for (const std::string &p : s.pieces()) {
      const View &w = s.voice(p)->view;
      std::uint64_t sh = 1469598103934665603ull;
      for (const auto &x : w.strings) sh = sh * 31 + fnv(x.y.data(), x.y.size() * 4) + std::uint64_t(x.fret);
      char beater[80] = "null";
      if (w.beater) std::snprintf(beater, sizeof beater, "[%.17g,%.17g]", w.beater->first, w.beater->second);
      std::string es;
      for (const std::string &e : engines[p]) es += (es.empty() ? "\"" : ",\"") + e + "\"";
      if (out.size() > 1) out += ",";
      out += "\"" + p + "\":{\"engine\":\"" + w.engine + "\",\"engines\":[" + es + "],\"asleep\":" + (w.asleep ? "true" : "false") +
             ",\"modes\":" + std::to_string(w.modes) + ",\"n\":" + std::to_string(w.u.size()) + ",\"u\":\"" +
             hex(fnv(w.u.data(), w.u.size() * 4)) + "\",\"e\":\"" + hex(fnv(w.e.data(), w.e.size() * 4)) + "\",\"strings\":\"" + hex(sh) +
             "\",\"beater\":" + beater + "}";
    }
    out += "}";
  } catch (const std::exception &e) {
    out = std::string("{\"error\":") + "\"" + e.what() + "\"}";
  }
  char *r = static_cast<char *>(std::malloc(out.size() + 1));
  std::memcpy(r, out.c_str(), out.size() + 1);
  return r;
}
API double rs_master_gain(double vol) { return masterGain(vol); }
API void rs_pan_gains(double gain, double pan, double *o) { const auto [l, r] = panGains(gain, pan); o[0] = l; o[1] = r; }

// module 10: the kit's kernels from the templates (runtime/src/wgsl.cpp). in: JSON
//   {"WG": 256, "subgroups": false, "voices": [{"spec": "drum", "G": 40, "shape": "round", "bases": {"st": 8, ...}},
//                                             {"modal": "drum2", "name": "kick", "bases": {...}}]}
// out: the kit's code (rs_kit_wgsl), a voice's step-change pass (rs_retime_wgsl: voice i), or "error: ..."
#include "resonant/json.hpp"
#include "resonant/wgsl.hpp"
namespace {
std::vector<wgsl::KitVoice> kitVoices(const Json &j) {
  std::vector<wgsl::KitVoice> vs;
  for (const Json &v : j.get("voices")->array()) {
    wgsl::KitVoice k;
    if (const Json *b = v.get("bases"))
      for (std::size_t r = 0; r < wgsl::REGIONS.size(); r++) k.bases[r] = std::uint32_t(b->num(wgsl::REGIONS[r]).value_or(0));
    if (auto m = v.str("modal")) {
      k.modal = *m;
      k.name = v.str("name").value_or("");
    } else {
      const Spec &s = *spec(*v.str("spec"));
      k.grid = wgsl::gridTemplate(s.id);
      const unsigned G = unsigned(*v.num("G"));
      const Grid g = buildGrid(s, G, s.gpu.R * G / s.gpu.G, v.str("shape").value_or(""));
      k.G = G; k.NI = unsigned(g.ix.size());
      if (k.grid->kind == "split") { const wgsl::Split sp = wgsl::splitCounts(g); k.NI0 = sp.NI0; }
    }
    vs.push_back(std::move(k));
  }
  return vs;
}
}  // namespace
API const char *rs_kit_wgsl(const char *in) {
  try {
    const Json j = Json::parse(in);
    const wgsl::Kit kit = wgsl::kitWGSL(kitVoices(j), unsigned(*j.num("WG")), j.truthy("subgroups"));
    out = kit.code;
  } catch (const std::exception &e) { out = std::string("error: ") + e.what(); }
  return out.c_str();
}
API const char *rs_retime_wgsl(const char *in, int i) {
  try {
    const wgsl::KitVoice v = kitVoices(Json::parse(in))[std::size_t(i)];
    out = wgsl::retimeWGSL(*v.grid, v.G, v.NI, v.bases);
  } catch (const std::exception &e) { out = std::string("error: ") + e.what(); }
  return out.c_str();
}

// a modal kind (drum2, bass, guitar) as the build's table gives it to the GPU host (kit_wgsl.inc), table = 1, or as
// the C++ lays its assembly out, table = 0: field 0 tapes (its outputs), 1 words, 2 the word that holds the sample
// count, 3-5 the state, coefficient and index regions' capacity, 6 the state words read back. -1: no such kind.
#include "resonant/gpu_layout.hpp"
API int rs_modal_kind(const char *kind, int table, int field) {
  if (table) {
    const wgsl::ModalKindInfo *k = wgsl::modalKind(kind);
    if (!k) return -1;
    const unsigned v[] = {k->tapes, k->words, k->nWord, k->st, k->md, k->ix, k->read};
    return int(v[field]);
  }
  const AssemblyDef *a = assembly(kind);
  if (!a) return -1;
  const WgslLayout L = wgslLayout(*a);
  const GpuCapacity c = gpuCapacity(*a);
  const unsigned v[] = {unsigned(a->outputs.size()), L.words, L.nWord, c.st, c.md, c.ix, c.read};
  return int(v[field]);
}

// module 10: the GPU host (runtime/src/gpu.cpp), driven by test/runtime/gpu.test.js beside src/core/gpu.js on the
// same Dawn. Nothing here waits: the test polls rs_gpu_ready and rs_gpu_reading while Node's event loop runs.
#ifdef RESONANT_GPU
#include <deque>
#include <memory>
#include "resonant/gpu.hpp"
namespace {
std::unique_ptr<GpuEngine> gpu;
int gpuOpen = 0;   // 0 opening, 1 open, -1 none
std::string gpuWhy;
struct Batch { std::vector<float> samples, state; };
std::vector<GpuKernel *> handles;
std::vector<std::deque<Batch>> batches;
}  // namespace
API void rs_gpu_open() {
  gpuOpen = 0;
  GpuEngine::create([](std::unique_ptr<GpuEngine> g, std::string why) { gpu = std::move(g); gpuOpen = gpu ? 1 : -1; gpuWhy = why; });
}
API int rs_gpu_ready() { return gpuOpen; }
API const char *rs_gpu_info() {
  out = gpu ? gpu->name + "|" + std::to_string(gpu->WG) + "|" + std::to_string(gpu->subgroups) + "|" + std::to_string(gpu->timestamps) : gpuWhy;
  return out.c_str();
}
API int rs_gpu_add_voice(int s, unsigned G, double R, const char *shape) {
  const Spec &sp = specs()[std::size_t(s)];
  const Grid g = buildGrid(sp, G, R, shape);
  handles.push_back(gpu->addVoice(sp, g));
  batches.emplace_back();
  return int(handles.size() - 1);
}
API void rs_gpu_release(int h) { gpu->release(handles[std::size_t(h)]); }
API void rs_gpu_set_airy(int h) { gpu->setAiry(handles[std::size_t(h)]); }
API void rs_gpu_write_state(int h, const float *cur, const float *prev, const float *e, float r, float vk) {
  gpu->writeState(handles[std::size_t(h)], cur, prev, {}, e, r, vk);
}
API void rs_gpu_retime(int h, double ratio) { gpu->retime(ratio, handles[std::size_t(h)]); }
API void rs_gpu_begin() { gpu->beginFrame(); }
API void rs_gpu_end() { gpu->endFrame(); }
API int rs_gpu_dispatch(int h, unsigned k, const void *block, unsigned bytes, double fs) {
  GpuOn on;
  auto pending = std::make_shared<Batch>();
  on.samples = [pending](std::vector<float> &&s) { pending->samples = std::move(s); };
  on.vis = [h, pending](std::vector<float> &&v) { pending->state = std::move(v); batches[std::size_t(h)].push_back(std::move(*pending)); };
  return gpu->dispatch(handles[std::size_t(h)], k, block, bytes, fs, std::move(on)) ? 1 : 0;
}
API unsigned rs_gpu_reading() { return unsigned(gpu->reading()); }
API unsigned rs_gpu_errors() { return unsigned(gpu->errors().size()); }
API const char *rs_gpu_error(unsigned i) { return gpu->errors()[i].c_str(); }
// the oldest batch delivered for h: its samples and state (then rs_gpu_pop)
API unsigned rs_gpu_batches(int h) { return unsigned(batches[std::size_t(h)].size()); }
API const float *rs_gpu_samples(int h, unsigned *n) { const Batch &b = batches[std::size_t(h)].front(); *n = unsigned(b.samples.size()); return b.samples.data(); }
API const float *rs_gpu_state(int h, unsigned *n) { const Batch &b = batches[std::size_t(h)].front(); *n = unsigned(b.state.size()); return b.state.data(); }
API void rs_gpu_pop(int h) { batches[std::size_t(h)].pop_front(); }

// the offline renderer with GPU voices (runtime/src/gpu_voices.cpp) on the open GPU, a chunk at a time: the test
// waits for rs_gpu_reading() == 0 between rs_goff_advance and rs_goff_mix, as src/core/offline.js awaits the GPU
#include "resonant/gpu_voices.hpp"
namespace {
struct GpuRender {
  Json score;
  GpuVoices voices;
  Offline off;
  GpuRender(const char *s, double rate, unsigned seed, bool wire)
      : score(Json::parse(s)), voices(*gpu), off(rate, seed, &voices, wire) {}
};
}  // namespace
API GpuRender *rs_goff_new(const char *score, double rate, unsigned seed, int stems, int wire) {
  auto *r = new GpuRender(score, rate, seed, wire != 0);
  r->off.start(r->score, stems != 0);
  return r;
}
API int rs_goff_advance(GpuRender *r) { return r->off.advance() ? 1 : 0; }
API int rs_goff_again(GpuRender *r) { return r->off.again() ? 1 : 0; }
API void rs_goff_mix(GpuRender *r) { r->off.mix(); }
API Rendered *rs_goff_finish(GpuRender *r) {
  auto *o = new Rendered();
  o->r = r->off.finish();
  for (const auto &[p, x] : o->r.stems) o->stems.push_back(p);
  delete r;
  return o;
}
API unsigned rs_rendered_unders(const Rendered *o) { return o->r.unders; }
#endif
