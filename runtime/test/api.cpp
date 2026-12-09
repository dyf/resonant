// A C interface to the runtime's modules for the differential tests (test/runtime): Node drives this, built by
// Emscripten, and the JavaScript module on the same inputs. Test-only: the engine's real interface is messages.
#include <cstdint>
#include <cstring>
#include <vector>

#include "resonant/params.hpp"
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

// ---- module 4: the grid core
#include "resonant/core.hpp"

API Core *rs_core_new(int s) { return new Core(specs()[std::size_t(s)]); }
API void rs_core_free(Core *c) { delete c; }
API void rs_core_setup(Core *c, const Grid *g) { c->setup(*g); }
API void rs_core_reset(Core *c) { c->reset(); }
// na == ~0u: switch the coupling off (nullptr)
API void rs_core_stress(Core *c, unsigned na, unsigned NI, const float *psi) {
  if (na == ~0u) { c->setStress(nullptr); return; }
  StressModes m{na, NI, std::vector<float>(psi, psi + std::size_t(na) * NI)};
  c->setStress(&m);
}
// the k samples into out; returns how many
API unsigned rs_core_run(Core *c, unsigned k, const double *P, Excitation *ex, unsigned K, double fs, float *out) {
  const auto got = c->run(k, P, *ex, K, fs);
  std::copy(got.begin(), got.end(), out);
  return unsigned(got.size());
}
// which: 0 now, 1 one step earlier, 2 energy
API float *rs_core_state(Core *c, int which) { return (which == 0 ? c->cur() : which == 1 ? c->prev() : c->energy()).data(); }
// carry: the first carried value's cells (nullptr: none), e: energy (nullptr: kept)
API void rs_core_set_state(Core *c, const float *cur, const float *prev, const float *carry, const float *e) {
  const std::size_t NN = c->grid().NN;
  std::map<std::string, std::vector<float>> carries;
  if (carry && !c->spec().carries.empty()) carries[c->spec().carries[0]] = std::vector<float>(carry, carry + NN);
  c->setState({cur, NN}, {prev, NN}, carries, e ? std::span<const float>(e, NN) : std::span<const float>());
}
// the kernels alone: block (layout size bytes) as the host wrote it
API unsigned rs_core_run_block(Core *c, const void *block, unsigned bytes, float *out) {
  std::memcpy(c->params(), block, bytes);
  const auto got = c->runBlock();
  std::copy(got.begin(), got.end(), out);
  return unsigned(got.size());
}
