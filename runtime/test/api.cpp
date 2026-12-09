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
