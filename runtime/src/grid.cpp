#include "resonant/grid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace resonant {

namespace {

const Outline &outlineOf(const Spec &spec, std::string_view shape) {
  for (const Outline &o : spec.outlines)
    if (o.name == shape) return o;
  return spec.outlines.front();
}

void maskTexture(Grid &g) {
  const unsigned G = g.G;
  g.tex.assign(g.NN * 4, 0);
  std::vector<int> edge;   // i, j of each inside cell with a neighbour outside
  for (std::uint32_t k : g.ix)
    if (!g.inside[k - 1] || !g.inside[k + 1] || !g.inside[k - G] || !g.inside[k + G]) {
      edge.push_back(int(k % G));
      edge.push_back(int(k / G));
    }
  for (std::uint32_t k : g.ix) {
    const int i = int(k % G), j = int(k / G);
    int m = 64;
    for (std::size_t e = 0; e < edge.size(); e += 2) {
      const int di = edge[e] - i, dj = edge[e + 1] - j;
      m = std::min(m, di * di + dj * dj);
    }
    g.tex[k * 4] = 255;
    g.tex[k * 4 + 2] = std::uint8_t(std::floor(std::min(8.0, std::sqrt(double(m))) / 8 * 255 + 0.5));   // Math.round
  }
}

}  // namespace

Grid buildGrid(const Spec &spec, unsigned G, double R, std::string_view shape, const std::vector<double> &own) {
  const Outline &o = outlineOf(spec, shape);
  const double which = double(&o - spec.outlines.data());
  const std::vector<double> values = !own.empty() ? own : ownValues(spec, [&](std::string_view id) { return id == "shape" ? std::optional(which) : std::nullopt; });
  Grid g = buildGrid(o.inside, o.fields, G, R, o.freeEdge, values.data());
  if (spec.least >= 0) {
    std::vector<float> &f = g.fields[std::size_t(spec.least)];
    float m = std::numeric_limits<float>::infinity();
    for (std::uint32_t k : g.ix) m = std::min(m, f[k]);
    for (std::uint32_t k : g.ix) if (f[k] < 1e8f) f[k] = float(double(f[k]) - double(m));
  }
  return g;
}

Grid plateGrid(const Grid &grid, double plate) {
  const unsigned G = grid.G, H = G / 2;
  Grid g;
  g.G = H; g.R = grid.R * plate; g.NN = std::size_t(H) * H;
  g.inside.assign(g.NN, 0);
  g.lo.assign(H, 0);
  g.hi.assign(H, 0);
  for (unsigned j = 0; j < H; j++)
    for (unsigned i = 0; i < H; i++) {
      if (!grid.inside[std::size_t(j + H / 2) * G + i]) continue;
      if (!g.hi[j]) g.lo[j] = i;
      g.hi[j] = i + 1;
      g.inside[std::size_t(j) * H + i] = 1;
      g.ix.push_back(j * H + i);
    }
  return g;
}

std::uint32_t plateCell(const Grid &grid, std::uint32_t k) {
  const unsigned G = grid.G, H = G / 2, j = std::clamp(k / G, H / 2, H / 2 + H - 1) - H / 2;
  return j * H + k % G % H;
}

Grid roundGrid(unsigned G, double R) {
  // src/instruments/shapes.js SHAPES.round
  return buildGrid([](double x, double y, const double *) { return double(x * x + y * y < 1.0); }, {}, G, R);
}

Grid buildGrid(GeometryFn inside, const std::vector<GeometryFn> &fieldFns, unsigned G, double R, bool freeEdge, const double *own) {
  Grid g;
  g.G = G; g.R = R; g.NN = std::size_t(G) * G;
  g.inside.assign(g.NN, 0);
  g.fields.assign(fieldFns.size(), std::vector<float>(g.NN, 0.0f));
  const unsigned M = STENCIL_RADIUS;
  for (unsigned j = M; j < G - M; j++)
    for (unsigned i = M; i < G - M; i++) {
      const double x = (i + 0.5 - G / 2.0) / R, y = (j + 0.5 - G / 2.0) / R;
      if (inside(x, y, own) != 0) g.inside[std::size_t(j) * G + i] = 1;
    }
  if (freeEdge) {   // the rim's ring (src/engine/grid.js)
    std::vector<std::uint8_t> ring(g.NN, 0);
    for (unsigned j = M; j < G - M; j++)
      for (unsigned i = M; i < G - M; i++) {
        const std::size_t k = std::size_t(j) * G + i;
        if (!g.inside[k] && (g.inside[k - 1] || g.inside[k + 1] || g.inside[k - G] || g.inside[k + G] || g.inside[k - G - 1] ||
                             g.inside[k - G + 1] || g.inside[k + G - 1] || g.inside[k + G + 1]))
          ring[k] = 1;
      }
    for (std::size_t k = 0; k < g.NN; k++) g.inside[k] |= ring[k];
  }
  for (unsigned j = 0; j < G; j++)
    for (unsigned i = 0; i < G; i++) {
      const std::size_t k = std::size_t(j) * G + i;
      if (!g.inside[k]) continue;
      const double x = (i + 0.5 - G / 2.0) / R, y = (j + 0.5 - G / 2.0) / R;
      g.ix.push_back(std::uint32_t(k));
      for (std::size_t f = 0; f < fieldFns.size(); f++) g.fields[f][k] = float(fieldFns[f](x, y, own));
    }
  maskTexture(g);
  g.lo.assign(G, 0);
  g.hi.assign(G, 0);
  for (unsigned j = 0; j < G; j++) {
    unsigned l = G, h = 0;
    for (unsigned i = 0; i < G; i++)
      if (g.inside[std::size_t(j) * G + i]) { l = std::min(l, i); h = i + 1; }
    if (h > l) { g.lo[j] = l; g.hi[j] = h; }
  }
  return g;
}

std::uint32_t nearestInside(const Grid &grid, double x, double y) {
  std::uint32_t best = grid.ix.empty() ? 0 : grid.ix[0];
  double bd = std::numeric_limits<double>::infinity();
  for (std::uint32_t k : grid.ix) {
    const double dx = (k % grid.G) + 0.5 - x, dy = (k / grid.G) + 0.5 - y, d = dx * dx + dy * dy;
    if (d < bd) { bd = d; best = k; }
  }
  return best;
}

}  // namespace resonant
