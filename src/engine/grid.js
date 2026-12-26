import { STENCIL_RADIUS } from '../lang/lang.js';
import { geometryOf } from '../lang/geometry.js';

/**
 * Build the simulation grid for an instrument: which cells are inside, the
 * per-cell fields, and a mask texture for drawing.
 * Cell (i, j) has unit coordinates x = (i + 0.5 - G/2) / R, y likewise.
 * Cells within STENCIL_RADIUS of the grid edge are never inside. The outline and
 * the fields are the instrument's geometry (spec.geometry, src/lang/geometry.js);
 * ui.shape picks the outline (and the fields that go with it) where there are several.
 *
 * A free edge (spec.geometry.edge 'free': a cymbal's rim): the grid also holds the ring of cells just outside the
 * outline (each with an inside neighbour, diagonals too: a plate's twisting reaches its cells' corners). Its fields give them no bending stiffness (the instrument's dk is 0
 * there), so the moment vanishes at the rim and the rim moves as it will: without them every cell outside stays 0
 * and holds the rim still (simply supported).
 *
 * spec.geometry.least names a field measured from its least value over the cells (the hi-hat's gap: 0 where its cymbals
 * first meet, on every grid); cells it says 1e9 of stay so.
 */
export function buildGrid(spec, G, R, ui = {}) {
  const NN = G * G, M = STENCIL_RADIUS, geo = geometryOf(spec);
  const inside = new Uint8Array(NN), ix = [], fields = {};
  for (const f of spec.fields) fields[f] = new Float32Array(NN);
  const at = (i) => (i + 0.5 - G / 2) / R;
  for (let j = M; j < G - M; j++) for (let i = M; i < G - M; i++) if (geo.mask(at(i), at(j), ui)) inside[j * G + i] = 1;
  if (spec.geometry.edge === 'free') {
    const ring = [];
    for (let j = M; j < G - M; j++) for (let i = M; i < G - M; i++) {
      const k = j * G + i;
      if (!inside[k] && (inside[k - 1] || inside[k + 1] || inside[k - G] || inside[k + G]
        || inside[k - G - 1] || inside[k - G + 1] || inside[k + G - 1] || inside[k + G + 1])) ring.push(k);
    }
    for (const k of ring) inside[k] = 1;
  }
  for (let k = 0; k < NN; k++) {
    if (!inside[k]) continue;
    const x = at(k % G), y = at((k / G) | 0);
    ix.push(k);
    for (const f of spec.fields) fields[f][k] = geo.fields[f](x, y, ui);
  }
  const F = fields[spec.geometry.least];
  if (F) {
    let m = Infinity;
    for (const k of ix) m = Math.min(m, F[k]);
    for (const k of ix) if (F[k] < 1e8) F[k] -= m;
  }
  return { G, R, NN, inside, ix: Uint32Array.from(ix), fields, tex: maskTexture(G, inside, ix), shape: ui.shape };
}

/** RGBA8 mask for the draw shader: r = inside, b = distance to the nearest edge cell (cells / 8). */
function maskTexture(G, inside, ix) {
  const tex = new Uint8Array(G * G * 4), edge = [];
  for (const k of ix) if (!inside[k - 1] || !inside[k + 1] || !inside[k - G] || !inside[k + G]) edge.push(k % G, (k / G) | 0);
  for (const k of ix) {
    const i = k % G, j = (k / G) | 0;
    let m = 64;
    for (let e = 0; e < edge.length; e += 2) m = Math.min(m, (edge[e] - i) ** 2 + (edge[e + 1] - j) ** 2);
    tex[k * 4] = 255;
    tex[k * 4 + 2] = Math.round((Math.min(8, Math.sqrt(m)) / 8) * 255);
  }
  return tex;
}

/** Each row's span of inside cells, [lo, hi) (0, 0 for a row with none): the CPU kernels sweep these. */
export function rowSpans(grid) {
  const { G, inside } = grid, lo = new Uint32Array(G), hi = new Uint32Array(G);
  for (let j = 0; j < G; j++) {
    let l = G, h = 0;
    for (let i = 0; i < G; i++) if (inside[j * G + i]) { l = Math.min(l, i); h = i + 1; }
    if (h > l) { lo[j] = l; hi[j] = h; }
  }
  return { lo, hi };
}

/** Index of the inside cell nearest to grid coordinates (x, y). */
export function nearestInside(grid, x, y) {
  let best = grid.ix[0], bd = Infinity;
  for (const k of grid.ix) {
    const d = ((k % grid.G) + 0.5 - x) ** 2 + (((k / grid.G) | 0) + 0.5 - y) ** 2;
    if (d < bd) { bd = d; best = k; }
  }
  return best;
}
