import { STENCIL_RADIUS } from '../lang/lang.js';
import { geometryOf } from '../lang/geometry.js';

/**
 * Build the simulation grid for an instrument: which cells are inside, the
 * per-cell fields, and a mask texture for drawing.
 * Cell (i, j) has unit coordinates x = (i + 0.5 - G/2) / R, y likewise.
 * Cells within STENCIL_RADIUS of the grid edge are never inside. The outline and
 * the fields are the instrument's geometry (spec.geometry, src/lang/geometry.js);
 * ui.shape picks the outline where there are several.
 */
export function buildGrid(spec, G, R, ui = {}) {
  const NN = G * G, M = STENCIL_RADIUS, geo = geometryOf(spec);
  const inside = new Uint8Array(NN), ix = [], fields = {};
  for (const f of spec.fields) fields[f] = new Float32Array(NN);
  for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
    const k = j * G + i, x = (i + 0.5 - G / 2) / R, y = (j + 0.5 - G / 2) / R;
    const ok = i >= M && j >= M && i < G - M && j < G - M && geo.mask(x, y, ui);
    if (!ok) continue;
    inside[k] = 1; ix.push(k);
    for (const f of spec.fields) fields[f][k] = geo.fields[f](x, y);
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
