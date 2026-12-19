/**
 * Every grid plays the tuned grid's tones: the stiffness factor per grid size (GRID_TUNE, made by
 * test/reference/grid_tune.js), as instrument-language source for the controls, which see the grid only as R. It sets
 * `tn`, the factor for this R: the table's, linear in R between its sizes, and its end values past them (the tuned
 * grid's own is 1). Both runtimes run the controls to the bit, so they read the same factor.
 */
import { GRID_TUNE } from './grid-tune.js';
import { lit } from '../lang/geometry.js';

/** `var tn = ...;` for instrument id, whose grids have R = ratio * G. */
export function tuneSource(id, ratio) {
  const pts = Object.entries(GRID_TUNE[id].mu).map(([G, f]) => [Number(G) * ratio, f]).sort((a, b) => a[0] - b[0]);
  const seg = pts.slice(0, -1).map(([r0, f0], i) => {
    const [r1, f1] = pts[i + 1];
    return `if (R > ${lit(r0)}) { tn = ${lit(f0)} + (${lit(f1 - f0)} * (R - ${lit(r0)})) / ${lit(r1 - r0)}; }`;
  });
  return `var tn = ${lit(pts[0][1])}; ${seg.join(' ')} if (R >= ${lit(pts.at(-1)[0])}) { tn = ${lit(pts.at(-1)[1])}; }`;
}
