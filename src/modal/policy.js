/**
 * When to play an instrument with modes and when with the explicit grid.
 * Modes reproduce the linear instrument (src/modal/bank.js). The grid is needed
 * for anything local or nonlinear:
 *   - the finger (touching, settling, or still ringing from a rub)
 *   - with wash on: every hit, and afterwards until the crash term has faded
 *     below QUIET (the largest nonlinear gain over the plate, wash x slope^2).
 * After switching to the grid we stay at least MIN_GRID seconds, so short
 * flurries don't flip back and forth.
 */
import { fingerActive } from '../engine/params.js';

export const QUIET = 5e-4;      // calibrated: hard crashes hand over after ~0.7-1.2 s with level within 0.5 dB
export const MIN_GRID = 0.05;

/** Does the next batch of k samples need the grid? */
export function needsGrid(spec, P, ex, k) {
  if (fingerActive(ex)) return true;
  if (spec.modal.nonlinear(P) > 0 && ex.hits.some((h) => h.startS < ex.samp + k && h.startS + h.durS > ex.samp)) return true;
  return false;
}

/** Largest nonlinear gain over the grid state u (the same slope measure the cymbal uses for its bending loss). */
export function crashLevel(spec, P, grid, u) {
  const g = spec.modal.nonlinear(P);
  if (!(g > 0)) return 0;
  const G = grid.G;
  let m = 0;
  for (const k of grid.ix) {
    const sx = u[k + 1] - u[k - 1], sy = u[k + G] - u[k - G], s = sx * sx + sy * sy;
    if (s > m) m = s;
  }
  return g * m;
}

/**
 * Can the grid hand back to the modes now? `since` is how long (seconds) the
 * grid has been running, u its current displacement.
 */
export function canUseModes(spec, P, grid, ex, u, since, k) {
  return since >= MIN_GRID && !needsGrid(spec, P, ex, k) && crashLevel(spec, P, grid, u) < QUIET;
}
