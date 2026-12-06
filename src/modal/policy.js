/**
 * When to play an instrument with modes and when with the explicit grid.
 * Modes reproduce the linear instrument (src/modal/bank.js). The grid is needed
 * for anything local or nonlinear:
 *   - the finger (touching, settling, or still ringing from a rub)
 *   - with wash on: every hit, and afterwards until the plate coupling's energy
 *     has fallen below QUIET of the vibration's linear energy (crashLevel).
 * After switching to the grid we stay at least MIN_GRID seconds, so short
 * flurries don't flip back and forth.
 */
import { fingerActive } from '../engine/params.js';
import { couplingEnergy, linearEnergy } from '../engine/coupling.js';

export const QUIET = 3e-3;     // calibrated: hard crashes hand back after ~0.6-0.9 s, level within 0.5 dB
export const MIN_GRID = 0.05;

/** Does the next batch of k samples need the grid? */
export function needsGrid(spec, P, ex, k) {
  if (fingerActive(ex)) return true;
  if (spec.modal.nonlinear(P) > 0 && ex.hits.some((h) => h.startS < ex.samp + k && h.startS + h.durS > ex.samp)) return true;
  return false;
}

/**
 * Coupling energy as a fraction of the linear energy for grid state (u, up).
 * ctx: { airy, B } (stress modes and the probed stiffness operator).
 */
export function crashLevel(spec, P, grid, u, up, ctx) {
  const g = spec.modal.nonlinear(P);
  if (!(g > 0) || !ctx?.airy) return 0;
  const E = linearEnergy(ctx.B, spec.modal.coef(P).k, grid, u, up);
  return E > 0 ? couplingEnergy(ctx.airy, grid, u, g) / E : 0;
}

/** Can the grid hand back to the modes now? `since` is how long (seconds) the grid has been running. */
export function canUseModes(spec, P, grid, ex, u, up, since, k, ctx) {
  return since >= MIN_GRID && !needsGrid(spec, P, ex, k) && crashLevel(spec, P, grid, u, up, ctx) < QUIET;
}
