/**
 * Web Worker that solves for mode shapes off the page's main thread.
 * In:  { id, B, L, G, ix, lambdaMax, airy }    Out: { id, modes, airy } or { id, error }
 * (airy: how many in-plane stress modes the plate coupling wants, 0 for none)
 */
import { solveModes } from './modes.js';
import { airyModes } from '../engine/coupling.js';

self.onmessage = (e) => {
  const { id, B, L, G, ix, lambdaMax, airy: want, kind } = e.data;
  try {
    const modes = solveModes(B, L, { G, ix }, { lambdaMax });
    const airy = want ? airyModes(L, { G, ix }, want, kind) : null;
    self.postMessage({ id, modes, airy }, [modes.phi.buffer]);
  } catch (err) {
    self.postMessage({ id, error: String(err?.stack || err) });
  }
};
