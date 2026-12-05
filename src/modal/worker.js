/**
 * Web Worker that solves for mode shapes off the page's main thread.
 * In:  { id, B, L, G, ix, lambdaMax }    Out: { id, modes } or { id, error }
 */
import { solveModes } from './modes.js';

self.onmessage = (e) => {
  const { id, B, L, G, ix, lambdaMax } = e.data;
  try {
    const modes = solveModes(B, L, { G, ix }, { lambdaMax });
    self.postMessage({ id, modes }, [modes.phi.buffer]);
  } catch (err) {
    self.postMessage({ id, error: String(err?.stack || err) });
  }
};
