/**
 * Contact between facing cells (spec.contact: the hi-hat's two cymbals), for both kernels (engine/c.js, engine/wgsl-split.js).
 *
 * Force law: F = max(0, K d^1.5 + visc (d - dcur)), d the overlap after the push, dcur the overlap now (instrument
 * parameters named by spec.contact). The two cells move apart by c F (c: the sum of their force-to-displacement factors),
 * so F is solved implicitly: the overlap after the step solves
 *   g(d) = d - d0 + c phi(d) = 0,
 * d0 the overlap the step predicts without contact. g grows with d and is convex, so Newton from d0 comes down onto
 * the root without overshooting. A fixed 4 steps, no branches, lands within 1e-4 of the exact force at the
 * stiffness we use (always a touch under it): the same count everywhere keeps a GPU warp together, and natively a loop
 * over pairs runs in whole vectors.
 *
 * contactF(s, dcur, c, K, visc): s the separation the step predicts without contact (overlap d0 = -s); returns F >= 0.
 *
 * spec.contact.within: cells further apart at rest than this never meet.
 */
import { law, lawFn } from './laws.js';

const FORCE = lawFn('the contact', ['s', 'dcur', 'c', 'K', 'visc'], `
  let d0 = max(-s, 0.0);
  let push = K*d0*sqrt(d0) + visc*(d0 - dcur);   // the force grows with the overlap, so with no force it is largest: if that does not push, F = 0
  var d = d0;
  ${[0, 1, 2, 3].map((i) => `
  let rd${i} = sqrt(d); let ph${i} = K*d*rd${i} + visc*(d - dcur);
  var on${i} = 0.0; if (ph${i} > 0.0) { on${i} = 1.0; }
  d = max(d - (d - d0 + c*on${i}*ph${i})/(1.0 + c*on${i}*(K*(1.5*rd${i}) + visc)), 0.0);`).join('')}
  var F = 0.0; if (push > 0.0) { F = max((d0 - d)/c, 0.0); }
  return F;`);

/** The two cells (a and b, at a0 and b0 before the step) pressed apart by F, u each one's force factor; rub: what rubbing takes. */
export const PRESS_APART = law('pressed apart', { args: ['F', 'u', 'rub', 'a0', 'b0'], vars: ['a', 'b'] }, `
  let at = a + u*F; let ab = b - u*F;
  a = at - rub*(at - a0); b = ab - rub*(ab - b0);`);

/**
 * contactF as a function, `name` in C. Pairs that do not meet are let go first, but natively, where that branch would keep a
 * loop over pairs from running in whole vectors (in WebAssembly, with half the lanes, skipping them is the quicker).
 */
export const contactSolve = (lang, name = 'contactF') => (lang === 'wgsl'
  ? FORCE(lang, name, { first: ' if (s >= 0.0) { return 0.0; }' })
  : `#if defined(__wasm__)
${FORCE(lang, name, { how: 'static', first: ' if (s >= 0.0f) return 0.0f;' })}
#else
${FORCE(lang, name, { how: 'static inline __attribute__((always_inline))' })}
#endif`);
