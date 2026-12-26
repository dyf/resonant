/**
 * Contact between facing cells (spec.contact: the hi-hat's two cymbals), the same iteration in both backends
 * (engine/c.js, engine/wgsl-split.js).
 *
 * Force law: F = max(0, K d^1.5 (1 + lam (d - dcur)) + visc (d - dcur)), d the overlap after the push, dcur the
 * overlap now (instrument parameters named by spec.contact). The two cells move apart by c F (c: the sum of their
 * force-to-displacement factors), so F is solved implicitly: the overlap after the step solves
 *   g(d) = d - d0 + c phi(d) = 0,
 * d0 the overlap the step predicts without contact. g grows with d and is convex, so Newton from d0 comes down onto
 * the root without overshooting. A fixed 4 steps, no branches, lands within 1e-4 of the exact force at the
 * stiffness we use (always a touch under it), and the same count everywhere keeps a GPU warp together.
 *
 * contactF(s, dcur, c, K, visc): s the separation the step predicts without contact (overlap d0 = -s); returns F >= 0.
 *
 * Solved after the step, the spring drains what moves against it, whatever its viscosity: cells that rattle on it lose
 * their highs, cells held together do not. So a shut pair is held stiffer (spec.contact.shutK times K), and hardly
 * slides or pumps air: its viscosity, rubbing and squeeze film fade out as it shuts (shutShare). Never the other way,
 * reading the spring before the step to drain nothing: on coarse grids the shut hat then whistled on by itself.
 *
 * lam, squeeze and shutBy are optional: without them the law has no such term, no film is squeezed here (the hi-hat's air is
 * src/engine/air.js) and a shut pair is as any other. within: cells further apart at rest than this never meet.
 */
/** How far the pair is shut, in a kernel where actZ is the rod's position: 0 until the rims touch, 1 from spec.contact.shutBy below. */
export const shutShare = (lang, CT) => (!CT.shutBy ? '0.0' : lang === 'wgsl'
  ? `min(1.0, max(0.0, -actZ / ${CT.shutBy.toFixed(6)}))`
  : `fminf(1.0f, fmaxf(0.0f, -actZ / ${CT.shutBy.toFixed(6)}f))`);
export const contactSolve = (lang, CT) => {
  const K = 'K', L = CT.lam ? `Q.${CT.lam}` : null, CV = 'visc', w = lang === 'wgsl';
  const sq = w ? 'sqrt' : 'sqrtf', mx = w ? 'max' : 'fmaxf', f = (x) => (w ? x : `${x}f`), v = w ? 'var' : 'float', l = w ? 'let' : 'const float';
  const dmOf = (d) => (L ? `${mx}(${f('1.0')} + ${L} * (${d} - dcur), ${f('0.0')})` : null), times = (d) => (L ? ` * ${dmOf(d)}` : '');
  const body = `
  ${l} d0 = -s;
  if (d0 <= ${f('0.0')}) { return ${f('0.0')}; }
  // the force law grows with the overlap, so with no force it is largest: if that is not pushing, F = 0
  if (${K} * d0 * ${sq}(d0)${times('d0')} + ${CV} * (d0 - dcur) <= ${f('0.0')}) { return ${f('0.0')}; }
  ${v} d = d0;
  for (${w ? 'var it = 0' : 'int it = 0'}; it < 4; it++) {
    ${l} rd = ${sq}(d);${L ? ` ${l} dm = ${dmOf('d')};` : ''}
    ${l} ph = ${K} * d * rd${L ? ' * dm' : ''} + ${CV} * (d - dcur);
    ${l} on = ${w ? `select(0.0, 1.0, ph > 0.0)` : '(ph > 0.0f ? 1.0f : 0.0f)'};
    ${l} g = d - d0 + c * on * ph;
    ${l} dg = ${f('1.0')} + c * on * (${K} * (${f('1.5')} * rd${L ? ` * dm + d * rd * ${L}` : ''}) + ${CV});
    d = ${mx}(d - g / dg, ${f('0.0')});
  }
  return ${mx}((d0 - d) / c, ${f('0.0')});`;
  if (w) return `fn contactF(s: f32, dcur: f32, c: f32, K: f32, visc: f32) -> f32 {${body}\n}`;
  // natively without branches, so that a loop over pairs runs in whole vectors (engine/c.js). In WebAssembly, with half
  // the lanes, that was slower than skipping the pairs that do not meet (the hi-hat shut: 1.8x real time, then 1.4x)
  return `#if defined(__wasm__)
static float contactF(float s, float dcur, float c, float K, float visc) {${body}\n}
#else
static inline __attribute__((always_inline)) float contactF(float s, float dcur, float c, float K, float visc) {
  const float d0 = fmaxf(-s, 0.0f);
  const float push = ${K} * d0 * sqrtf(d0)${L ? ` * fmaxf(1.0f + ${L} * (d0 - dcur), 0.0f)` : ''} + ${CV} * (d0 - dcur);   // largest with no force
  float d = d0;
  for (int it = 0; it < 4; it++) {
    const float rd = sqrtf(d)${L ? `, dm = fmaxf(1.0f + ${L} * (d - dcur), 0.0f)` : ''};
    const float ph = ${K} * d * rd${L ? ' * dm' : ''} + ${CV} * (d - dcur), on = ph > 0.0f ? 1.0f : 0.0f;
    d = fmaxf(d - (d - d0 + c * on * ph) / (1.0f + c * on * (${K} * (1.5f * rd${L ? ` * dm + d * rd * ${L}` : ''}) + ${CV})), 0.0f);
  }
  return push > 0.0f ? fmaxf((d0 - d) / c, 0.0f) : 0.0f;
}
#endif`;
};
