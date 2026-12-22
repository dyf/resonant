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
 * contactF(s, dcur, c): s the separation the step predicts without contact (overlap d0 = -s); returns F >= 0.
 */
export const contactSolve = (lang, CT) => {
  const K = `Q.${CT.K}`, L = `Q.${CT.lam}`, CV = `Q.${CT.visc}`, w = lang === 'wgsl';
  const sq = w ? 'sqrt' : 'sqrtf', mx = w ? 'max' : 'fmaxf', f = (x) => (w ? x : `${x}f`), v = w ? 'var' : 'float', l = w ? 'let' : 'const float';
  const body = `
  ${l} d0 = -s;
  if (d0 <= ${f('0.0')}) { return ${f('0.0')}; }
  // the force law grows with the overlap, so with no force it is largest: if that is not pushing, F = 0
  if (${K} * d0 * ${sq}(d0) * ${mx}(${f('1.0')} + ${L} * (d0 - dcur), ${f('0.0')}) + ${CV} * (d0 - dcur) <= ${f('0.0')}) { return ${f('0.0')}; }
  ${v} d = d0;
  for (${w ? 'var it = 0' : 'int it = 0'}; it < 4; it++) {
    ${l} rd = ${sq}(d); ${l} dm = ${mx}(${f('1.0')} + ${L} * (d - dcur), ${f('0.0')});
    ${l} ph = ${K} * d * rd * dm + ${CV} * (d - dcur);
    ${l} on = ${w ? `select(0.0, 1.0, ph > 0.0)` : '(ph > 0.0f ? 1.0f : 0.0f)'};
    ${l} g = d - d0 + c * on * ph;
    ${l} dg = ${f('1.0')} + c * on * (${K} * (${f('1.5')} * rd * dm + d * rd * ${L}) + ${CV});
    d = ${mx}(d - g / dg, ${f('0.0')});
  }
  return ${mx}((d0 - d) / c, ${f('0.0')});`;
  if (w) return `fn contactF(s: f32, dcur: f32, c: f32) -> f32 {${body}\n}`;
  // natively without branches, so that a loop over pairs runs in whole vectors (engine/c.js). In WebAssembly, with half
  // the lanes, that was slower than skipping the pairs that do not meet (the hi-hat shut: 1.8x real time, then 1.4x)
  return `#if defined(__wasm__)
static float contactF(float s, float dcur, float c) {${body}\n}
#else
static inline __attribute__((always_inline)) float contactF(float s, float dcur, float c) {
  const float d0 = fmaxf(-s, 0.0f);
  const float push = ${K} * d0 * sqrtf(d0) * fmaxf(1.0f + ${L} * (d0 - dcur), 0.0f) + ${CV} * (d0 - dcur);   // largest with no force
  float d = d0;
  for (int it = 0; it < 4; it++) {
    const float rd = sqrtf(d), dm = fmaxf(1.0f + ${L} * (d - dcur), 0.0f);
    const float ph = ${K} * d * rd * dm + ${CV} * (d - dcur), on = ph > 0.0f ? 1.0f : 0.0f;
    d = fmaxf(d - (d - d0 + c * on * ph) / (1.0f + c * on * (${K} * (1.5f * rd * dm + d * rd * ${L}) + ${CV})), 0.0f);
  }
  return push > 0.0f ? fmaxf((d0 - d) / c, 0.0f) : 0.0f;
}
#endif`;
};
