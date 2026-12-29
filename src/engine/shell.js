/**
 * The stiffness a cymbal's curve gives it, for instruments with `shell` (the name of its strength parameter).
 *
 * A cymbal is a shallow cap, not a flat plate: most ways of bending it also stretch the metal, and that is far stiffer.
 * For a cap of curvature c and thickness h the stretching stores 1/2 E h c^2 over the disc of (w - w_s)^2, where w_s is
 * the smooth part of the bending: its share of the shapes r^n cos n(angle) and r^n sin n(angle), which a cap with a free
 * rim can take without stretching (its Airy stress and the stress's slope are 0 at the rim, so the stress's Laplacian,
 * E h c (w - w_s), has no share of any such shape). So the curve is a spring, sqrt(E / density) c radians a second, that
 * pulls every point back to the smooth part: the ring shapes, which on a flat plate swing at 90 Hz and boom, sound at a
 * few hundred, and the shapes with straight nodal lines keep their low tones, which hardly reach the air.
 *
 * The smooth part changes slowly: it is worked out once a sample (how much of each shape: sums over the plate) and
 * carried on in a straight line through the sample's steps, in the carried fields wh (now) and dw (by how much a step).
 * The shapes come from runtime/src/shell.cpp, orthonormal over the grid's cells.
 *
 * Bobbing and rocking (the shapes 1, x and y) bend nothing, so nothing but the stand holds them: spec.params `kr` is how
 * much of the spring still does. Left free, a stroke set the plate moving so far (36 mm) that its highs drowned in the
 * rounding of single floats, a hiss that swelled and faded with it.
 */
export const SHELL_SHAPES = 21;   // up to ten nodal lines: 1 + 2 x 10
/** The most subgroups two plates' kernel allows for (the host keeps to it: runtime/src/gpu.cpp). */
export const PAIR_NSG = 32;
export const SHELL_UNIT = 0.43;   // of the grid's side: the length the GPU's powers of x + i y are taken in (about the radius)

/** The C pieces (src/engine/c.js genC). */
export function cShell(spec, p) {
  if (!spec.shell) return null;
  for (const c of ['wh', 'dw']) if (!spec.carries.includes(c)) throw new Error(`${spec.id}: a shell carries ${c}`);
  const N = SHELL_SHAPES, Q = `Q.${spec.shell}`;
  const rows = (j0, j1, body) => `for (ix j = ${j0}; j < ${j1}; j++) { ix lo = ${p}LO[j], hi = ${p}HI[j]; KIT_PAD(lo, hi, G); KIT_ROW for (ix i = lo; i < hi; i++) { const ix k = j*G + i; ${body} } }`;
  const three = (f) => [0, 1, 2].map(f).join(' ');
  if (spec.plate) return cShellPair(spec, p, N, Q, rows, three);
  return {
    // SH: the shapes; SB: each band's share of each sum; SW: the sums a sample ago, and whether there were any
    arrays: [[`${p}SH`, 'float', `${N}*GM*GM`], [`${p}SB`, 'float', `KIT_NB*${N}u`], [`${p}SW`, 'float', `${N + 1}`]],
    addr: `case 37: return ${p}AT(${p}SH); case 38: return ${p}AT(${p}SW);`,
    reset: `for (ix i = 0; i < ${N + 1}u; i++) ${p}SW[i] = 0;`,
    start: `
  float SW[${N + 1}]; for (int i = 0; i < ${N + 1}; i++) SW[i] = ${p}SW[i];`,
    pre: `
    if (s % Q.K == 0u && ${Q} > 0) {   /* the smooth part of the bending, and where it is heading (src/engine/shell.js) */
      const float *Au = A + U;
      for (unsigned b = bA; b < bZ; b++) for (ix a = 0; a < ${N}u; a += 3u) {
        const float ${[0, 1, 2].map((n) => `*q${n} = ${p}SH + (a + ${n}u)*NN`).join(', ')}; float z0 = 0, z1 = 0, z2 = 0;
        ${rows(`${p}BAND[b]`, `${p}BAND[b + 1u]`, `const float w = Au[k]; ${three((n) => `z${n} += q${n}[k]*w;`)}`)}
        ${three((n) => `${p}SB[b*${N}u + a + ${n}u] = z${n};`)}
      }
      SYNC();
      float now[${N}], go[${N}];
      for (ix a = 0; a < ${N}u; a++) { float z = 0; for (unsigned b = 0; b < KIT_NB; b++) z += ${p}SB[b*${N}u + a]; if (a < 3u) z *= 1 - Q.kr; now[a] = z; go[a] = SW[${N}] > 0 ? (z - SW[a])/(float)Q.K : 0; SW[a] = z; }
      SW[${N}] = 1;
      ${rows('jA', 'jZ', 'C_wh[k] = 0; C_dw[k] = 0;')}
      for (ix a = 0; a < ${N}u; a += 3u) {
        const float ${[0, 1, 2].map((n) => `*q${n} = ${p}SH + (a + ${n}u)*NN, n${n} = now[a + ${n}u], g${n} = go[a + ${n}u]`).join(', ')};
        ${rows('jA', 'jZ', `C_wh[k] += ${[0, 1, 2].map((n) => `n${n}*q${n}[k]`).join(' + ')}; C_dw[k] += ${[0, 1, 2].map((n) => `g${n}*q${n}[k]`).join(' + ')};`)}
      }
    }`,
    store: `for (int i = 0; i < ${N + 1}; i++) ${p}SW[i] = SW[i];`,
  };
}

/** The same for two plates side by side (spec.plate: src/instruments/hihat.js), each with its own smooth part. */
function cShellPair(spec, p, N, Q, rows, three) {
  // the rows j0 .. j1 of both plates at once, in whole vectors that stay within each: cell k and the one facing it, k + H. The
  // shapes are the same on both, so one reading of them serves two (read once for each plate, they overflowed the cache)
  const half = (j0, j1, body) => `for (ix j = ${j0}; j < ${j1}; j++) { ix lo = ${p}LO[j], hi = ${p}HI[j]; if (hi <= lo) continue; hi -= H; KIT_PAD(lo, hi, H); KIT_ROW for (ix i = lo; i < hi; i++) { const ix k = j*G + i; ${body} } }`;
  const kr = spec.params.includes('kr') ? 'if (a < 3u) z *= 1 - Q.kr;' : '';
  return {
    arrays: [[`${p}SH`, 'float', `${N}*GM*GM`], [`${p}SB`, 'float', `KIT_NB*${2 * N}u`], [`${p}SW`, 'float', `${2 * N + 1}`]],
    addr: `case 37: return ${p}AT(${p}SH); case 38: return ${p}AT(${p}SW);`,
    reset: `for (ix i = 0; i < ${2 * N + 1}u; i++) ${p}SW[i] = 0;`,
    start: `
  float SW[${2 * N + 1}]; for (int i = 0; i < ${2 * N + 1}; i++) SW[i] = ${p}SW[i];`,
    pre: `
    if (s % Q.K == 0u && ${Q} > 0) {   /* the smooth part of each plate's bending, and where it is heading (src/engine/shell.js) */
      const float *Au = A + U; const ix H = G/2u;
      for (unsigned b = bA; b < bZ; b++) for (ix a = 0; a < ${N}u; a += 3u) {
        const float ${[0, 1, 2].map((n) => `*q${n} = ${p}SH + (a + ${n}u)*NN`).join(', ')}; float z0 = 0, z1 = 0, z2 = 0, y0 = 0, y1 = 0, y2 = 0;
        ${half(`${p}BAND[b]`, `${p}BAND[b + 1u]`, `const float x = Au[k], y = Au[k + H]; ${three((n) => `z${n} += q${n}[k]*x; y${n} += q${n}[k]*y;`)}`)}
        ${three((n) => `${p}SB[b*${2 * N}u + a + ${n}u] = z${n}; ${p}SB[b*${2 * N}u + ${N}u + a + ${n}u] = y${n};`)}
      }
      SYNC();
      float now[${2 * N}], go[${2 * N}];
      for (ix w = 0; w < 2u; w++) for (ix a = 0; a < ${N}u; a++) { const ix n = w*${N}u + a; float z = 0; for (unsigned b = 0; b < KIT_NB; b++) z += ${p}SB[b*${2 * N}u + n]; ${kr} now[n] = z; go[n] = SW[${2 * N}] > 0 ? (z - SW[n])/(float)Q.K : 0; SW[n] = z; }
      SW[${2 * N}] = 1;
      ${rows('jA', 'jZ', 'C_wh[k] = 0; C_dw[k] = 0;')}
      for (ix a = 0; a < ${N}u; a += 3u) {
        const float ${[0, 1, 2].map((n) => `*q${n} = ${p}SH + (a + ${n}u)*NN, ${[['n', 'now', 0], ['g', 'go', 0], ['m', 'now', N], ['h', 'go', N]].map(([v, of, at]) => `${v}${n} = ${of}[a + ${at + n}u]`).join(', ')}`).join(', ')};
        ${half('jA', 'jZ', [['wh', 'k', 'n'], ['dw', 'k', 'g'], ['wh', 'k + H', 'm'], ['dw', 'k + H', 'h']].map(([c, at, v]) => `C_${c}[${at}] += ${[0, 1, 2].map((n) => `${v}${n}*q${n}[k]`).join(' + ')};`).join(' '))}
      }
    }`,
    store: `for (int i = 0; i < ${2 * N + 1}; i++) ${p}SW[i] = SW[i];`,
  };
}

/**
 * The WGSL pieces (src/engine/wgsl.js genWGSLCoupled), the same physics by another method: the C reads the shapes from a
 * table, three at a time in whole vectors; on a GPU, reading that table took longer than the plate itself, so the
 * shapes are worked out as they are needed (powers of x + i y). test/runtime/gpu.test.js compares the two
 * ('cymbal-shell' and, for two plates, 'hihat-shell'). Each thread sums its own cells' share of
 * u z^n; SHELL_SHAPES threads turn the sums into each shape's strength with the shapes' inverse products (they are not
 * quite orthogonal on a grid: runtime/src/shell.cpp shellInverse, in psi at `inverse`); and every thread adds the shapes
 * up in its cells by Horner's rule. What they grow by is from the sample before, which wh and dw still tell. was: where in
 * SK it says whether there was one.
 */
export function wgslShell(spec, { was, inverse, subgroups, reduce, perSlot, NSG }) {
  if (!spec.shell) return null;
  const N = SHELL_SHAPES, TOP = (N - 1) / 2, Q = `Q.${spec.shell}`;
  const each = (f) => perSlot(f, ' ');
  const all = (f) => Array.from({ length: N }, (_, j) => f(j)).join(' ');
  const sums = subgroups ? `
      let sg = li / sgs; let nsg = WG / sgs;
      { let t = subgroupAdd(sc); if (sgi == 0u) { red[sg] = t; } }
      for (var n = 1u; n <= ${TOP}u; n += 2u) {   // two powers' sums at a time
        var four = vec4f(0.0);
        ${each((m) => `{ let a = zr${m} * zx${m} - zi${m} * zy${m}; let b = zr${m} * zy${m} + zi${m} * zx${m}; zr${m} = a * zx${m} - b * zy${m}; zi${m} = a * zy${m} + b * zx${m}; four += vec4f(a, b, zr${m}, zi${m}) * zu${m}; }`)}
        let t = subgroupAdd(four);
        if (sgi == 0u) { red[(2u * n - 1u) * ${NSG}u + sg] = t.x; red[2u * n * ${NSG}u + sg] = t.y; red[(2u * n + 1u) * ${NSG}u + sg] = t.z; red[(2u * n + 2u) * ${NSG}u + sg] = t.w; }
      }
      workgroupBarrier();
      if (li < ${N}u) { var t = 0.0; for (var q = 0u; q < nsg; q++) { t += red[li * ${NSG}u + q]; } smooth_now[li] = t; }
      workgroupBarrier();
      if (li < ${N}u) {   // (words asked for together: one at a time, a thread waits for each)
        ${all((j) => `let p${j} = psi[${inverse} + li * ${N}u + ${j}u];`)}
        now = ${Array.from({ length: N }, (_, j) => `smooth_now[${j}u] * p${j}`).join(' + ')};
      }
      workgroupBarrier();` : `
      var sv: array<f32, ${N}>; var sw: array<f32, ${N}>; sv[0] = sc;
      for (var n = 1u; n <= ${TOP}u; n++) {
        sc = 0.0; ss = 0.0;
        ${each((m) => `{ let t = zr${m} * zx${m} - zi${m} * zy${m}; zi${m} = zr${m} * zy${m} + zi${m} * zx${m}; zr${m} = t; sc += t * zu${m}; ss += zi${m} * zu${m}; }`)}
        sv[2u * n - 1u] = sc; sv[2u * n] = ss;
      }
      ${reduce(N, 'sv', 'sw')}
      if (li < ${N}u) { for (var j = 0u; j < ${N}u; j++) { now += sw[j] * psi[${inverse} + li * ${N}u + j]; } }`;
  return {
    decl: `var<workgroup> smooth_now: array<f32, ${N}>;   // each smooth shape's strength
var<workgroup> smooth_was: array<f32, 1>;       // 1: there was a sample before`,
    // each sample's first step, before the cells
    pre: `
    if (s % Q.K == 0u && ${Q} > 0.0) {
      var sc = 0.0; var ss = 0.0; var now = 0.0;
      ${each((m) => `let zx${m} = (f32(k${m} % G) + 0.5 - 0.5 * f32(G)) / (${SHELL_UNIT} * f32(G)); let zy${m} = (f32(k${m} / G) + 0.5 - 0.5 * f32(G)) / (${SHELL_UNIT} * f32(G)); var zr${m} = 1.0; var zi${m} = 0.0; let zu${m} = A[k${m}]; sc += zu${m};`)}${sums}
      if (li < ${N}u) { smooth_now[li] = select(now, now * (1.0 - Q.kr), li < 3u); }
      if (li == 0u) { smooth_was[0] = SK[${was}u]; SK[${was}u] = 1.0; }
      workgroupBarrier();
      let grow = smooth_was[0] / f32(Q.K);
      ${each((m) => `var hr${m} = 0.0; var hi${m} = 0.0;`)}
      for (var n = ${TOP}u; n > 0u; n--) {
        let ar = smooth_now[2u * n - 1u]; let ai = -smooth_now[2u * n];
        ${each((m) => `{ let x = zx${m}; let y = zy${m}; hr${m} += ar; hi${m} += ai; let t = hr${m} * x - hi${m} * y; hi${m} = hr${m} * y + hi${m} * x; hr${m} = t; }`)}
      }
      ${each((m) => `{ let w = hr${m} + smooth_now[0]; c_dw${m} = (w - (c_wh${m} - f32(Q.K) * c_dw${m})) * grow; c_wh${m} = w; }`)}
      workgroupBarrier();
    }`,
  };
}

/**
 * The same for two plates in one kernel (wgsl-split.js), side by side: where a pair of cells is, is the same on both, so
 * the powers are worked out once. each: a slot's code, once per slot; the top cell's names end in t, the bottom one's in b.
 * scratch: workgroup memory for the sums, 2 SHELL_SHAPES PAIR_NSG words.
 */
export const wgslShellPair = {
  decl: `var<workgroup> smooth_now: array<f32, ${2 * SHELL_SHAPES}>;   // each smooth shape's strength, the top plate's first
var<workgroup> smooth_was: array<f32, 1>;       // 1: there was a sample before`,
  pre(spec, { was, inverse, subgroups, reduce, each, scratch }) {
    const N = SHELL_SHAPES, TOP = (N - 1) / 2, W = scratch, all = (g) => Array.from({ length: N }, (_, j) => g(j));
    const next = (m) => `let a = zr${m} * zx${m} - zi${m} * zy${m}; let b = zr${m} * zy${m} + zi${m} * zx${m}; zr${m} = a * zx${m} - b * zy${m}; zi${m} = a * zy${m} + b * zx${m}; let q = vec4f(a, b, zr${m}, zi${m}); up += q * zu${m}.x; low += q * zu${m}.y;`;
    const keep = (at, v) => `${W}[(${at}) * ${PAIR_NSG}u + sg] = ${v};`;
    const sums = subgroups ? `
      let sg = li / sgs; let nsg = WG / sgs;
      { let t = subgroupAdd(first); if (sgi == 0u) { ${keep('0u', 't.x')} ${keep(`${N}u`, 't.y')} } }
      for (var n = 1u; n <= ${TOP}u; n += 2u) {   // two powers' sums at a time, for both plates
        var up = vec4f(0.0); var low = vec4f(0.0);
        ${each((m) => `{ ${next(m)} }`, ' ')}
        let t = subgroupAdd(up); let v = subgroupAdd(low); let j = 2u * n - 1u;
        if (sgi == 0u) { ${['x', 'y', 'z', 'w'].map((c, i) => `${keep(`j + ${i}u`, `t.${c}`)} ${keep(`j + ${N + i}u`, `v.${c}`)}`).join(' ')} }
      }
      workgroupBarrier();
      if (li < ${2 * N}u) { var t = 0.0; for (var q = 0u; q < nsg; q++) { t += ${W}[li * ${PAIR_NSG}u + q]; } smooth_now[li] = t; }` : `
      var sv: array<f32, ${2 * N}>; var sw: array<f32, ${2 * N}>; sv[0] = first.x; sv[${N}] = first.y;
      for (var n = 1u; n <= ${TOP}u; n += 2u) {
        var up = vec4f(0.0); var low = vec4f(0.0);
        ${each((m) => `{ ${next(m)} }`, ' ')}
        let j = 2u * n - 1u;
        ${['x', 'y', 'z', 'w'].map((c, i) => `sv[j + ${i}u] = up.${c}; sv[j + ${N + i}u] = low.${c};`).join(' ')}
      }
      ${reduce(2 * N, 'sv', 'sw')}
      if (li < ${2 * N}u) { smooth_now[li] = sw[li]; }`;
    return `
    if (s % Q.K == 0u && Q.${spec.shell} > 0.0) {
      var first = vec2f(0.0); var now = 0.0;
      ${each((m) => `let zx${m} = (f32(k${m}t % G) + 0.5 - 0.5 * f32(G)) / (${SHELL_UNIT} * f32(G)); let zy${m} = (f32(k${m}t / G) + 0.5 - 0.5 * f32(ROWS)) / (${SHELL_UNIT} * f32(G)); var zr${m} = 1.0; var zi${m} = 0.0; let zu${m} = vec2f(A[k${m}t], A[k${m}b]); first += zu${m};`, ' ')}${sums}
      workgroupBarrier();
      if (li < ${2 * N}u) {   // (words asked for together: one at a time, a thread waits for each)
        let i = li % ${N}u; let o = li - i;
        ${all((j) => `let p${j} = psi[${inverse} + i * ${N}u + ${j}u];`).join(' ')}
        now = ${all((j) => `smooth_now[o + ${j}u] * p${j}`).join(' + ')};
      }
      workgroupBarrier();
      if (li < ${2 * N}u) { smooth_now[li] = now; }
      if (li == 0u) { smooth_was[0] = SK[${was}u]; SK[${was}u] = 1.0; }
      workgroupBarrier();
      let grow = smooth_was[0] / f32(Q.K);
      ${each((m) => `var hr${m} = vec2f(0.0); var hi${m} = vec2f(0.0);`, ' ')}
      for (var n = ${TOP}u; n > 0u; n--) {
        let ar = vec2f(smooth_now[2u * n - 1u], smooth_now[2u * n + ${N - 1}u]); let ai = -vec2f(smooth_now[2u * n], smooth_now[2u * n + ${N}u]);
        ${each((m) => `{ let x = zx${m}; let y = zy${m}; hr${m} += ar; hi${m} += ai; let t = hr${m} * x - hi${m} * y; hi${m} = hr${m} * y + hi${m} * x; hr${m} = t; }`, ' ')}
      }
      ${each((m) => `{ let w = hr${m} + vec2f(smooth_now[0], smooth_now[${N}u]); ${['t', 'b'].map((c, i) => `c_dw${m}${c} = (w.${'xy'[i]} - (c_wh${m}${c} - f32(Q.K) * c_dw${m}${c})) * grow; c_wh${m}${c} = w.${'xy'[i]};`).join(' ')} }`, ' ')}
      workgroupBarrier();
    }`;
  },
};
