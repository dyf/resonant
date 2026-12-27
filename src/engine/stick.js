/**
 * A drumstick, and a microphone out in the air, for instruments with `stick` (the cymbal).
 *
 * The stick is a hickory 5A held loosely: a tip of some mass that lands at a speed and presses the plate through a
 * spring that stiffens as it squashes (force = k d^1.5, two rounded bodies touching), plus the stick's own bending
 * shapes, which take most of its weight off the tip and ring on after it. The contact is solved with the plate, step by
 * step: a harder stroke touches for less time, and the plate may throw the stick off or meet it again.
 *
 * The microphone hears what a bare disc sends through the air. Where the waves are shorter than the plate: every cell
 * after the sound's travel time from it, and the same sound a second time, upside down, from round the rim (the plate's
 * other face pushes the air the other way). Where they are longer, and the two faces' sounds all but cancel: the exact
 * solution, from how much of a few smooth shapes is in the plate's motion. earTable (runtime/src/ears.cpp) makes both.
 *
 * Two thin plates face to face (spec.plate) are heard as two motions. What they share, their mean, sounds as one bare disc's.
 * Half their difference pushes the air out on both sides alike, so nothing cancels round the rim: each cell sounds as in an
 * endless wall, together with the air blown out of the slit between them (src/engine/air.js), a ring of small sources at
 * the rim. Both are heard straight, with no filter (pairTable). The top plate's own speed is over its rod's: actV.
 *
 * spec.stick may give a hand of its own ({ hand }).
 */

// the stick's bending shapes, free at both ends (a 406 mm hickory stick, 14.4 mm thick, tapering to a 6.5 mm neck and
// a 9.5 mm bead; thin-beam elements, test/reference/stick.py): frequency; its share of the tip's motion for a push there.
// What each sends to the microphone, every length of the stick a small dipole heard after its own travel time:
// stickSound (runtime/src/ears.cpp)
export const STICK = {
  hz: [364.3, 943.7, 1705.0, 2653.0, 3895.8, 5423.1, 7178.5, 9173.4, 11453.2, 14008.0, 16800.4],
  tip: [8.337, 14.066, 20.994, 19.834, 15.432, 13.896, 13.584, 12.577, 11.428, 11.041, 11.043],
  rigid: 5.2078,      // the stick's weight over what the tip feels of it when it moves as a whole
  hand: 0.2345,       // s: the hand stops its bending (60 dB)
  wood: 0.01636,      // and the wood itself, of each cycle
  contact: 0.02,      // s after landing that it may touch
};
const M = STICK.hz.length;
export const STICK_WORDS = 2 + 2 * M;    // per hit: the tip's place and speed, each shape's
export const STICK_BOX = 8;              // the most cells a stick's tip reaches either way
export const EAR_RING = 1024;            // samples of sound on its way to the microphone (speeds per 48 kHz sample, whatever the step)
export const EAR_DIRECTIONS = 12, EAR_BLOCK = 2;   // of the sound from round the rim: ways it goes, and cells a side it is taken from
export const STICK_TAPS = 256;           // samples of the stick's sound, at most (runtime/include/resonant/ears.hpp)
// the sticks, what each shape's speeds are heard over (so a stick that stops to strike again makes no click), the place in
// the ring, the microphone's filter (4), and whether it has heard a sample yet
export const STICK_KEPT = 4 * STICK_WORDS + M + 6;
// the microphone's low half (runtime/include/resonant/ears.hpp: the same numbers there)
export const EAR_SHAPES = 16, EAR_LATE = 512, EAR_CROSS = 5;
const EAR_Q = Math.SQRT2;
/** The parameters an instrument with a stick must have: see cStick, and earTable for eh, er and es. */
export const STICK_PARAMS = ['stm', 'stk', 'stv', 'eh', 'er', 'es'];
const handOf = (spec) => spec.stick.hand ?? STICK.hand;
const num = (v) => `${v}${/[.e]/.test(`${v}`) ? '' : '.'}f`, list = (a) => a.map(num).join(', ');

/** The C pieces (src/engine/c.js genC). */
export function cStick(spec, p) {
  if (!spec.stick) return null;
  const missing = STICK_PARAMS.filter((n) => !spec.params.includes(n));
  if (missing.length) throw new Error(`${spec.id}: a stick needs the parameters ${missing.join(', ')}`);
  const two = !!spec.plate, E = two ? 'EG' : 'G', EE = two ? '(EG*EG)' : 'NN';   // the ears' own grid: one plate's
  // the blocks' speeds, of this part's rows
  const blocks = `for (ix j = rA; j < rZ; j++) { const float *r0 = ${p}EV + 2u*j*${E}, *r1 = r0 + ${E}; float *o = ${p}EV + ${EE} + j*half2;
        KIT_ROW for (ix i = 0; i < half2; i++) o[i] = r0[2u*i] + r0[2u*i + 1u] + r1[2u*i] + r1[2u*i + 1u]; }`;
  // what leaves the plate now is laid into the ring at the times it arrives, each part its own delays
  const arrive = (t, v, ring) => `for (unsigned g = ${v}A; g < ${v}Z; g++) {
        /* four sums side by side: one alone would wait for each addition before the next */
        float a = 0, b = 0, c = 0, d = 0; unsigned e = ${p}${t}[g]; const unsigned z = ${p}${t}[g + 1u];
        for (; e + 4u <= z; e += 4u) { a += ${p}EW[e]*${p}EV[${p}EC[e]]; b += ${p}EW[e + 1u]*${p}EV[${p}EC[e + 1u]]; c += ${p}EW[e + 2u]*${p}EV[${p}EC[e + 2u]]; d += ${p}EW[e + 3u]*${p}EV[${p}EC[e + 3u]]; }
        for (; e < z; e++) a += ${p}EW[e]*${p}EV[${p}EC[e]];
        a += b + c + d;
        ${p}${ring}[(at0 + oi + g) & ${EAR_RING - 1}u] += a;
      }`;
  const paths = `${arrive('ES', 'g', 'EO')}${two ? `
      /* the plates' difference, and the rim's air */
      ${arrive('E2', 'h', 'EL')}` : ''}
      SYNC();   /* part 0 adds to the ring and reads it */`;
  return {
    // SK: the sticks of the four hits, then the stick's sound a sample ago, and where in the ring the next sample is;
    // ES, EC, EW: for each delay, which entries of EV (cells, then blocks) arrive, and how strongly (earTable)
    // LS, LT, LN: the lows' smooth shapes over the blocks, their sound by sample, how many samples; LO_: that sound on its way
    // HS, HN: what each of the stick's shapes sends, by sample, and how many samples
    arrays: [[`${p}SK`, 'float', `${STICK_KEPT}`], [`${p}EO`, 'float', `${EAR_RING}`], [`${p}EV`, 'float', 'GM*GM*5/4'],
      [`${p}ES`, 'unsigned', `${EAR_RING + 1}`], [`${p}LS`, 'float', `${EAR_SHAPES}*GM*GM/4`], [`${p}LT`, 'float', `${EAR_LATE * EAR_SHAPES}`], [`${p}LN`, 'unsigned', '1'], [`${p}EL`, 'float', `${EAR_RING}`], [`${p}HS`, 'float', `${STICK_TAPS * M}`], [`${p}HN`, 'unsigned', '1'], ...(two ? [[`${p}E2`, 'unsigned', `${EAR_RING + 1}`]] : []), [`${p}EC`, 'unsigned', `GM*GM*${2 + EAR_DIRECTIONS / EAR_BLOCK ** 2}`], [`${p}EW`, 'float', `GM*GM*${2 + EAR_DIRECTIONS / EAR_BLOCK ** 2}`]],
    addr: `case 32: return ${p}AT(${p}SK); case 33: return ${p}AT(${p}ES); case 34: return ${p}AT(${p}EC); case 35: return ${p}AT(${p}EW); case 36: return ${p}AT(${p}EO); case 40: return ${p}AT(${p}LS); case 41: return ${p}AT(${p}LT); case 42: return ${p}AT(${p}LN); case 43: return ${p}AT(${p}EL); case 44: return ${p}AT(${p}HS); case 45: return ${p}AT(${p}HN);${two ? ` case 46: return ${p}AT(${p}E2);` : ''}`,
    reset: `for (ix i = 0; i < ${STICK_KEPT}u; i++) ${p}SK[i] = 0; for (ix i = 0; i < ${EAR_RING}u; i++) ${p}EO[i] = ${p}EL[i] = 0;`,
    // once a batch: the shapes per step, and the tip's weight on the cells round it (every part its own copy: the same)
    start: `
  static const float stHz[${M}] = {${list(STICK.hz)}}, stTip[${M}] = {${list(STICK.tip)}};
  float SK[${STICK_KEPT}], sw[${M}], sl[${M}], sg[${M}], tw[4][${(2 * STICK_BOX + 1) ** 2}], ts[4] = {0, 0, 0, 0};
  for (int i = 0; i < ${STICK_KEPT}; i++) SK[i] = ${p}SK[i];
  for (int m = 0; m < ${M}; m++) {
    const float hw = sinf(3.14159265f*stHz[m]*Q.ah); sw[m] = 4*hw*hw;
    /* e^-x by its series: x is small, and the kernels' expf is 1e-4 off there, which every step would add up */
    const float x = 2*Q.ah*(${6.9 / handOf(spec)}f + ${Math.PI * STICK.wood}f*stHz[m]); sl[m] = 1 - x*(1 - x*(.5f - x*.16666667f)); sg[m] = stTip[m]/(Q.stm*${STICK.rigid}f);
  }
  ix ti[4], tj[4], tb[4];   /* the tip's square of cells: where it starts, and how far it goes each way (four widths) */
  for (int h = 0; h < 4; h++) {
    const ix bw = (ix)fminf(4*Q.hit[h*4 + 2] + 1, ${STICK_BOX}.f), n = 2u*bw + 1u;
    /* the square stays on the grid */
    const float lo = (float)(unsigned)bw + 1, hx = fminf(fmaxf(Q.hit[h*4], lo), (float)(unsigned)G - lo - 1), hy = fminf(fmaxf(Q.hit[h*4 + 1], lo), (float)(unsigned)G - lo - 1);
    tb[h] = n; ti[h] = (ix)hx - bw; tj[h] = (ix)hy - bw;
    if (Q.ht[h*4] + Q.ht[h*4 + 1] <= 0) continue;
    for (ix j = 0; j < n; j++) for (ix i = 0; i < n; i++) {
      const float dx = (float)(int)(ti[h] + i) + .5f - Q.hit[h*4], dy = (float)(int)(tj[h] + j) + .5f - Q.hit[h*4 + 1], w = Q.hit[h*4 + 2];
      const float g = ${p}M[(tj[h] + j)*G + ti[h] + i]*expf(-(dx*dx + dy*dy)/(2*w*w)); tw[h][j*n + i] = g; ts[h] += g;
    }
  }
  const float stIn = ${STICK.contact}f/Q.ah;   /* steps it may touch for */
  const float eg = sinf(${EAR_CROSS / 2}f/Q.er)/cosf(${EAR_CROSS / 2}f/Q.er);   /* the paths' high-pass */${two ? `
  const ix EG = G/2u;` : ''}
  /* the delays whose sums this part takes: about as many entries to each part */
  unsigned gA = 0, gZ = 0${two ? ', hA = 0, hZ = 0' : ''};
  { ${[['ES', 'g'], ...(two ? [['E2', 'h']] : [])].map(([t, v]) => `const ix ${v}0 = ${p}${t}[0], ${v}n = ${p}${t}[${EAR_RING}] - ${v}0;
    while (${v}A < ${EAR_RING}u && ${p}${t}[${v}A] < ${v}0 + ${v}n*tid_/nt_) ${v}A++;
    ${v}Z = ${v}A; while (${v}Z < ${EAR_RING}u && ${p}${t}[${v}Z] < ${v}0 + ${v}n*(tid_ + 1u)/nt_) ${v}Z++;`).join('\n    ')} }
  const unsigned at0 = (unsigned)SK[${4 * STICK_WORDS + M}];   /* the ring's place at the batch's start */`,
    // each step: the force of each stick, from the plate as it is now (before this step's cells)
    force: `
    for (int h = 0; h < 4; h++) {
      const float ph = fs - Q.ht[h*4]; hf[h] = 0;
      if (!(ph >= 0 && ph < Q.ht[h*4 + 1]) || ts[h] <= 0) continue;
      float *k = SK + h*${STICK_WORDS}, *mq = k + 2, *mv = k + ${2 + M}, f = 0;
      if (ph < 1) {   /* (a stick still ringing here stops: heard as if it kept its speed, or it would click) */
        for (int m = 0; m < ${M}; m++) SK[${4 * STICK_WORDS} + m] += mv[m]/(48000.f*Q.ah);
        for (int i = 0; i < ${STICK_WORDS}; i++) k[i] = 0; k[1] = Q.hit[h*4 + 3]*Q.stv; }
      if (ph < stIn) {
        const float *Au = A + cu*NN; const ix n = tb[h]; float d = 0;
        for (ix j = 0; j < n; j++) for (ix i = 0; i < n; i++) d += tw[h][j*n + i]*Au[(tj[h] + j)*G + ti[h] + i];
        d /= ts[h]; if (ph < 1) k[0] = -d;   /* it lands where it meets the plate, however far that has swung */
        d += k[0]; for (int m = 0; m < ${M}; m++) d += mq[m];
        if (d > 0) f = Q.stk*d*sqrtf(d);
        k[1] -= f/Q.stm; k[0] += k[1];
      }
      for (int m = 0; m < ${M}; m++) { mv[m] = (mv[m] - sw[m]*mq[m] - f*sg[m])*sl[m]; mq[m] += mv[m]; }
      if (f > 0) { hf[h] = f/ts[h]; hitOn = 1; }
    }`,
    // the first step of each sample: how fast every cell moves (each part a slice). All of it before any part's sweep,
    // which writes over the step before
    speeds: two ? `
    if (s % Q.K == 0u) {
      const float per = 1/(48000.f*Q.ah);
      /* one plate's grid: the mean of the facing cells, (its blocks), half their difference, and the air blown out at the rim */
      const ix half2 = EG/2u, rA = half2*tid_/nt_, rZ = half2*(tid_ + 1u)/nt_;   /* rows in twos: a block's */
      for (ix j = 2u*rA; j < 2u*rZ; j++) {
        const ix at = (j + EG/2u)*G; const float *a1 = A + U + at, *a0 = A + V + at, *b1 = a1 + EG, *b0 = a0 + EG, *mk = ${p}M + at, *bl = ${p}BL + at;
        float *mean = ${p}EV + j*EG, *half = mean + EG*EG*5u/4u, *blow = half + EG*EG;
        KIT_ROW for (ix i = 0; i < EG; i++) { const float x = a1[i] - a0[i] + actV*mk[i], y = b1[i] - b0[i]; mean[i] = .5f*(x + y)*per; half[i] = .5f*(x - y)*per; blow[i] = bl[i]*per; }
      }
      ${blocks}
      SYNC();
      ${paths}
    }` : `
    if (s % Q.K == 0u) {
      const float *Au = A + U, *Av = A + V, per = 1/(48000.f*Q.ah);
      const ix half2 = G/2u, rA = half2*tid_/nt_, rZ = half2*(tid_ + 1u)/nt_;   /* rows in twos: a block's */
      for (ix j = 2u*rA; j < 2u*rZ; j++) KIT_ROW for (ix k = j*G; k < (j + 1u)*G; k++) ${p}EV[k] = (Au[k] - Av[k])*per;   /* (0 outside the plate) */
      ${blocks}
      SYNC();
      ${paths}
    }`,
    // then (part 0) the rest of the sound: the lows, the filter, the stick
    hear: `
      if (s % Q.K == 0u) {
        const ix half = ${E}/2u;
        const unsigned at = (at0 + oi) & ${EAR_RING - 1}u;
        /* the lows: how much of each smooth shape is moving, and its sound laid out over the samples to come */
        const ix hh = half*half; float mv_[${EAR_SHAPES}];
        for (ix a = 0; a < ${EAR_SHAPES}u; a += 4u) {
          const float *o = ${p}EV + ${EE}, *q0 = ${p}LS + a*hh, *q1 = q0 + hh, *q2 = q1 + hh, *q3 = q2 + hh; float z0 = 0, z1 = 0, z2 = 0, z3 = 0;
          KIT_ROW for (ix i = 0; i < hh; i++) { z0 += q0[i]*o[i]; z1 += q1[i]*o[i]; z2 += q2[i]*o[i]; z3 += q3[i]*o[i]; }
          mv_[a] = z0; mv_[a + 1u] = z1; mv_[a + 2u] = z2; mv_[a + 3u] = z3;
        }
        for (unsigned t = 0; t < ${p}LN[0]; t++) { const float *q = ${p}LT + (ix)t*${EAR_SHAPES}u; float z = 0; KIT_ROW for (ix a = 0; a < ${EAR_SHAPES}u; a++) z += q[a]*mv_[a]; ${p}EL[(at + t) & ${EAR_RING - 1}u] += z; }
        /* and the paths' share, above them: Butterworth's second order twice (ears.hpp) */
        float hs = ${p}EO[at];
        { float *w = SK + ${4 * STICK_WORDS + M + 1}; const float g = eg;
          for (int i = 0; i < 4; i += 2) { const float hp = (hs - (${EAR_Q}f + g)*w[i] - w[i + 1])/(1 + g*(g + ${EAR_Q}f)), bp = g*hp + w[i], lp = g*bp + w[i + 1]; w[i] = g*hp + bp; w[i + 1] = g*bp + lp; hs = hp; }
          for (int i = 0; i < 4; i++) if (fabsf(w[i]) < 1e-25f) w[i] = 0; }
        /* the stick's: its shapes' speeds, laid out like the lows (it hears a change: from silence, none yet) */
        float mt[${M}]; for (int m = 0; m < ${M}; m++) { float z = 0; for (int h = 0; h < 4; h++) z += SK[h*${STICK_WORDS} + ${2 + M} + m]; mt[m] = z/(48000.f*Q.ah); }
        if (SK[${4 * STICK_WORDS + M + 5}] == 0) { SK[${4 * STICK_WORDS + M + 5}] = 1; for (int m = 0; m < ${M}; m++) SK[${4 * STICK_WORDS} + m] = -mt[m]; }
        for (int m = 0; m < ${M}; m++) mt[m] += SK[${4 * STICK_WORDS} + m];
        for (int m = 0; m < ${M}; m++) if (mt[m] != 0) { const float *q = ${p}HS + (ix)m*${STICK_TAPS}u, z = mt[m]; const ix n = ${p}HN[0], a = ${EAR_RING}u - at < n ? ${EAR_RING}u - at : n; float *o = ${p}EL + at;
          KIT_ROW for (ix t = 0; t < a; t++) o[t] += q[t]*z;
          o = ${p}EL; q += a; KIT_ROW for (ix t = 0; t < n - a; t++) o[t] += q[t]*z; }
        ${p}TAPE[oi] = hs + ${p}EL[at];   /* speeds, per 48 kHz sample */
        ${p}EO[at] = ${p}EL[at] = 0; SK[${4 * STICK_WORDS + M}] = (float)((at + 1u) & ${EAR_RING - 1}u);
      }`,
    store: `for (int i = 0; i < ${STICK_KEPT}; i++) ${p}SK[i] = SK[i];`,
  };
}

/**
 * The WGSL pieces (src/engine/wgsl.js genWGSLCoupled), the same physics. One thread works out the sticks and shares
 * their forces (a copy of the stick's tables in every thread took the registers the plate needs: 16 ms for what takes
 * 7). The microphone reads back instead of forward: each sample's cell speeds (and the blocks')
 * go into a row of a ring in storage, and the threads share out the table's entries, each from the row as old as its
 * delay. In the voice's regions: the sticks' words after the coupling's (st, 3 NN + STICK_AT), the ring in cp, the
 * table after the cells' list (ix: how many, then delay << 20 | source) and after the mask (psi: how strongly). The lows:
 * how much of each smooth shape is in every four samples goes into a second ring, behind the first; the shapes and their
 * sounds (runtime/src/ears.cpp late4) are in psi behind the table (EAR_SHAPE_AT, EAR_LATE_AT), and how many samples they last in ix behind it.
 */
export const EAR_BATCH = 128;   // (so a sound may take GPU_RING - EAR_BATCH samples, 8 ms, longer than the first)
export const GPU_RING = 512, LOW_RING = 1024, STICK_AT = 8;
// the sticks' words, then: what their speeds are heard over, the rings' row, how many rows are filled, the microphone's filter (4),
// and whether a curved plate had a sample before this one (src/engine/shell.js)
export const SHELL_WAS = 4 * STICK_WORDS + M + 6, STICK_STATE = SHELL_WAS + 1;
// the lows end by 4 kHz: they are worked out for LOW_EVERY samples together (their sum)
const LOW_EVERY = 4, LOW_FOURS = LOW_RING / LOW_EVERY, LOW_AT = `${GPU_RING}u * HW`;
// a cell of a plate, the most entries the table has (runtime/src/gpu.cpp): two and a block's from every direction; and, of two
// plates, two for what their difference sends and the rim's
const earEntries = (spec) => (spec.plate ? 8 : 5);
const EAR_SHAPE_AT = 'EAR_AT', EAR_LATE_AT = `EAR_AT + ${EAR_SHAPES / 4}u*EN`;
const STICK_SOUND_AT = `${EAR_LATE_AT} + ${EAR_LATE * EAR_SHAPES}u`;   // (stickSound's, shape by shape)
export const SHELL_INVERSE = `${STICK_SOUND_AT} + ${STICK_TAPS * M}u`;
// the stick's shapes' speeds, sample by sample, in a third ring behind the lows' and their blocks' sums
const STICK_ROWS = 512, STICK_RING_AT = `${LOW_AT} + ${LOW_FOURS * EAR_SHAPES + 0}u + ${EAR_BATCH / LOW_EVERY + 1}u * (EN / 4u)`;
export function wgslStick(spec) {
  if (!spec.stick) return null;
  const LOT = 8, lot = (f) => Array.from({ length: LOT }, (_, i) => f(i)).join('\n        ');
  const two = !!spec.plate, EAR_ENTRIES = earEntries(spec);
  const W = 2 * STICK_BOX + 1, arr = (a) => `array<f32, ${a.length}>(${a.map((v) => (/[.e]/.test(`${v}`) ? `${v}` : `${v}.0`)).join(', ')})`, S = 4 * STICK_WORDS;
  return {
    decl: `const ST_HZ = ${arr(STICK.hz)}; const ST_TIP = ${arr(STICK.tip)};
const EN: u32 = ${two ? 'G * G' : 'NN'};   // one plate's grid
const EAR_AT: u32 = NN + ${EAR_ENTRIES}u * EN;   // the smooth shapes, behind the mask and the table
const HW: u32 = EN + EN / 4u${two ? ' + 2u * EN' : ''};   // a row of the ring: the cells, then the blocks${two ? "; the plates' difference and the rim's air" : ''}
var<workgroup> SK: array<f32, ${STICK_STATE}>;   // the sticks, thread 0's own (as the next three)
var<workgroup> sh: array<f32, ${3 * M}>;         // each shape's stiffness, decay and push, per step
var<workgroup> tw: array<f32, ${8 * W}>;         // the tip's weight, by column and by row
var<workgroup> ti: array<f32, 16>;               // its square of cells (where, how many), and the weights' sum
var<workgroup> hfw: array<f32, 4>;               // the forces, for every thread
var<workgroup> path: array<f32, ${EAR_BATCH}>;     // what comes by the paths, by sample`,
    start: `
  if (li == 0u) {
    for (var i = 0u; i < ${STICK_STATE}u; i++) { SK[i] = st[3u*NN + ${STICK_AT}u + i]; }
    for (var m = 0u; m < ${M}u; m++) {
      let hw = sin_acc(3.14159265 * ST_HZ[m] * Q.ah);
      let x = 2.0 * Q.ah * (${6.9 / handOf(spec)} + ${Math.PI * STICK.wood} * ST_HZ[m]);
      sh[3u*m] = 4.0 * hw * hw; sh[3u*m + 1u] = 1.0 - x * (1.0 - x * (0.5 - x * 0.16666667)); sh[3u*m + 2u] = ST_TIP[m] / (Q.stm * ${STICK.rigid});
    }
    for (var h = 0u; h < 4u; h++) {
      ti[4u*h + 3u] = 0.0; let w = Q.hit[h].z;
      if (Q.ht[h].x + Q.ht[h].y <= 0.0) { continue; }${two ? '   // (the sticks land on the top plate)' : ''}
      let hit = Q.hit[h].xy${two ? ' - vec2f(0.0, f32(J0))' : ''};
      let bw = u32(min(4.0 * w + 1.0, ${STICK_BOX}.0)); let lo = f32(bw) + 1.0;
      let c = clamp(hit, vec2f(lo), vec2f(f32(G) - lo - 1.0)); let o = vec2u(c) - bw; let n = 2u * bw + 1u;
      for (var i = 0u; i < n; i++) {
        let d = vec2f(o + i) + 0.5 - hit;
        tw[h*${2 * W}u + i] = exp_acc(-d.x * d.x / (2.0 * w * w)); tw[h*${2 * W}u + ${W}u + i] = exp_acc(-d.y * d.y / (2.0 * w * w));
      }
      var sum = 0.0;
      for (var j = 0u; j < n; j++) { for (var i = 0u; i < n; i++) { sum += inside((o.y + j) * G + o.x + i) * tw[h*${2 * W}u + i] * tw[h*${2 * W}u + ${W}u + j]; } }
      ti[4u*h] = f32(o.x); ti[4u*h + 1u] = f32(o.y); ti[4u*h + 2u] = f32(n); ti[4u*h + 3u] = sum;
    }
  }
  let stIn = ${STICK.contact} / Q.ah;   // steps it may touch for
  let ears = ix[NI]; let taps = ix[NI + 1u + ${EAR_ENTRIES}u*EN]; let sticky = ix[NI + 2u + ${EAR_ENTRIES}u*EN];${two ? ` let pairs = ix[NI + 3u + ${EAR_ENTRIES}u*EN];` : ''} let eg = sin_acc(${EAR_CROSS / 2} / Q.er) / sqrt(1.0 - sin_acc(${EAR_CROSS / 2} / Q.er) * sin_acc(${EAR_CROSS / 2} / Q.er));
  let samples = Q.steps / Q.K; let row0 = u32(st[3u*NN + ${STICK_AT + S + M}u]); let filled = u32(st[3u*NN + ${STICK_AT + S + M + 1}u]);`,
    force: `
    var hf0 = 0.0; var hf1 = 0.0; var hf2 = 0.0; var hf3 = 0.0;
    if (li == 0u) {
      for (var h = 0u; h < 4u; h++) {
        let ph = fs - Q.ht[h].x; hfw[h] = 0.0;
        if (!(ph >= 0.0 && ph < Q.ht[h].y) || ti[4u*h + 3u] <= 0.0) { continue; }
        let k = h * ${STICK_WORDS}u; var f = 0.0;
        if (ph < 1.0) { for (var m = 0u; m < ${M}u; m++) { SK[${S}u + m] += SK[k + ${2 + M}u + m] / (48000.0 * Q.ah); } for (var i = 0u; i < ${STICK_WORDS}u; i++) { SK[k + i] = 0.0; } SK[k + 1u] = Q.hit[h].w * Q.stv; }
        if (ph < stIn) {
          var d = 0.0; let b = vec3u(vec3f(ti[4u*h], ti[4u*h + 1u], ti[4u*h + 2u]));
          for (var j = 0u; j < b.z; j++) { var r = 0.0; for (var i = 0u; i < b.z; i++) { r += tw[h*${2 * W}u + i] * A[(b.y + j) * G + b.x + i]; } d += tw[h*${2 * W}u + ${W}u + j] * r; }
          d /= ti[4u*h + 3u]; if (ph < 1.0) { SK[k] = -d; }
          d += SK[k]; for (var m = 0u; m < ${M}u; m++) { d += SK[k + 2u + m]; }
          if (d > 0.0) { f = Q.stk * d * sqrt(d); }
          SK[k + 1u] -= f / Q.stm; SK[k] += SK[k + 1u];
        }
        for (var m = 0u; m < ${M}u; m++) { let v = k + ${2 + M}u + m; SK[v] = (SK[v] - sh[3u*m] * SK[k + 2u + m] - f * sh[3u*m + 2u]) * sh[3u*m + 1u]; SK[k + 2u + m] += SK[v]; }
        hfw[h] = f / ti[4u*h + 3u];
      }
    }
    // only while a stick may touch do the threads wait for it (the condition the same in all of them)
    var touching = false; for (var h = 0u; h < 4u; h++) { let ph = fs - Q.ht[h].x; touching = touching || (ph >= 0.0 && ph < min(Q.ht[h].y, stIn)); }
    if (touching) {
      workgroupBarrier();
      hf0 = hfw[0]; hf1 = hfw[1]; hf2 = hfw[2]; hf3 = hfw[3]; hitOn = hf0 > 0.0 || hf1 > 0.0 || hf2 > 0.0 || hf3 > 0.0;
      workgroupBarrier();
    }`,
    // each sample's first step, before the cells; speeds: every thread's own cells' into the ring's row. What reaches the
    // microphone is summed later, EAR_BATCH samples together: summed at each sample, the threads' waiting for each other
    // took longer than the sums
    hear: (speeds) => `
    if (s % Q.K == 0u) {
      let row = (row0 + oi) & ${GPU_RING - 1}u;
      ${speeds}
      if (li == 0u) {
        for (var m = 0u; m < ${M}u; m++) {
          var z = 0.0; for (var h = 0u; h < 4u; h++) { z += SK[h * ${STICK_WORDS}u + ${2 + M}u + m]; }
          z /= 48000.0 * Q.ah; if (oi == 0u && filled == 0u) { SK[${S}u + m] = -z; }   // (it hears a change: from silence, none yet)
          cp[${STICK_RING_AT} + ((row0 + oi) & ${STICK_ROWS - 1}u) * ${M}u + m] = z + SK[${S}u + m];
        }
      }
      if (oi % ${EAR_BATCH}u == ${EAR_BATCH - 1}u || oi + 1u == samples) {
        let base = oi - oi % ${EAR_BATCH}u; let many = oi + 1u - base;
        storageBarrier(); workgroupBarrier();
        for (var w = li; w < many * (EN / 4u); w += WG) {
          let b = w % (EN / 4u); let at = ((row0 + base + w / (EN / 4u)) & ${GPU_RING - 1}u) * HW; let q = at + 2u * (b / (G / 2u)) * G + 2u * (b % (G / 2u));
          cp[at + EN + b] = cp[q] + cp[q + 1u] + cp[q + G] + cp[q + G + 1u];
        }
        storageBarrier(); workgroupBarrier();
        // how much of each smooth shape is in the fours that end in this batch (their blocks' sums first): a thread sums a whole one
        let four = row0 + base + 3u - ((row0 + base) & 3u); let fours = select(0u, (row0 + base + many + 3u - four) / ${LOW_EVERY}u, row0 + base + many > four);
        for (var w = li; w < fours * (EN / 4u); w += WG) {
          let end = four + ${LOW_EVERY}u * (w / (EN / 4u)) + ${GPU_RING}u; let b = EN + w % (EN / 4u); let have = filled + end - row0 - ${GPU_RING}u;
          let x0 = cp[(end & ${GPU_RING - 1}u) * HW + b]; let x1 = cp[((end - 1u) & ${GPU_RING - 1}u) * HW + b]; let x2 = cp[((end - 2u) & ${GPU_RING - 1}u) * HW + b]; let x3 = cp[((end - 3u) & ${GPU_RING - 1}u) * HW + b];
          cp[${LOW_AT} + ${LOW_FOURS * EAR_SHAPES}u + w] = x0 + select(0.0, x1, have >= 1u) + select(0.0, x2, have >= 2u) + select(0.0, x3, have >= 3u);
        }
        storageBarrier(); workgroupBarrier();
        for (var w = li; w < fours * ${EAR_SHAPES}u; w += WG) {
          let at = ${LOW_AT} + ${LOW_FOURS * EAR_SHAPES}u + w / ${EAR_SHAPES}u * (EN / 4u); let q = ${EAR_SHAPE_AT} + (w % ${EAR_SHAPES}u) * (EN / 4u); var z = 0.0;
          for (var i = 0u; i < EN / 4u; i += ${LOT}u) {
            ${lot((i) => `let i${i} = min(i + ${i}u, EN / 4u - 1u); let p${i} = psi[q + i${i}]; let x${i} = cp[at + i${i}];`)}
            ${lot((i) => `z += select(0.0, p${i} * x${i}, i + ${i}u < EN / 4u);`)}
          }
          cp[${LOW_AT} + ((four / ${LOW_EVERY}u + w / ${EAR_SHAPES}u) & ${LOW_FOURS - 1}u) * ${EAR_SHAPES}u + w % ${EAR_SHAPES}u] = z;
        }
        // ${LOT} samples at a time, each by an eighth of the threads; a thread asks for ${LOT} entries' words together, then their
        // sounds (one at a time, it waits for each)
        ${[['0u', 'ears', 'path'], ...(two ? [['ears', 'pairs', 'P']] : [])].map(([from, to, into]) => `for (var first = base; first <= oi; first += ${LOT}u) {
          let n = first + li % ${LOT}u; var z = 0.0;
          if (n <= oi) {
            let to = row0 + n + ${GPU_RING}u; let old = min(filled + n, ${GPU_RING - EAR_BATCH}u);
            for (var e = ${from} + li / ${LOT}u; e < ${to}; e += WG) {
              ${lot((i) => `let e${i} = min(e + ${i}u * (WG / ${LOT}u), ${to} - 1u); let w${i} = ix[NI + 1u + e${i}]; let p${i} = psi[NN + e${i}];`)}
              ${lot((i) => `let x${i} = cp[((to - (w${i} >> 20u)) & ${GPU_RING - 1}u) * HW + (w${i} & 0xfffffu)];`)}
              ${lot((i) => `z += select(0.0, p${i} * x${i}, e + ${i}u * (WG / ${LOT}u) < ${to} && (w${i} >> 20u) <= old);`)}
            }
          }
          red[li] = z;
          workgroupBarrier();
          if (li < ${LOT}u && n <= oi) { var t = 0.0; for (var q = li; q < WG; q += ${LOT}u) { t += red[q]; } ${into}[n - base] = t; }
          workgroupBarrier();
        }`).join('\n        ')}
        storageBarrier(); workgroupBarrier();
        // the lows: each sample's by WG / ${EAR_BATCH} threads
        let n = li % ${EAR_BATCH}u; var z = 0.0;
        if (n < many) {
          let to = row0 + base + n + ${LOW_RING}u; let ago = (to + 1u) & 3u; let last_ = min(taps, filled + base + n + 1u);   // the last four ended this long ago
          for (var e = li / ${EAR_BATCH}u * ${LOT}u; ago + e / ${EAR_SHAPES}u * ${LOW_EVERY}u < last_; e += WG / ${EAR_BATCH}u * ${LOT}u) {
            let t = ago + e / ${EAR_SHAPES}u * ${LOW_EVERY}u; let q = ${LOW_AT} + (((to - t) / ${LOW_EVERY}u) & ${LOW_FOURS - 1}u) * ${EAR_SHAPES}u + e % ${EAR_SHAPES}u; let r = ${EAR_LATE_AT} + t * ${EAR_SHAPES}u + e % ${EAR_SHAPES}u;
            ${lot((i) => `let p${i} = psi[r + ${i}u]; let x${i} = cp[q + ${i}u];`)}
            z += ${Array.from({ length: LOT }, (_, i) => `p${i} * x${i}`).join(' + ')};
          }
        }
        // the stick's, shared out the same way
        if (n < many) {
          let to = row0 + base + n + ${STICK_ROWS}u; let last_ = min(sticky, filled + base + n + 1u) * ${M}u;
          for (var e = li / ${EAR_BATCH}u * ${LOT}u; e < last_; e += WG / ${EAR_BATCH}u * ${LOT}u) {
            ${lot((i) => `let e${i} = min(e + ${i}u, last_ - 1u); let t${i} = e${i} / ${M}u; let m${i} = e${i} % ${M}u; let p${i} = psi[${STICK_SOUND_AT} + m${i} * ${STICK_TAPS}u + t${i}]; let x${i} = cp[${STICK_RING_AT} + ((to - t${i}) & ${STICK_ROWS - 1}u) * ${M}u + m${i}];`)}
            ${lot((i) => `z += select(0.0, p${i} * x${i}, e + ${i}u < last_);`)}
          }
        }
        red[li] = z;
        workgroupBarrier();
        // and the paths' share, above them: Butterworth's second order twice, sample after sample
        if (li == 0u) {
          let g = eg; let d = 1.0 / (1.0 + g * (g + ${EAR_Q}));
          for (var i = 0u; i < many; i++) {
            var x = path[i];
            for (var w = ${S + M + 2}u; w < ${S + M + 6}u; w += 2u) { let a = SK[w]; let b = SK[w + 1u]; let hp = (x - (${EAR_Q} + g) * a - b) * d; let bp = g * hp + a; let lp = g * bp + b; SK[w] = g * hp + bp; SK[w + 1u] = g * bp + lp; x = hp; }
            for (var q = i; q < WG; q += ${EAR_BATCH}u) { x += red[q]; }
            tape[base + i] = x${two ? ' + P[i]' : ''};
          }
          for (var w = ${S + M + 2}u; w < ${S + M + 6}u; w++) { if (abs(SK[w]) < 1e-25) { SK[w] = 0.0; } }
        }
        storageBarrier(); workgroupBarrier();
      }
    }`,
    store: `SK[${S + M}] = f32((row0 + samples) & ${LOW_RING - 1}u); SK[${S + M + 1}] = f32(min(filled + samples, ${LOW_RING - EAR_BATCH}u)); for (var i = 0u; i < ${STICK_STATE}u; i++) { st[3u*NN + ${STICK_AT}u + i] = SK[i]; }`,
    /** genRetimeWGSL: the speeds, per step, in steps of another length */
    retime: `if (n == 0u) { let o = 3u*NN + ${STICK_AT}u; for (var h = 0u; h < 4u; h++) { st[o + h*${STICK_WORDS}u + 1u] /= ratio; for (var m = 0u; m < ${M}u; m++) { st[o + h*${STICK_WORDS}u + ${2 + M}u + m] /= ratio; } } }`,
  };
}
