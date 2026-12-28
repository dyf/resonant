import { compileInstrument, emit } from '../lang/lang.js';
import { layout } from './params.js';
import { contactSolve, shutShare } from './contact.js';
import { ASSEMBLY_C, emitC } from '../parts/assembly.js';
import { emitProgramC } from '../parts/program.js';
import { PIANO } from '../piano/step.js';
import { DRUM2, SNARE2 } from '../parts/drum2.js';
import { BASS, GUITAR } from '../parts/strings.js';
import { cCoupling } from './coupling.js';
import { cStick } from './stick.js';
import { cShell } from './shell.js';
import { cAir } from './air.js';

/**
 * CPU backend: C compiled to WebAssembly at build time. The grid size is a
 * runtime value (up to GMAX). Rows are swept over each row's inside span with
 * a 0/1 mask so the compiler can vectorise; a separate loop runs while a hit
 * or the finger is active. Semantics match the WGSL backend exactly.
 *
 * An instrument's state is a struct (p_S): the host allocates one per voice (p_size() bytes, 64-byte aligned) and
 * calls p_init on it, so one module (or one native process) holds any number of voices. Every function takes it
 * first: p_init, p_setG, p_addr(S, slot), p_cur, p_reset, p_run, p_runPart, and p_vkInit with a plate coupling; p_size
 * and p_gmax take nothing. addr slots: 0 params, 1 state, 2 energy, 4 tape, 5 mask, 6 row starts, 7 row ends, 10+
 * fields, 20+ carries, 31 the coupling's.
 *
 * A batch can run as several parts at once (p_runPart(S, tid, nt, sync, ctx), docs/native.md step 12): reset cuts the
 * inside rows into KIT_NB bands, part tid of nt takes whole bands, and sync(ctx) is a barrier between the phases that
 * read other bands' cells. Every sum across cells (the coupling's) is kept per band and added up in band order, so
 * the bits are the same for any nt; p_run is p_runPart with nt = 1.
 *
 * Inside, the struct's members go by their old names (p_A, p_M, ...): the working functions (run, reset, vkInit:
 * see kernel) take the arrays as restrict parameters of an inner function, so the compiler knows them apart as it
 * did static arrays (restrict on local pointers it mostly ignores: those kernels ran ~20% slower); the grid size is
 * a value there (G), and the parameters a local copy (Q). As fast as the static arrays the state used to be, in
 * WebAssembly, measured alternately (within the few percent the order of measuring makes).
 */
const GLOW = 8;   // steps between updates of the glow

export const C_PRELUDE = `
#if defined(_WIN32) && !defined(__wasm__)
#define EXPORT __declspec(dllexport)   /* a Windows DLL exports only what it is told to */
#else
#define EXPORT __attribute__((visibility("default")))
#endif
#if !defined(__wasm__)
/* Native only: flush subnormal floats to zero in the calling thread (WebAssembly can't, so the kernels also flush
   by hand; on a CPU they are ~100x slower). Each thread that runs the kernels calls this once. */
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
EXPORT void kit_ftz(void) { _mm_setcsr(_mm_getcsr() | 0x8040); }   /* FTZ and DAZ */
#elif defined(__aarch64__)
EXPORT void kit_ftz(void) { unsigned long r; __asm__ volatile("mrs %0, fpcr" : "=r"(r)); r |= 1ul << 24; __asm__ volatile("msr fpcr, %0" : : "r"(r)); }
#else
EXPORT void kit_ftz(void) {}
#endif
#endif
#define UNUSED __attribute__((unused))
typedef __SIZE_TYPE__ ix;   /* a grid index: pointer-wide, so a 64-bit vectoriser need not prove 32-bit sums never wrap */
#define KIT_ALIGN __attribute__((aligned(64)))   /* a state array starts on a cache line (and an AVX-512 vector) */
/* added to each grid array's length (5 cache lines): the arrays, 64 KB each, would otherwise all start at the same place
   in the cache's sets, and a sweep reads the same cell of some twenty of them at once: more than a set holds */
#define KIT_STAGGER 80u
#define KIT_NB 12u   /* a grid's bands of rows (runPart): parts take whole bands; 12 splits evenly 1, 2, 3, 4 and 6 ways */
/* A row's inside span [lo, hi) grown to whole vectors of KIT_VW cells, within its row (of g cells): the vectorised
   loop then has no scalar remainder, where short rows (a 36-cell cymbal's 23, a 40-cell hi-hat's 15) spent most of
   their time. The cells added are outside the plate (mask 0, displacement 0): every row loop masks what it writes, so
   they stay 0 and add nothing to a sum. A span that cannot grow (wider than the row) is left as it is. */
#if defined(__wasm__)
#define KIT_VW 4u   /* 128-bit SIMD */
#else
#define KIT_VW 8u   /* AVX2 */
#endif
/* before a padded row's loop: one vector a round, not clang's 4 (a 24-cell row never reached its 32-cell rounds and
   ran in the leftover loops: the hi-hat's kernel 6% faster, the cymbal's 3%, the drum's and snare's as before).
   assume_safety, natively: no cell of a row's loop reads what another cell of it writes (the displacements now and
   next are two halves of one array, A, which restrict cannot tell apart), so clang need not check for overlap before
   each short row: the hi-hat's kernel another 4 to 8% faster, the same bits. (In WebAssembly it would vectorise
   other loops than before, and so round the cymbals' sums otherwise.) */
#if defined(__wasm__)
#define KIT_ROW _Pragma("clang loop interleave_count(1)")
#else
#define KIT_ROW _Pragma("clang loop vectorize(assume_safety) interleave_count(1)")
#endif
#define KIT_PAD(lo, hi, g) do { const ix L_ = ((hi) - (lo) + KIT_VW - 1u) & ~(ix)(KIT_VW - 1u); \\
  if ((hi) > (lo) && L_ <= (g)) { if ((lo) + L_ <= (g)) (hi) = (lo) + L_; else { (hi) = (g); (lo) = (g) - L_; } } } while (0)
static inline UNUSED float fabsf(float x) { return __builtin_fabsf(x); }
static inline UNUSED float fmaxf(float a, float b) { return a > b ? a : b; }
static inline UNUSED float fminf(float a, float b) { return a < b ? a : b; }
static inline UNUSED float sqrtf(float x) { return __builtin_sqrtf(x); }
/* exp(x) = 2^(x log2 e): integer part via the exponent bits, polynomial for the fraction (rel. error < 2e-7) */
static inline UNUSED float expf(float x) {
  if (x < -80.f) return 0.f; if (x > 80.f) x = 80.f;
  float t = x * 1.44269504f, fi = __builtin_floorf(t), f = t - fi;
  float p = 1.f + f*(0.6931472f + f*(0.2402265f + f*(0.0555041f + f*(0.0096181f + f*0.0013334f))));
  union { float f; int i; } u; u.i = ((int)fi + 127) << 23; return p * u.f;
}
/* sin: reduce to [-pi/2, pi/2], odd polynomial (abs. error < 1e-6) */
static inline UNUSED float sinf(float x) {
  x -= __builtin_rintf(x * 0.159154943f) * 6.28318531f;
  if (x > 1.57079633f) x = 3.14159265f - x; else if (x < -1.57079633f) x = -3.14159265f - x;
  float x2 = x*x;
  return x*(1.f - x2*(0.16666667f - x2*(0.0083333310f - x2*(0.00019840874f - x2*2.7525562e-6f))));
}
static inline UNUSED float cosf(float x) { return sinf(x + 1.57079633f); }
static inline UNUSED float hsh(unsigned x) {
  unsigned h = x*747796405u + 2891336453u; h = ((h >> ((h >> 28u) + 4u)) ^ h)*277803737u; h = (h >> 22u) ^ h;
  return (float)h/4294967295.0f*2.0f - 1.0f;
}
`;

export function genC(spec, cfg) {
  const prog = compileInstrument(spec), p = `${spec.id}_`, lay = layout(spec);
  // the parameters as packParams writes them: padded to 16 bytes (as the GPU's uniform block is), so a struct
  // member after them is never written over
  const pad = lay.size / 4 - 32 - lay.names.length;
  const qFields = lay.names.map((n, i) => `${i < 4 ? 'unsigned' : 'float'} ${n};`).join(' ') + (pad > 0 ? ` float pad_[${pad}];` : '');
  const helpers = prog.helpers.map((h) =>
    `static inline float ${p}${h.name}(${h.args.map((a) => `float ${a}`).join(', ')}) {\n${emit(h.ast, 'c', { indent: '  ' })}\n}`).join('\n');
  const update = emit(prog.update, 'c', { helperPrefix: p, indent: '          ', ramps: spec.ramps });
  const cc = cCoupling(spec, p), CT = spec.contact, st = cStick(spec, p), sh = cShell(spec, p), air = cAir(spec, p);
  // the state's arrays, [name, element type, length]; declared after the #defines below, so A, Q, F_x, C_x are
  // the prefixed names everywhere
  const arrays = [['A', 'float', '2*GM*GM'], [`${p}E`, 'float', 'GM*GM'], [`${p}M`, 'float', 'GM*GM'], [`${p}TAPE`, 'float', '8192'],
    [`${p}LO`, 'unsigned', 'GM'], [`${p}HI`, 'unsigned', 'GM'],
    ...spec.fields.map((f) => [`F_${f}`, 'float', 'GM*GM']), ...spec.carries.map((c) => [`C_${c}`, 'float', 'GM*GM']),
    ...(CT ? [[`${p}PAIRS`, 'unsigned', 'GM*GM/2']] : []), ...(cc ? cc.arrays : []), ...(st ? st.arrays : []), ...(sh ? sh.arrays : []), ...(air ? air.arrays : []),
    // the finger's weight per cell, made once a batch (run): scratch, but the voice's own, as voices of one instrument
    // (the crash and the ride) run on several threads at once
    [`${p}FG`, 'float', 'GM*GM'],
    // the rows in KIT_NB bands (reset), and each band's share of every sum a step takes across cells (runPart)
    [`${p}BAND`, 'unsigned', '16'], [`${p}PART`, 'float', `KIT_NB*${cc ? cc.PW : 1}u`],
    // (with the contact) where each band's facing pairs start in PAIRS
    ...(CT ? [[`${p}PBAND`, 'unsigned', '16']] : [])];
  /* an exported function p_name(S, ...extra) whose body runs in p_name_, with the struct's arrays as restrict
     parameters by their old names, and the parameters as a local copy Q */
  const kernel = (name, ret, body, extra = { params: '', args: '' }) => `
static __attribute__((noinline)) ${ret} ${p}${name}_(${p}S *S_, const ix Gv_, ${arrays.map(([n, t]) => `${t} *restrict ${n}`).join(', ')}${extra.params}) {
  const ${p}Params Q = S_->Q; (void)Q; ${arrays.map(([n]) => `(void)${n};`).join(' ')}
  ${body}
}
EXPORT ${ret} ${p}${name}(void *s_${extra.params}) { ${p}S *S_ = s_; ${ret === 'void' ? '' : 'return '}${p}${name}_(S_, S_->G_, ${arrays.map(([n]) => `S_->${n}`).join(', ')}${extra.args}); }`;

  // The finger's weight per cell is the same at every step of a batch (where it is and how wide), so the kernels
  // make it once a batch (FG) rather than an expf per cell per step, and sweep a held finger without a per-cell
  // branch, as the plain sweep (a held drum on a CPU thread 1.3x real time in the page, then 12x; natively 7x, 19x)
  const fingerTable = true;
  const fingerAt = fingerTable ? `const float fg = ${p}FG[k];`
    : 'float dx = qx - Q.fx, dy = qy - Q.fy; float fg = expf(-(dx*dx + dy*dy)/(2*Q.frad*Q.frad));';
  // touched: 'hit' (a stroke landing, maybe the finger too), 'finger' (the finger alone), or none
  // this part's bands; with the coupling, each band keeps its own sums (bandStart, bandEnd)
  const sweep = (touched) => `
      for (unsigned b = bA; b < bZ; b++) {${cc ? `
        ${cc.bandStart}` : ''}
      for (ix j = ${p}BAND[b]; j < ${p}BAND[b + 1u]; j++) {
        ix lo = ${p}LO[j], hi = ${p}HI[j]; KIT_PAD(lo, hi, G);
        KIT_ROW for (ix i = lo; i < hi; i++) {
          const ix k = j*G + i;
          float hitF = 0, fingerDamp = 0, fingerForce = 0;
          ${touched === 'hit' ? `{
            const float qx = (float)i + .5f, qy = (float)j + .5f;
            if (fingerOn) { ${fingerAt} fingerDamp = Q.fdamp*fg; fingerForce = fF*fg; }
            if (hitOn) for (int h = 0; h < 4; h++) if (hf[h] != 0) { float dx = qx - Q.hit[h*4], dy = qy - Q.hit[h*4 + 1], w = Q.hit[h*4 + 2]; hitF += hf[h]*expf(-(dx*dx + dy*dy)/(2*w*w)); }
          }` : touched === 'finger' ? `{ const float fg = ${p}FG[k]; fingerDamp = Q.fdamp*fg; fingerForce = fF*fg; }` : ''}
          float un = 0, ud = 1; const float pv = A[V + k], airP = ${air ? `${p}AF[k]` : '0'}; (void)ud; (void)pv; (void)airP;
${update}
          un *= ${p}M[k];
          ${cc ? cc.sweep : ''}
          A[V + k] = un;
        }
      }${cc ? `
        ${cc.bandEnd}` : ''}
      }`;

  return `
/* ===== ${spec.name} ===== */
#define GM ${cfg.GMAX}u
#define G Gv_   /* in a kernel, the grid size as a value (a parameter) */
#define NN (Gv_*Gv_)
#define Q ${p}Q
#define A ${p}A
${spec.fields.map((f) => `#define F_${f} ${p}F_${f}`).join('\n')}
${spec.carries.map((c) => `#define C_${c} ${p}C_${c}`).join('\n')}
typedef struct { float hit[16]; float ht[16]; ${qFields} } ${p}Params;
typedef struct {
  ${p}Params Q; unsigned G_, cu_, NPAIRS_;   /* NPAIRS: how many PAIRS, the top cells facing an inside bottom cell (built by reset) */
  ${arrays.map(([n, t, len]) => `${t} ${n}[${len}${/GM\*GM/.test(len) ? ' + KIT_STAGGER' : ''}] KIT_ALIGN;`).join('\n  ')}
} ${p}S;
#define ${p}G (S_->G_)
#define ${p}cu (S_->cu_)
#define ${p}NPAIRS (S_->NPAIRS_)
#define ${p}AT(n) (S_->n)
${helpers}
${cc ? cc.fns(kernel) : ''}
${CT ? `${contactSolve('c', CT).replace(/float contactF\(/g, `float ${p}contactF(const ${p}Params *Qp, `).replace(/\bQ\./g, 'Qp->')}
#define contactF(...) ${p}contactF(&Q, __VA_ARGS__)` : ''}

EXPORT unsigned ${p}size(void) { return sizeof(${p}S); }
EXPORT void ${p}init(void *s_) {
  ${p}S *S_ = s_;
  for (ix i = 0; i < sizeof(${p}Params) / 4; i++) ((unsigned *)&${p}AT(Q))[i] = 0;
  ${p}G = ${cfg.G}u; ${p}cu = 0; ${p}NPAIRS = 0;
  ${cc ? cc.init : ''}
}
EXPORT void ${p}setG(void *s_, unsigned g) { ${p}S *S_ = s_; ${p}G = g; }
EXPORT unsigned ${p}gmax(void) { return GM; }
EXPORT void *${p}addr(void *s_, int w) {
  ${p}S *S_ = s_;
  switch (w) {
    case 0: return &${p}AT(Q); case 1: return ${p}AT(A); case 2: return ${p}AT(${p}E); case 4: return ${p}AT(${p}TAPE);
    case 5: return ${p}AT(${p}M); case 6: return ${p}AT(${p}LO); case 7: return ${p}AT(${p}HI);
    ${spec.fields.map((f, i) => `case ${10 + i}: return ${p}AT(F_${f});`).join(' ')}
    ${spec.carries.map((c, i) => `case ${20 + i}: return ${p}AT(C_${c});`).join(' ')}
    ${cc ? cc.addr : ''}${st ? st.addr : ''}${sh ? sh.addr : ''}
  }
  return 0;
}
EXPORT unsigned ${p}cur(void *s_) { ${p}S *S_ = s_; return ${p}cu; }
${kernel('reset', 'void', `
  for (ix i = 0; i < 2*NN; i++) A[i] = 0;
  for (ix i = 0; i < NN; i++) ${p}E[i] = 0;
  ${spec.carries.map((c) => `for (ix i = 0; i < NN; i++) C_${c}[i] = 0;`).join('\n  ')}
  ${p}cu = 0;
  ${cc ? cc.reset : ''}${st ? st.reset : ''}${sh ? sh.reset : ''}${air ? air.reset : ''}${CT ? `
  ${p}NPAIRS = 0;   /* fields and mask are loaded before every reset (CpuCore.setup) */
  for (ix j = 2; j < G - 2; j++) for (ix i = ${p}LO[j]; i < ${p}HI[j]; i++) {
    const ix k = j*G + i;
    if (F_${CT.field}[k] < ${CT.within ? `${CT.within.toFixed(6)}f` : '1e8f'} && ${p}M[k] != 0 && ${p}M[k + G/2u] != 0) ${p}PAIRS[${p}NPAIRS++] = k;
  }` : ''}
  { /* the inside rows in KIT_NB bands of about as many inside cells each (from the row spans: loaded before every
       reset). runPart's parts take whole bands, and every sum across cells goes by band, so the sums never depend on
       how many parts ran */
    ix total = 0, cum = 0, j = 2;
    for (ix r = 2; r + 2 < G; r++) total += ${p}HI[r] > ${p}LO[r] ? ${p}HI[r] - ${p}LO[r] : 0;
    ${p}BAND[0] = 2u;
    for (unsigned b = 1; b < KIT_NB; b++) {
      const ix want = total*b/KIT_NB;
      while (j + 2 < G && cum + (${p}HI[j] > ${p}LO[j] ? ${p}HI[j] - ${p}LO[j] : 0) <= want) { cum += ${p}HI[j] > ${p}LO[j] ? ${p}HI[j] - ${p}LO[j] : 0; j++; }
      ${p}BAND[b] = (unsigned)j;
    }
    ${p}BAND[KIT_NB] = G > 4u ? (unsigned)(G - 2u) : 2u;
  }${CT ? `
  { /* each band's facing pairs (the pairs go row by row, and a pair is in one row: the cymbals side by side) */
    unsigned n = 0;
    for (unsigned b = 0; b <= KIT_NB; b++) {
      while (n < ${p}NPAIRS && ${p}PAIRS[n] / G < ${p}BAND[b]) n++;
      ${p}PBAND[b] = n;
    }
  }` : ''}`)}
/* One batch as part tid of nt (docs/native.md, step 12): this part simulates its bands of rows, and sync(ctx) waits
   for every part (a barrier) where a phase reads what other bands wrote. Any nt gives the same bits. The arrays stay
   restrict: between barriers each part writes only its own bands' cells (and its own bands' sums). */
${kernel('runPart', 'unsigned', `
  #define SYNC() do { if (nt_ > 1u) sync_(ctx_); } while (0)
  const unsigned bA = tid_*KIT_NB/nt_, bZ = (tid_ + 1u)*KIT_NB/nt_;   /* this part's bands */
  const ix jA = ${p}BAND[bA], jZ = ${p}BAND[bZ];
  unsigned cu = ${p}cu, oi = 0;${st ? '' : ' float acc = 0;'}   /* (cu and the coupling's words kept here: part 0 stores them at the end) */${cc ? `
  ${cc.local}` : ''}${st ? st.start : ''}${sh ? sh.start : ''}${air ? air.start : ''}
  const int fingerOn = Q.fdamp > 0 || Q.pl0 != 0 || Q.pl1 != 0 || Q.rb0 != 0 || Q.rb1 != 0;
  float edecG = 1; for (int g = 0; g < ${GLOW}; g++) edecG *= Q.edec;   /* the glow's decay over GLOW steps */
${fingerTable ? `  /* the finger's weight per cell (where it is and how wide hold for the batch), over the sweep's padded spans */
  if (fingerOn)
    for (ix j = jA; j < jZ; j++) { ix lo = ${p}LO[j], hi = ${p}HI[j]; KIT_PAD(lo, hi, G); KIT_ROW for (ix i = lo; i < hi; i++) {
      const float qx = (float)i + .5f, qy = (float)j + .5f, dx = qx - Q.fx, dy = qy - Q.fy;
      ${p}FG[j*G + i] = expf(-(dx*dx + dy*dy)/(2*Q.frad*Q.frad));
    } }
` : ''}  for (unsigned s = 0; s < Q.steps; s++) {
    const float fs = (float)s; int hitOn = 0; float hf[4];
${st ? st.force : `    for (int h = 0; h < 4; h++) {
      float ph = (fs - Q.ht[h*4]) / fmaxf(Q.ht[h*4 + 1], 1.0f); hf[h] = 0;
      if (ph >= 0 && ph < 1) { float q = sinf(3.14159265f*ph); hf[h] = Q.hit[h*4 + 3]*q*q; hitOn = 1; }
    }`}
    const float fr = fs / (float)Q.steps;
    const float at = fs*Q.ah, aA = Q.az0 - Q.aT, aB = Q.av0 + Q.aw*aA, ae = expf(-Q.aw*at);
    const float actZ = Q.aT + (aA + aB*at)*ae, actA = ae*(Q.aw*Q.aw*(aA + aB*at) - 2.0f*Q.aw*aB)*Q.ah*Q.ah;
    const float actV = ae*(aB - Q.aw*(aA + aB*at))*Q.ah;   /* the actuator's step */
    (void)actZ; (void)actA; (void)actV;
    float fF = 0;
    if (fingerOn) fF = Q.pl0 + (Q.pl1 - Q.pl0)*fr + (Q.rb0 + (Q.rb1 - Q.rb0)*fr)*hsh(Q.seed + s);
    const ix U = cu*NN, V = (1u - cu)*NN;
    const int last = (s % Q.K) == Q.K - 1u;${cc ? cc.pre : ''}
    ${sh ? sh.pre : ''}${st ? `${st.speeds}
    if (tid_ == 0u) {${st.hear}
    }` : `if (tid_ == 0u) { /* mic: 5-point average of the current displacement, averaged over the K steps of one sample */
      /* kept off the grid's edge rows: its neighbours must be in the grid (a fresh excitation puts the mic at 0) */
      const ix k = Q.mk < G + 1u ? G + 1u : Q.mk > NN - G - 2u ? NN - G - 2u : Q.mk;
      acc += A[U + k] + .5f*(A[U + k - 1u] + A[U + k + 1u] + A[U + k - G] + A[U + k + G]);
      if (last) { ${p}TAPE[oi] = acc / (3.0f*(float)Q.K); acc = 0; }
    }`}${air ? air.pre : ''}
    if (${fingerTable ? 'hitOn' : 'fingerOn || hitOn'}) {${sweep('hit')}${fingerTable ? `
    } else if (fingerOn) {${sweep('finger')}` : ''}
    } else {${sweep(null)}
    }${CT ? `
    { /* contact: press the facing cells apart (see contactF). A pair is two cells of one row, so this part's bands'
         pairs are its own cells, swept just now: no barrier. Each band's sums its own. */
      const ix OFF = G / 2u;
      const float u = 1.0f / (1.0f + Q.s0);   /* both cymbals' force factor, as the GPU's split kernel (the finger's damping left out) */
      ${CT.shutBy ? `/* shut: held stiffer, no film, no rubbing (contact.js) */
      const float shut = ${shutShare('c', CT)}, loose = 1.0f - shut;
      const float ck = Q.${CT.K}*(1.0f + ${(CT.shutK - 1).toFixed(1)}f*shut), cv = Q.${CT.visc}*loose, rub = Q.${CT.friction}*loose;` : `const float ck = Q.${CT.K}, cv = Q.${CT.visc}, rub = Q.${CT.friction};`}${CT.squeeze ? `
      const float sq = Q.${CT.squeeze}${CT.shutBy ? '*loose' : ''};` : ''}
      for (unsigned c = bA; c < bZ; c++) {${cc ? `
      ${cc.chunkStart}` : ''}
#if defined(__wasm__)
      for (ix n = ${p}PBAND[c]; n < ${p}PBAND[c + 1u]; n++) {
        const ix k = ${p}PAIRS[n], kb = k + OFF; const float gp = F_${CT.field}[k];
        ${CT.squeeze ? `{ /* the air squeezed between them (see the WGSL) */
          const float hs = fmaxf(gp + actZ + A[V + k] - A[V + kb], Q.${CT.squeezeMin}), eta = fminf(0.5f, sq / (hs*hs*hs));
          const float sqd = 0.5f*eta*((A[V + k] - A[U + k]) - (A[V + kb] - A[U + kb]));
          ${cc ? `if (vkOn) { vkP1[0] += -${p}GV[k]*sqd; vkP1[1] += ${p}GV[kb]*sqd; }` : ''}
          A[V + k] -= sqd; A[V + kb] += sqd;
        }` : ''}
        const float F = contactF(gp + actZ + A[V + k] - A[V + kb], -(gp + actZ + A[U + k] - A[U + kb]), 2.0f * u, ck, cv);
        if (F > 0) {
          const float at = A[V + k] + u*F, ab = A[V + kb] - u*F;
          const float nt = at - rub*(at - A[U + k]), nb = ab - rub*(ab - A[U + kb]);   /* rubbing loss */
          ${cc ? `if (vkOn) { vkP1[0] += ${p}GV[k]*(nt - A[V + k]); vkP1[1] += ${p}GV[kb]*(nb - A[V + kb]); }` : ''}
          A[V + k] = nt; A[V + kb] = nb;
        }
      }
#else
      enum { CT_N = 64 };
      { /* nothing in this band touches: nothing to do (open, that is most of the time) */
        float near = 1e9f;
        for (ix j = ${p}BAND[c]; j < ${p}BAND[c + 1u]; j++) { ix lo = ${p}LO[j], hi = ${p}HI[j] > OFF ? ${p}HI[j] - OFF : 0u; if (hi <= lo) continue; KIT_PAD(lo, hi, OFF); KIT_ROW for (ix i = lo; i < hi; i++) { const ix k = j*G + i; near = fminf(near, F_${CT.field}[k] + actZ + A[V + k] - A[V + k + OFF]); } }
        if (!(near < 0)) { ${cc ? cc.chunkEnd : ''} continue; }
      }
      /* CT_N pairs at a time, gathered into short arrays (the last lot filled up with pairs that never meet), so that
         the solve runs in whole vectors; then what it changed put back */
      for (ix n0 = ${p}PBAND[c]; n0 < ${p}PBAND[c + 1u]; n0 += CT_N) {
        const ix left = ${p}PBAND[c + 1u] - n0, m = left < CT_N ? left : CT_N, mv = (m + KIT_VW - 1u) / KIT_VW * KIT_VW;
        const unsigned *pr = ${p}PAIRS + n0;
        KIT_ALIGN float gp[CT_N], a1[CT_N], b1[CT_N], a0[CT_N], b0[CT_N]${cc ? ', ga[CT_N], gb[CT_N]' : ''};
        for (ix q = 0; q < m; q++) {
          const ix k = pr[q], kb = k + OFF;
          gp[q] = F_${CT.field}[k] + actZ; a1[q] = A[V + k]; b1[q] = A[V + kb]; a0[q] = A[U + k]; b0[q] = A[U + kb];
          ${cc ? `ga[q] = ${p}GV[k]; gb[q] = ${p}GV[kb];` : ''}
        }
        for (ix q = m; q < mv; q++) { gp[q] = 1e9f; a1[q] = b1[q] = a0[q] = b0[q] = 0; ${cc ? 'ga[q] = gb[q] = 0;' : ''} }
        float closest = 1e9f${cc ? ', pa = 0, pb = 0' : ''};
        KIT_ROW for (ix q = 0; q < mv; q++) {
          ${CT.squeeze ? `/* the air squeezed between them (see the WGSL) */
          const float hs = fmaxf(gp[q] + a1[q] - b1[q], Q.${CT.squeezeMin}), eta = fminf(0.5f, sq / (hs*hs*hs));
          const float sqd = 0.5f*eta*((a1[q] - a0[q]) - (b1[q] - b0[q]));
          ${cc ? 'pa -= ga[q]*sqd; pb += gb[q]*sqd;' : ''}
          a1[q] -= sqd; b1[q] += sqd;` : ''}
          closest = fminf(closest, gp[q] + a1[q] - b1[q]);
        }
        if (closest < 0) KIT_ROW for (ix q = 0; q < mv; q++) {   /* some of them meet */
          const float a = a1[q], b = b1[q], F = contactF(gp[q] + a - b, -(gp[q] + a0[q] - b0[q]), 2.0f*u, ck, cv);
          const float fr = F > 0 ? rub : 0.0f, at = a + u*F, ab = b - u*F;
          const float nt = at - fr*(at - a0[q]), nb = ab - fr*(ab - b0[q]);   /* rubbing loss */
          ${cc ? 'pa += ga[q]*(nt - a); pb += gb[q]*(nb - b);' : ''}
          a1[q] = nt; b1[q] = nb;
        }
        ${cc ? 'if (vkOn) { vkP1[0] += pa; vkP1[1] += pb; }' : ''}
        for (ix q = 0; q < m; q++) { const ix k = pr[q]; A[V + k] = a1[q]; A[V + k + OFF] = b1[q]; }
      }
#endif${cc ? `
      ${cc.chunkEnd}` : ''}
      }
    }
    SYNC();` : cc ? `
    if (vkOn) SYNC();   /* the coupling's correction wants every band's sums */` : ''}${cc ? cc.post : ''}
    /* the glow (each cell's recent peak, only for the picture): every GLOW steps, in a pass of its own; in the
       sweep it was a store per cell per step, a third of a drum's time */
    if ((s % ${GLOW}u) == ${GLOW - 1}u)
      for (ix j = jA; j < jZ; j++) for (ix i = ${p}LO[j], k = j*G + i; i < ${p}HI[j]; i++, k++)
        ${p}E[k] = fmaxf(fabsf(A[V + k]), ${p}E[k]*edecG);
    if (last) oi++;
    cu = 1u - cu;
    SYNC();   /* the next step reads its neighbours' cells */
  }
  /* flush values heading for subnormal floats (WebAssembly doesn't, and they are ~100x slower): a slice each */
  for (ix i = 2*NN*tid_/nt_; i < 2*NN*(tid_ + 1u)/nt_; i++) if (fabsf(A[i]) < 1e-25f) A[i] = 0;${air ? air.flush : ''}
  if (tid_ == 0u) { ${p}cu = cu;${cc ? ` ${cc.finish ?? ''} ${cc.store}` : ''}${st ? ` ${st.store}` : ''}${sh ? ` ${sh.store}` : ''} }
  #undef SYNC
  return oi;`, { params: ', const unsigned tid_, const unsigned nt_, void (*sync_)(void *), void *ctx_', args: ', tid_, nt_, sync_, ctx_' })}
/* one batch on the calling thread alone */
EXPORT unsigned ${p}run(void *s_) { return ${p}runPart(s_, 0u, 1u, 0, 0); }
${CT ? '#undef contactF' : ''}
#undef GM
#undef G
#undef ${p}G
#undef ${p}cu
#undef ${p}NPAIRS
#undef ${p}AT
#undef NN
#undef Q
#undef A
${spec.fields.map((f) => `#undef F_${f}`).join('\n')}
${spec.carries.map((c) => `#undef C_${c}`).join('\n')}
`;
}

/** Full C translation unit for all instruments. cfgs: {id: {G, GMAX}} */
export function genCProgram(instruments, cfgs) {
  return C_PRELUDE + Object.values(instruments).map((s) => genC(s, cfgs[s.id])).join('\n') + ASSEMBLY_C + emitC(DRUM2) + emitC(SNARE2) + emitC(BASS) + emitC(GUITAR) + emitProgramC(PIANO);
}
