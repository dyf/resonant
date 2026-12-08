import { compileInstrument, emit } from '../lang/lang.js';
import { layout } from './params.js';
import { MODAL_C } from '../modal/kernel.js';
import { contactSolve } from './contact.js';
import { ASSEMBLY_C, emitC } from '../parts/assembly.js';
import { DRUM2 } from '../parts/drum2.js';
import { BASS, GUITAR } from '../parts/strings.js';
import { cCoupling } from './coupling.js';

/**
 * CPU backend: C compiled to WebAssembly at build time. The grid size is a
 * runtime value (up to GMAX). Rows are swept over each row's inside span with
 * a 0/1 mask so the compiler can vectorise; a separate loop runs while a hit
 * or the finger is active. Semantics match the WGSL backend exactly.
 *
 * Exports per instrument (prefix p = "<id>_"): p_setG, p_addr(slot), p_cur,
 * p_reset, p_run. addr slots: 0 params, 1 state, 2 energy, 4 tape, 5 mask,
 * 6 row starts, 7 row ends, 10+ fields, 20+ carries.
 */
const GLOW = 8;   // steps between updates of the glow

export const ADDR = { params: 0, state: 1, energy: 2, tape: 4, mask: 5, rowLo: 6, rowHi: 7, field: 10, carry: 20 };

export const C_PRELUDE = `
#define EXPORT __attribute__((visibility("default")))
#define UNUSED __attribute__((unused))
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
  const qFields = lay.names.map((n, i) => `${i < 4 ? 'unsigned' : 'float'} ${n};`).join(' ');
  const helpers = prog.helpers.map((h) =>
    `static inline float ${p}${h.name}(${h.args.map((a) => `float ${a}`).join(', ')}) {\n${emit(h.ast, 'c', { indent: '  ' })}\n}`).join('\n');
  const update = emit(prog.update, 'c', { helperPrefix: p, indent: '          ', ramps: spec.ramps });
  const cc = cCoupling(spec, p), CT = spec.contact;

  const sweep = (touched) => `
      for (unsigned j = 2; j < G - 2; j++) {
        const unsigned lo = ${p}LO[j], hi = ${p}HI[j];
        for (unsigned i = lo; i < hi; i++) {
          const unsigned k = j*G + i;
          float hitF = 0, fingerDamp = 0, fingerForce = 0;
          ${touched ? `{
            const float qx = (float)i + .5f, qy = (float)j + .5f;
            if (fingerOn) { float dx = qx - Q.fx, dy = qy - Q.fy; float fg = expf(-(dx*dx + dy*dy)/(2*Q.frad*Q.frad)); fingerDamp = Q.fdamp*fg; fingerForce = fF*fg; }
            if (hitOn) for (int h = 0; h < 4; h++) if (hf[h] != 0) { float dx = qx - Q.hit[h*4], dy = qy - Q.hit[h*4 + 1], w = Q.hit[h*4 + 2]; hitF += hf[h]*expf(-(dx*dx + dy*dy)/(2*w*w)); }
          }` : ''}
          float un = 0, ud = 1; const float pv = A[V + k]; (void)ud; (void)pv;
${update}
          un *= ${p}M[k];
          ${cc ? cc.sweep : ''}
          A[V + k] = un;
        }
      }`;

  return `
/* ===== ${spec.name} ===== */
#define GM ${cfg.GMAX}u
static unsigned ${p}G = ${cfg.G}u;
#define G ${p}G
#define NN (${p}G*${p}G)
#define Q ${p}Q
#define A ${p}A
${spec.fields.map((f) => `#define F_${f} ${p}F_${f}`).join('\n')}
${spec.carries.map((c) => `#define C_${c} ${p}C_${c}`).join('\n')}
typedef struct { float hit[16]; float ht[16]; ${qFields} } ${p}Params;
static ${p}Params Q;
static float A[2*GM*GM], ${p}E[GM*GM], ${p}M[GM*GM], ${p}TAPE[8192];
static unsigned ${p}LO[GM], ${p}HI[GM], ${p}cu = 0;
${spec.fields.map((f) => `static float F_${f}[GM*GM];`).join('\n')}
${spec.carries.map((c) => `static float C_${c}[GM*GM];`).join('\n')}
${helpers}
${cc ? cc.decl : ''}
${CT ? `static unsigned ${p}PAIRS[GM*GM/2], ${p}NPAIRS = 0;   /* the top cells that face an inside bottom cell (built by reset) */
${contactSolve('c', CT).replace('contactF', `${p}contactF`)}
#define contactF ${p}contactF` : ''}

EXPORT void ${p}setG(unsigned g) { ${p}G = g; }
EXPORT unsigned ${p}gmax(void) { return GM; }
EXPORT void *${p}addr(int w) {
  switch (w) {
    case 0: return &Q; case 1: return A; case 2: return ${p}E; case 4: return ${p}TAPE;
    case 5: return ${p}M; case 6: return ${p}LO; case 7: return ${p}HI;
    ${spec.fields.map((f, i) => `case ${10 + i}: return F_${f};`).join(' ')}
    ${spec.carries.map((c, i) => `case ${20 + i}: return C_${c};`).join(' ')}
    ${cc ? cc.addr : ''}
  }
  return 0;
}
EXPORT unsigned ${p}cur(void) { return ${p}cu; }
EXPORT void ${p}reset(void) {
  for (unsigned i = 0; i < 2*NN; i++) A[i] = 0;
  for (unsigned i = 0; i < NN; i++) ${p}E[i] = 0;
  ${spec.carries.map((c) => `for (unsigned i = 0; i < NN; i++) C_${c}[i] = 0;`).join('\n  ')}
  ${p}cu = 0;
  ${cc ? cc.reset : ''}${CT ? `
  ${p}NPAIRS = 0;   /* fields and mask are loaded before every reset (CpuCore.setup) */
  for (unsigned j = 2; j < G - 2; j++) for (unsigned i = ${p}LO[j]; i < ${p}HI[j]; i++) {
    const unsigned k = j*G + i;
    if (F_${CT.field}[k] < 1e8f && ${p}M[k] != 0 && ${p}M[k + G/2u] != 0) ${p}PAIRS[${p}NPAIRS++] = k;
  }` : ''}
}
EXPORT unsigned ${p}run(void) {
  unsigned oi = 0; float acc = 0;
  const int fingerOn = Q.fdamp > 0 || Q.pl0 != 0 || Q.pl1 != 0 || Q.rb0 != 0 || Q.rb1 != 0;
  float edecG = 1; for (int g = 0; g < ${GLOW}; g++) edecG *= Q.edec;   /* the glow's decay over GLOW steps */
  for (unsigned s = 0; s < Q.steps; s++) {
    const float fs = (float)s; int hitOn = 0; float hf[4];
    for (int h = 0; h < 4; h++) {
      float ph = (fs - Q.ht[h*4]) / fmaxf(Q.ht[h*4 + 1], 1.0f); hf[h] = 0;
      if (ph >= 0 && ph < 1) { float q = sinf(3.14159265f*ph); hf[h] = Q.hit[h*4 + 3]*q*q; hitOn = 1; }
    }
    const float fr = fs / (float)Q.steps;
    const float at = fs*Q.ah, aA = Q.az0 - Q.aT, aB = Q.av0 + Q.aw*aA, ae = expf(-Q.aw*at);
    const float actZ = Q.aT + (aA + aB*at)*ae, actA = ae*(Q.aw*Q.aw*(aA + aB*at) - 2.0f*Q.aw*aB)*Q.ah*Q.ah;
    (void)actZ; (void)actA;
    float fF = 0;
    if (fingerOn) fF = Q.pl0 + (Q.pl1 - Q.pl0)*fr + (Q.rb0 + (Q.rb1 - Q.rb0)*fr)*hsh(Q.seed + s);
    const unsigned U = ${p}cu*NN, V = (1u - ${p}cu)*NN;
    const int last = (s % Q.K) == Q.K - 1u;${cc ? cc.pre : ''}
    { /* mic: 5-point average of the current displacement, averaged over the K steps of one sample */
      /* kept off the grid's edge rows: its neighbours must be in the grid (a fresh excitation puts the mic at 0) */
      const unsigned k = Q.mk < G + 1u ? G + 1u : Q.mk > NN - G - 2u ? NN - G - 2u : Q.mk;
      acc += A[U + k] + .5f*(A[U + k - 1u] + A[U + k + 1u] + A[U + k - G] + A[U + k + G]);
      if (last) { ${p}TAPE[oi] = acc / (3.0f*(float)Q.K); acc = 0; }
    }
    if (fingerOn || hitOn) {${sweep(true)}
    } else {${sweep(false)}
    }${CT ? `
    { /* contact: press the facing cells apart (see contactF) */
      const unsigned OFF = G / 2u;
      const float u = 1.0f / (1.0f + Q.s0);   /* both cymbals' force factor, as the GPU's split kernel (the finger's damping left out) */
      for (unsigned n = 0; n < ${p}NPAIRS; n++) {
        const unsigned k = ${p}PAIRS[n], kb = k + OFF; const float gp = F_${CT.field}[k];
        { /* the air squeezed between them (see the WGSL) */
          const float hs = fmaxf(gp + actZ + A[V + k] - A[V + kb], Q.${CT.squeezeMin}), eta = fminf(0.5f, Q.${CT.squeeze} / (hs*hs*hs));
          const float sqd = 0.5f*eta*((A[V + k] - A[U + k]) - (A[V + kb] - A[U + kb]));
          ${cc ? `if (vkOn) { vkP1[0] += -${p}GV[k]*sqd; vkP1[1] += ${p}GV[kb]*sqd; }` : ''}
          A[V + k] -= sqd; A[V + kb] += sqd;
        }
        const float F = contactF(gp + actZ + A[V + k] - A[V + kb], -(gp + actZ + A[U + k] - A[U + kb]), 2.0f * u);
        if (F > 0) {
          const float at = A[V + k] + u*F, ab = A[V + kb] - u*F;
          const float nt = at - Q.${CT.friction}*(at - A[U + k]), nb = ab - Q.${CT.friction}*(ab - A[U + kb]);   /* rubbing loss */
          ${cc ? `if (vkOn) { vkP1[0] += ${p}GV[k]*(nt - A[V + k]); vkP1[1] += ${p}GV[kb]*(nb - A[V + kb]); }` : ''}
          A[V + k] = nt; A[V + kb] = nb;
        }
      }
    }` : ''}${cc ? cc.post : ''}
    /* the glow (each cell's recent peak, only for the picture): every GLOW steps, in a pass of its own; in the
       sweep it was a store per cell per step, a third of a drum's time */
    if ((s % ${GLOW}u) == ${GLOW - 1}u)
      for (unsigned j = 2; j < G - 2; j++) for (unsigned i = ${p}LO[j], k = j*G + i; i < ${p}HI[j]; i++, k++)
        ${p}E[k] = fmaxf(fabsf(A[V + k]), ${p}E[k]*edecG);
    if (last) oi++;
    ${p}cu = 1u - ${p}cu;
  }
  /* flush values heading for subnormal floats (WebAssembly doesn't, and they are ~100x slower) */
  for (unsigned i = 0; i < 2*NN; i++) if (fabsf(A[i]) < 1e-25f) A[i] = 0;
  return oi;
}
${CT ? '#undef contactF' : ''}
#undef GM
#undef G
#undef NN
#undef Q
#undef A
${spec.fields.map((f) => `#undef F_${f}`).join('\n')}
${spec.carries.map((c) => `#undef C_${c}`).join('\n')}
`;
}

/** Full C translation unit for all instruments. cfgs: {id: {G, GMAX}} */
export function genCProgram(instruments, cfgs) {
  return C_PRELUDE + Object.values(instruments).map((s) => genC(s, cfgs[s.id])).join('\n') + MODAL_C + ASSEMBLY_C + emitC(DRUM2) + emitC(BASS) + emitC(GUITAR);
}
