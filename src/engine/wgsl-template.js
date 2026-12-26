/**
 * The GPU kernels as templates (docs/native.md, module 10). A kernel's text depends on its grid and workgroup size
 * only through a few numbers (the grid side, cell counts, array sizes, the region bases in the kit) and through how
 * many cell slots each thread holds (CPT = ceil(cells / WG)), whose code is written once per slot. So the compiler
 * writes each kernel once, at build time, with those numbers as placeholders and each slot's code as a block, and a
 * host (the engine's runtime/src/gpu.cpp, in the page and natively) expands it: no JavaScript is needed to make
 * the kernels, and the page and native builds run the very same WGSL.
 *
 * A placeholder is __R_name__ (an identifier to WGSL's tokenizer, so the kit's rewrite passes it through), a slot
 * block is the slot's code with __R_M__ for its index between the comments
 *   / *@S* / ... / *@E:"separator"* /     (written without the spaces)
 * expanded CPT times, joined by the separator.
 */
import { redFloats } from './wgsl-common.js';
import { SHELL_SHAPES, PAIR_NSG } from './shell.js';

export const ph = (name) => `__R_${name}__`;
/** A split kernel's window is G/2 wide, and G/2 tall plus PAD rows above and below (a plate's free rim and its stencil's
    reach: 0.43 G + 6 rows). The air's pressure and gap are kept for the plate alone, CROP cells in from the window's
    edge. (The C++ host's runtime/src/wgsl.cpp has the same.) */
export const splitWindow = (G) => { const wide = G >= 88, PAD = wide ? 0 : 1, CROP = wide ? 2 : 1; return { PAD, CROP, NW: (G / 2) * (G / 2 + 2 * PAD), AW: (G / 2 - 2 * CROP) * (G / 2 + 2 * PAD - 2 * CROP) }; };
export const SLOT = ph('M');

/** What each kind of kernel's text depends on. */
export const NUMBER_KEYS = {
  plain: ['G', 'NN', 'NI', 'WG', 'CPN', 'CPT', 'A'],
  coupled: ['G', 'NN', 'NI', 'WG', 'CPN', 'CPT', 'RED', 'NSG', 'MBN'],
  split: ['GG', 'G', 'NN', 'NW', 'J0', 'NI', 'NI0', 'WG', 'CPT', 'A', 'RED', 'NSG', 'MBN', 'OFF', 'PAD', 'CROP', 'HN'],
  retime: ['G', 'NN', 'NI'],
};

/**
 * The numbers for a kind of kernel, from its grid side G, its inside cells NI (of a split kernel's, NI0 on the
 * top plate), the threads per workgroup WG and the sums per step NA (coupled kernels): the C++ host computes the same
 * (runtime/src/gpu.cpp kernelNumbers).
 */
export function kernelNumbers(kind, { G, NI = 0, NI0 = 0, WG = 256, NA = 0 }) {
  const NN = G * G, NSG = Math.max(WG / 4, 32);
  switch (kind) {
    case 'plain': return { G, NN, NI, WG, CPN: Math.ceil(NN / WG), CPT: Math.ceil(NI / WG), A: 2 * NN };
    case 'coupled': return { G, NN, NI, WG, CPN: Math.ceil(NN / WG), CPT: Math.ceil(NI / WG), RED: redFloats(NA, WG), NSG, MBN: Math.ceil(NN / 32) };
    case 'split': {
      const { PAD, CROP, NW, AW } = splitWindow(G);
      return { GG: G, G: G / 2, NN, NW, J0: G / 4 - PAD, NI, NI0, WG, CPT: Math.ceil(NI0 / WG), A: 2 * NW, RED: Math.max(6 * PAIR_NSG, WG), NSG: PAIR_NSG, MBN: Math.ceil(NW / 32), OFF: G / 2,
        PAD, CROP, HN: Math.max(AW, 2 * SHELL_SHAPES * PAIR_NSG) };
    }
    case 'retime': return { G, NN, NI };
  }
  throw new Error(`no kind of kernel ${kind}`);
}

/** The placeholders for a kind (a template's numbers). */
export const templateNumbers = (kind) => ({ template: true, ...Object.fromEntries(NUMBER_KEYS[kind].map((k) => [k, ph(k)])) });

/** Code written once per slot: n.CPT times (m = 0, 1, ...), joined by sep; in a template, one block. */
export const perSlot = (n, f, sep) => (n.template ? `/*@S*/${f(SLOT)}/*@E:${JSON.stringify(sep)}*/`
  : Array.from({ length: n.CPT }, (_, m) => f(m)).join(sep));

const BLOCK = /\/\*@S\*\/([\s\S]*?)\/\*@E:("(?:[^"\\]|\\.)*")\*\//g;
const NAME = /__R_(\w+?)__/g;

/** A template with its numbers: slot blocks repeated CPT times (numbers.CPT), placeholders replaced. */
export function expand(code, numbers) {
  const slots = (body, sep) => Array.from({ length: numbers.CPT ?? 0 }, (_, m) => body.replaceAll(SLOT, String(m))).join(JSON.parse(sep));
  return code.replace(BLOCK, (_, body, sep) => slots(body, sep)).replace(NAME, (all, k) => {
    if (!(k in numbers)) throw new Error(`a kernel template's ${all} has no value`);
    return String(numbers[k]);
  });
}
