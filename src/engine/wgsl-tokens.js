/**
 * WGSL as tokens, for rewriting generated kernels (the kit's kernel, src/engine/wgsl-kit.js) by their structure
 * rather than by patterns in their text: a name is a name (not part of a longer one, not a field after a dot, not
 * in a comment), brackets match, and a module splits into its top-level declarations.
 *
 * Each token keeps the space and comments before it (pre), so code written back out is laid out as it was.
 */

export function tokens(src) {
  const out = [];
  let i = 0, pre = '';
  while (i < src.length) {
    const c = src[i], rest = src.slice(i, i + 80);
    let m;
    if (c === ' ' || c === '\t' || c === '\n' || c === '\r') { pre += c; i++; continue; }
    if (src.startsWith('//', i)) { const e = src.indexOf('\n', i); const j = e < 0 ? src.length : e; pre += src.slice(i, j); i = j; continue; }
    if (src.startsWith('/*', i)) { const e = src.indexOf('*/', i + 2); const j = e < 0 ? src.length : e + 2; pre += src.slice(i, j); i = j; continue; }
    if ((m = /^(0[xX][0-9a-fA-F]+[iu]?|(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?[fhiu]?)/.exec(rest))) { out.push({ t: 'num', v: m[0], pre }); pre = ''; i += m[0].length; continue; }
    if ((m = /^[A-Za-z_]\w*/.exec(rest))) { out.push({ t: 'id', v: m[0], pre }); pre = ''; i += m[0].length; continue; }
    if ((m = /^(->|<=|>=|==|!=|&&|\|\||\+\+|--|\+=|-=|\*=|\/=|%=|&=|\|=|\^=|<<|>>|[-+*/%<>=!&|^~(){}[\],;:.@])/.exec(rest))) { out.push({ t: 'p', v: m[0], pre }); pre = ''; i += m[0].length; continue; }
    throw new Error(`WGSL: unexpected character '${c}' at ${i}`);
  }
  out.push({ t: 'eof', v: '', pre });
  return out;
}
export const text = (toks) => toks.map((t) => t.pre + t.v).join('');

/** The index of the bracket closing the one at i ('(' '[' '{'; '<' only where given). */
export function closing(toks, i) {
  const open = toks[i].v, close = { '(': ')', '[': ']', '{': '}', '<': '>' }[open];
  for (let d = 0, j = i; j < toks.length; j++) {
    if (toks[j].v === open) d++;
    else if (toks[j].v === close && --d === 0) return j;
  }
  throw new Error(`WGSL: no '${close}' for the '${open}' at token ${i}`);
}

/**
 * A module's top-level declarations, each { kind, name, toks }: kind is 'enable', 'struct', 'const', 'override',
 * 'var' (with space: its address space, e.g. 'workgroup', 'uniform', 'storage'), 'fn' (entry: its stage attribute,
 * if any), or 'other'. Attributes before a declaration belong to it.
 */
export function declarations(toks) {
  const out = [];
  let i = 0;
  while (toks[i].t !== 'eof') {
    const start = i;
    while (toks[i].v === '@') { i += 2; if (toks[i].v === '(') i = closing(toks, i) + 1; }   // attributes
    const kw = toks[i].v;
    let end;
    if (kw === 'fn') { let j = i; while (toks[j].v !== '{') j++; end = closing(toks, j) + 1; if (toks[end]?.v === ';') end++; }
    else if (kw === 'struct') { let j = i; while (toks[j].v !== '{') j++; end = closing(toks, j) + 1; if (toks[end]?.v === ';') end++; }
    else { let j = i; while (toks[j].v !== ';') { if ('([{'.includes(toks[j].v)) j = closing(toks, j); j++; } end = j + 1; }
    const d = { kind: ['enable', 'struct', 'const', 'override', 'var', 'fn'].includes(kw) ? kw : 'other', toks: toks.slice(start, end) };
    if (kw === 'var') {
      d.space = toks[i + 1].v === '<' ? toks[i + 2].v : null;
      d.name = toks[d.space ? closing(toks, i + 1) + 1 : i + 1].v;
    } else if (kw !== 'enable') d.name = toks[i + 1]?.v;
    if (kw === 'fn') d.entry = toks.slice(start, i).some((t, k, a) => t.v === '@' && ['compute', 'vertex', 'fragment'].includes(a[k + 1]?.v));
    out.push(d);
    i = end;
  }
  return out;
}

/** Whether the token at i is a name in its own right (not a field or a swizzle after a dot). */
export const isName = (toks, i) => toks[i].t === 'id' && toks[i - 1]?.v !== '.';
