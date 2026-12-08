/**
 * The assemblies' neutral language (src/parts): parsed, checked and typed once, then written as C (the CPU's
 * WebAssembly) or WGSL (the GPU). It replaces the text substitutions that used to translate it, so a typo, an
 * unknown name or a wrong argument count is an error at build time with the line it is on, not a compile error
 * in generated code far away.
 *
 *   stmt   := 'let' NAME '=' expr ';' | 'var' NAME '=' expr ';'
 *           | lvalue ('=' | '+=' | '-=' | '*=' | '/=') expr ';'      lvalue: NAME | @NAME | NAME '[' expr ']'
 *           | 'if' '(' expr ')' block ('else' (block | if-stmt))?
 *           | 'repeat' '(' NAME | INT ')' block | 'once' block | block | 'break' ';'
 *           | '__raw' '(' INT ')' ';'?                a piece of target code, kept as it is (opts.raws); in an
 *                                                     expression, a float written in target code
 *   expr   := || && (== !=) (< > <= >=) (+ -) (* /) unary(- !) postfix(call) atom
 *   atom   := FLOAT | INT | NAME | @NAME | NAME '[' expr ']' | fn '(' args ')' | '(' expr ')'
 *
 * Types: f (float), i (an index: unsigned), b (a truth value). Floats are written with a dot or an exponent
 * (1.0, 2e-3); whole numbers are indices, or floats where a float is needed (as WGSL's abstract numbers are).
 * Locals take the type of what they are set to. Functions: sqrt abs max min pow floor (floats), f(x) (to a float),
 * idx(x) (to an index), step2(u, up, K1, K2, g) (a mode's explicit step).
 *
 * compile(src, opts) -> text. opts:
 *   target    'c' | 'wgsl'
 *   names     { name: 'f' | 'i' | 'b' | 'f[]' | 'i[]' }: what the code may use besides its own locals
 *   ref(n)    how @n (this mode's value of n) is written; refs: the names @ may use (all, if not given)
 *   index(name, k)   how an array element is written (k: the index, written); default name[k]
 *   raws      target code for __raw(n)
 *   keep      true: the code's own top-level names stay declared after it (added to names), for the code that
 *             follows it in the same function (a step's phases share their scalars)
 *   where     a label for errors
 */

const FNS = {
  sqrt: { n: 1, c: '__builtin_sqrtf', w: 'sqrt', t: 'f' },
  abs: { n: 1, c: '__builtin_fabsf', w: 'abs', t: 'f' },
  max: { n: 2, c: 'pa_max', w: 'max', t: 'f' },
  min: { n: 2, c: 'pa_min', w: 'min', t: 'f' },
  pow: { n: 2, c: 'pa_powf', w: 'pow', t: 'f' },
  floor: { n: 1, c: '__builtin_floorf', w: 'floor', t: 'f' },
  step2: { n: 5, c: 'pa_step', w: 'step2', t: 'f' },
  f: { n: 1, c: null, w: 'f32', t: 'f' },
  idx: { n: 1, c: null, w: 'u32', t: 'i' },
};
const KEYWORDS = new Set(['let', 'var', 'if', 'else', 'repeat', 'once', 'break', '__raw']);

export class NeutralError extends Error {
  constructor(msg, tok, where, src) {
    const line = tok && src ? `\n  ${src.split('\n')[tok.line - 1]?.trim()}` : '';
    super(`${where ? where + ': ' : ''}${msg}${tok ? ` (line ${tok.line}, column ${tok.col})` : ''}${line}`);
    this.name = 'NeutralError';
  }
}

function tokenize(src, err) {
  const toks = [];
  let i = 0, line = 1, col = 1;
  const adv = (n) => { for (let k = 0; k < n; k++) { if (src[i] === '\n') { line++; col = 1; } else col++; i++; } };
  while (i < src.length) {
    const c = src[i];
    if (c === ' ' || c === '\t' || c === '\n' || c === '\r') { adv(1); continue; }
    if (src.startsWith('//', i)) { while (i < src.length && src[i] !== '\n') adv(1); continue; }
    if (src.startsWith('/*', i)) { const e = src.indexOf('*/', i + 2); adv((e < 0 ? src.length : e + 2) - i); continue; }
    const rest = src.slice(i, i + 64);
    let m;
    const at = { line, col };
    if ((m = /^(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?/.exec(rest))) {
      toks.push({ t: m[0].includes('.') || m[2] ? 'float' : 'int', v: m[0], ...at }); adv(m[0].length); continue;
    }
    if ((m = /^@?[A-Za-z_]\w*/.exec(rest))) {
      const v = m[0];
      toks.push({ t: v[0] === '@' ? 'mode' : KEYWORDS.has(v) ? 'kw' : 'name', v: v.replace(/^@/, ''), ...at }); adv(v.length); continue;
    }
    if ((m = /^(<=|>=|==|!=|&&|\|\||\+=|-=|\*=|\/=|[-+*/<>=(){}[\],;!])/.exec(rest))) { toks.push({ t: 'p', v: m[0], ...at }); adv(m[0].length); continue; }
    err(`unexpected character '${c}'`, at);
  }
  toks.push({ t: 'eof', v: 'end of code', line, col });
  return toks;
}

/* ------------------------------ parsing, with names and types checked ------------------------------ */

function parse(src, opts) {
  const err = (msg, tok) => { throw new NeutralError(msg, tok, opts.where, src); };
  const toks = tokenize(src, err);
  let p = 0;
  const peek = () => toks[p], next = () => toks[p++];
  const is = (v) => toks[p].t !== 'float' && toks[p].t !== 'int' && toks[p].v === v;
  const expect = (v) => { if (!is(v)) err(`expected '${v}', found '${toks[p].v}'`, toks[p]); return next(); };
  const scopes = [new Map()];
  const lookup = (n) => { for (let s = scopes.length - 1; s >= 0; s--) if (scopes[s].has(n)) return scopes[s].get(n); return opts.names?.[n]; };
  let loops = 0;

  function block() {
    expect('{'); scopes.push(new Map());
    const body = [];
    while (!is('}')) { if (peek().t === 'eof') err("missing '}'", peek()); body.push(stmt()); }
    next(); scopes.pop();
    return { k: 'block', body };
  }
  function stmt() {
    const t = peek();
    if (t.t === 'kw' && (t.v === 'let' || t.v === 'var')) {
      next();
      const n = next();
      if (n.t !== 'name') err(`expected a name after '${t.v}'`, n);
      if (scopes.at(-1).has(n.v)) err(`'${n.v}' is already declared here`, n);
      expect('=');
      const e = expr(); expect(';');
      scopes.at(-1).set(n.v, { type: e.type, mut: t.v === 'var' });
      return { k: 'decl', mut: t.v === 'var', name: n.v, type: e.type, e };
    }
    if (t.t === 'kw' && t.v === 'if') {
      next(); expect('('); const c = expr(); expect(')');
      if (c.type !== 'b') err('the condition of an if must be a comparison', t);
      const then = block();
      let other = null;
      if (is('else')) { next(); other = is('if') ? { k: 'block', body: [stmt()] } : block(); }
      return { k: 'if', c, then, other };
    }
    if (t.t === 'kw' && t.v === 'repeat') {
      next(); expect('('); const n = next(); expect(')');
      if (n.t === 'name') { const x = lookup(n.v); if (!x) err(`unknown name '${n.v}'`, n); if ((x.type ?? x) !== 'i') err(`repeat needs a whole number, '${n.v}' is not one`, n); }
      else if (n.t !== 'int') err('repeat needs a count', n);
      loops++; const body = block(); loops--;
      return { k: 'repeat', n: n.v, body };
    }
    if (t.t === 'kw' && t.v === 'once') { next(); return { k: 'once', body: block() }; }
    if (t.t === 'kw' && t.v === 'break') { next(); expect(';'); if (!loops) err('break outside a repeat', t); return { k: 'break' }; }
    if (t.t === 'kw' && t.v === '__raw') {
      next(); const n = rawRef();
      if (is(';')) next();
      return { k: 'raw', n };
    }
    if (is('{')) return block();
    // an assignment
    const lv = lvalue();
    const op = next();
    if (!['=', '+=', '-=', '*=', '/='].includes(op.v)) err(`expected an assignment, found '${op.v}'`, op);
    const e = expr(); expect(';');
    if (lv.type === 'f' && e.type === 'b') err('a truth value cannot be stored in a float', op);
    if (lv.type === 'i' && e.type === 'f') err('a float cannot be stored in an index (idx(x) converts)', op);
    return { k: 'assign', lv, op: op.v, e };
  }
  function lvalue() {
    const t = next();
    if (t.t === 'mode') { if (opts.refs && !opts.refs.includes(t.v)) err(`no per-mode value '@${t.v}' here`, t); return { k: 'mode', name: t.v, type: 'f' }; }
    if (t.t !== 'name') err(`expected something to assign to, found '${t.v}'`, t);
    const x = lookup(t.v);
    if (x == null) err(`unknown name '${t.v}'`, t);
    const type = x.type ?? x;
    if (is('[')) {
      if (!type.endsWith('[]')) err(`'${t.v}' is not an array`, t);
      next(); const k = expr(); expect(']');
      if (k.type !== 'i') err(`the index of '${t.v}' must be a whole number (idx(x) converts)`, t);
      return { k: 'index', name: t.v, i: k, type: type[0] };
    }
    if (type.endsWith('[]')) err(`'${t.v}' is an array: give an index`, t);
    if (x.mut === false) err(`'${t.v}' is a let: it cannot change`, t);
    return { k: 'name', name: t.v, type };
  }

  const BIN = [['||'], ['&&'], ['==', '!='], ['<', '>', '<=', '>='], ['+', '-'], ['*', '/']];
  function expr(level = 0) {
    if (level === BIN.length) return unary();
    let l = expr(level + 1);
    while (BIN[level].some((o) => is(o))) {
      const op = next(), r = expr(level + 1);
      l = binary(op, l, r);
    }
    return l;
  }
  function binary(op, l, r) {
    const o = op.v;
    if (o === '||' || o === '&&') {
      if (l.type !== 'b' || r.type !== 'b') err(`'${o}' joins comparisons`, op);
      return { k: 'bin', o, l, r, type: 'b' };
    }
    if (l.type === 'b' || r.type === 'b') err(`'${o}' on a truth value`, op);
    const num = l.type === 'f' || r.type === 'f' ? 'f' : 'i';
    if (l.type === 'i' && r.type === 'f' && !l.lit) err(`'${o}' mixes an index and a float (f(x) converts)`, op);
    if (r.type === 'i' && l.type === 'f' && !r.lit) err(`'${o}' mixes a float and an index (f(x) converts)`, op);
    // a whole-number literal beside a float is a float
    if (num === 'f') { if (l.lit) l = { ...l, type: 'f' }; if (r.lit) r = { ...r, type: 'f' }; }
    return { k: 'bin', o, l, r, type: ['==', '!=', '<', '>', '<=', '>='].includes(o) ? 'b' : num, lit: l.lit && r.lit };
  }
  function unary() {
    if (is('-')) { next(); const e = unary(); if (e.type === 'b') err("'-' on a truth value", peek()); return { k: 'neg', e, type: e.type, lit: e.lit }; }
    if (is('!')) { const t = next(); const e = unary(); if (e.type !== 'b') err("'!' needs a comparison", t); return { k: 'not', e, type: 'b' }; }
    return atom();
  }
  function rawRef() {
    expect('('); const n = next(); expect(')');
    if (n.t !== 'int' || opts.raws?.[+n.v] == null) err('no such raw code', n);
    return +n.v;
  }
  function atom() {
    const t = next();
    if (t.t === 'kw' && t.v === '__raw') return { k: 'rawx', n: rawRef(), type: 'f' };   // a float in target code
    if (t.t === 'float') return { k: 'num', v: t.v, type: 'f' };
    if (t.t === 'int') return { k: 'num', v: t.v, type: 'i', lit: true };
    if (t.t === 'mode') { if (opts.refs && !opts.refs.includes(t.v)) err(`no per-mode value '@${t.v}' here`, t); return { k: 'mode', name: t.v, type: 'f' }; }
    if (t.t === 'p' && t.v === '(') { const e = expr(); expect(')'); return { k: 'paren', e, type: e.type, lit: e.lit }; }
    if (t.t !== 'name') err(`expected a value, found '${t.v}'`, t);
    if (is('(')) {
      const fn = FNS[t.v];
      if (!fn) err(`unknown function '${t.v}'`, t);
      next();
      const args = [];
      if (!is(')')) { do { args.push(expr()); } while (is(',') && next()); }
      expect(')');
      if (args.length !== fn.n) err(`${t.v} takes ${fn.n} argument${fn.n > 1 ? 's' : ''}, not ${args.length}`, t);
      for (const a of args) if (a.type === 'b') err(`${t.v} of a truth value`, t);
      if (t.v !== 'f' && t.v !== 'idx') for (const a of args) if (a.type === 'i' && !a.lit) err(`${t.v} of an index (f(x) converts)`, t);
      return { k: 'call', fn: t.v, args: args.map((a) => (a.lit && t.v !== 'idx' && t.v !== 'f' ? { ...a, type: 'f' } : a)), type: fn.t };
    }
    const x = lookup(t.v);
    if (x == null) err(`unknown name '${t.v}'`, t);
    const type = x.type ?? x;
    if (is('[')) {
      if (!type.endsWith('[]')) err(`'${t.v}' is not an array`, t);
      next(); const k = expr(); expect(']');
      if (k.type !== 'i') err(`the index of '${t.v}' must be a whole number (idx(x) converts)`, t);
      return { k: 'index', name: t.v, i: k, type: type[0] };
    }
    if (type.endsWith('[]')) err(`'${t.v}' is an array: give an index`, t);
    return { k: 'name', name: t.v, type };
  }

  const body = [];
  while (peek().t !== 'eof') body.push(stmt());
  if (opts.keep) for (const [n, x] of scopes[0]) opts.names[n] = x;
  return { k: 'block', body, top: true };
}

/* ------------------------------ writing ------------------------------ */

const C_TYPE = { f: 'float', i: 'unsigned', b: '_Bool' };
const W_TYPE = { f: 'f32', i: 'u32', b: 'bool' };

function write(ast, o) {
  const C = o.target === 'c', index = o.index ?? ((n, k) => `${n}[${k}]`), ref = o.ref ?? ((n) => `@${n}`);
  let depth = 0;
  const num = (e) => {
    if (e.type === 'f') { const v = /[.eE]/.test(e.v) ? e.v : `${e.v}.0`; return C ? `${v}f` : v; }
    return C ? `${e.v}u` : `${e.v}u`;
  };
  const ex = (e) => {
    switch (e.k) {
      case 'num': return num(e);
      case 'name': return e.name;
      case 'mode': return ref(e.name);
      case 'index': return index(e.name, ex(e.i));
      case 'paren': return `(${ex(e.e)})`;
      case 'rawx': return `(${o.raws[e.n]})`;
      case 'neg': return `-${ex(e.e)}`;
      case 'not': return `!${ex(e.e)}`;
      case 'bin': return `${ex(e.l)} ${e.o} ${ex(e.r)}`;
      case 'call': {
        const fn = FNS[e.fn], a = e.args.map(ex);
        if (C && e.fn === 'f') return `((float)(${a[0]}))`;
        if (C && e.fn === 'idx') return `((unsigned)(${a[0]}))`;
        return `${C ? fn.c : fn.w}(${a.join(', ')})`;
      }
    }
    throw new Error(e.k);
  };
  const st = (s, ind) => {
    const pad = '  '.repeat(ind);
    switch (s.k) {
      case 'block': return s.top ? s.body.map((x) => st(x, ind)).join('\n') : `${pad}{\n${s.body.map((x) => st(x, ind + 1)).join('\n')}\n${pad}}`;
      case 'decl': return C ? `${pad}${s.mut ? '' : 'const '}${C_TYPE[s.type]} ${s.name} = ${ex(s.e)};` : `${pad}${s.mut ? 'var' : 'let'} ${s.name}: ${W_TYPE[s.type]} = ${ex(s.e)};`;
      case 'assign': {
        const lv = s.lv.k === 'mode' ? ref(s.lv.name) : s.lv.k === 'index' ? index(s.lv.name, ex(s.lv.i)) : s.lv.name;
        return `${pad}${lv} ${s.op} ${ex(s.e)};`;
      }
      case 'if': {
        const other = !s.other ? '' : s.other.body.length === 1 && s.other.body[0].k === 'if' ? ` else ${st(s.other.body[0], ind).trimStart()}` : ` else ${st(s.other, ind).trimStart()}`;
        return `${pad}if (${ex(s.c)}) ${st(s.then, ind).trimStart()}${other}`;
      }
      case 'repeat': {
        const v = `it${depth++}_`, n = /^\d+$/.test(s.n) ? `${s.n}u` : s.n;
        const out = `${pad}for (${C ? `unsigned ${v} = 0u` : `var ${v} = 0u`}; ${v} < ${n}; ${v}++) ${st(s.body, ind).trimStart()}`;
        depth--; return out;
      }
      case 'once': return C ? st(s.body, ind) : `${pad}if (li == 0u) ${st(s.body, ind).trimStart()}`;
      case 'break': return `${pad}break;`;
      case 'raw': return o.raws[s.n];
    }
    throw new Error(s.k);
  };
  return st(ast, 0);
}

export function compile(src, opts) {
  if (!src || !src.trim()) return '';
  return write(parse(src, opts), opts);
}
export { parse as parseNeutral };
