/**
 * The neutral language of the instruments made of modes (src/lang/program.js): parsed, checked and typed once, then written as C. A typo, an unknown name or a wrong argument count is an error at build time with
 * the line it is on, not a compile error in generated code far away.
 *
 *   stmt   := 'let' NAME '=' expr ';' | 'var' NAME '=' expr ';'
 *           | lvalue ('=' | '+=' | '-=' | '*=' | '/=') expr ';'      lvalue: NAME | @NAME | NAME '[' expr ']'
 *           | 'if' '(' expr ')' block ('else' (block | if-stmt))?
 *           | 'repeat' '(' NAME | INT ')' block | block | 'break' ';'
 *           | 'for' '(' NAME ':' expr '..' expr ('by' '8')? ')' block      one after another, up to but not with the second
 *           | 'over' '(' NAME ':' expr '..' expr ('by' '8')? ')' block     side by side, in any order (below); by 8: their
 *                                                     number is a multiple of eight (the leftovers are dropped), so the
 *                                                     compiler can take short ones whole, eight at a time
 *           | 'array' NAME '[' INT ']' '=' expr ';'                 a small array of the code's own, filled
 *           | 'call' NAME ';'                                      a named piece of C, put here (pieces, below)
 *   expr   := || && (== !=) (< > <= >=) (+ -) (* / %) unary(- !) postfix(call) atom
 *   atom   := FLOAT | INT | NAME | @NAME | NAME '[' expr ']' | fn '(' args ')' | '(' expr ')'
 *
 * Types: f (float), i (an index: unsigned), b (a truth value), d (a precise number: a double). Floats are written with a
 * dot or an exponent (1.0, 2e-3); whole numbers are indices, or floats where a float is needed.
 * Locals take the type of what they are set to. A float beside a precise number becomes one; back takes f(x). Functions:
 * sqrt abs max min floor (floats, precise numbers; max and min of indices too), pow (floats), f(x) (to a float), d(x) (to a precise
 * number), idx(x) (to an index), step2(u, up, K1, K2, g) (a mode's explicit step).
 *
 * Loops side by side. `over` promises that its turns do not depend on one another, so the compiler may take several at
 * once without checking. Within one, its own locals and the arrays of the model may change (each turn keeping to its own
 * elements), and anything declared outside it may only be added to (`+=` or `-=`: a sum), and not read. All of this is
 * checked, but for each turn keeping to its own elements.
 *
 * compile(src, opts) -> C. opts:
 *   names     { name: 'f' | 'i' | 'b' | 'd' | 'f[]' | 'i[]' | 'd[]' }: what the code may use besides its own locals; or
 *             { type, mut: false (it cannot change), model: true (an array of the model: the rules above) }
 *   ref(n)    how @n (this mode's value of n) is written; refs: the names @ may use (all, if not given)
 *   index(name, k)   how an array element is written (k: the index, written); default name[k]
 *   pieces    { name: C }: what `call name;` puts in the code, for what the language cannot say well
 *   keep      true: the code's own top-level names stay declared after it (added to names), for the code that
 *             follows it in the same function (a program's before, for its step)
 *   where     a label for errors
 */

const FNS = {
  sqrt: { n: 1, c: '__builtin_sqrtf', cd: '__builtin_sqrt', t: 'f' },
  abs: { n: 1, c: '__builtin_fabsf', cd: '__builtin_fabs', t: 'f' },
  max: { n: 2, c: 'pa_max', cd: 'pa_maxd', ci: 'pa_maxi', t: 'f' },
  min: { n: 2, c: 'pa_min', cd: 'pa_mind', ci: 'pa_mini', t: 'f' },
  pow: { n: 2, c: 'pa_powf', t: 'f' },
  floor: { n: 1, c: '__builtin_floorf', cd: '__builtin_floor', t: 'f' },
  step2: { n: 5, c: 'pa_step', t: 'f' },
  f: { n: 1, c: null, t: 'f' },
  d: { n: 1, c: null, t: 'd' },
  idx: { n: 1, c: null, t: 'i' },
};
// Names a program may not take: C or C++ has them already (those a short name is likely to meet).
const TAKEN = new Set(('asm auto bool case catch char class const continue default delete do double enum explicit export '
  + 'extern false float friend goto inline int long mutable namespace new nullptr operator private protected public register '
  + 'restrict return short signed sizeof static struct switch template this throw true try '
  + 'typedef typeof union unsigned using virtual void volatile while').split(' '));
const KEYWORDS = new Set(['let', 'var', 'if', 'else', 'repeat', 'break', 'for', 'over', 'array', 'call']);
const CAST = { f: 'float', d: 'double', idx: 'unsigned' };
/** Constants take the type of what they stand beside: this one as t. */
const as = (e, t) => (e.type === t || !e.con ? e : { ...e, type: t, ...(e.l ? { l: as(e.l, t), r: as(e.r, t) } : {}), ...(e.e ? { e: as(e.e, t) } : {}) });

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
    if ((m = /^(\d+\.(?!\.)\d*|\.\d+|\d+)([eE][+-]?\d+)?/.exec(rest))) {
      toks.push({ t: m[0].includes('.') || m[2] ? 'float' : 'int', v: m[0], ...at }); adv(m[0].length); continue;
    }
    if ((m = /^@?[A-Za-z_]\w*/.exec(rest))) {
      const v = m[0];
      toks.push({ t: v[0] === '@' ? 'mode' : KEYWORDS.has(v) ? 'kw' : 'name', v: v.replace(/^@/, ''), ...at }); adv(v.length); continue;
    }
    if ((m = /^(<=|>=|==|!=|&&|\|\||\+=|-=|\*=|\/=|\.\.|[-+*/%<>=(){}[\],;:!])/.exec(rest))) { toks.push({ t: 'p', v: m[0], ...at }); adv(m[0].length); continue; }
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
      if (TAKEN.has(n.v)) err(`'${n.v}' is a word of C: take another name`, n);
      expect('=');
      const e = expr(); expect(';');
      const x = { type: e.type, mut: t.v === 'var' };
      scopes.at(-1).set(n.v, x);
      return { k: 'decl', mut: x.mut, name: n.v, type: e.type, e, x };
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
    if (t.t === 'kw' && (t.v === 'for' || t.v === 'over')) {
      next(); expect('(');
      const n = next();
      if (n.t !== 'name') err(`expected a name after '${t.v} ('`, n);
      expect(':'); const from = expr(); expect('..'); const to = expr();
      const eights = is('by');
      if (eights) { next(); const w = next(); if (w.v !== '8') err(`'by' takes only 8`, w); }
      expect(')');
      if (from.type !== 'i' || to.type !== 'i') err(`'${t.v}' counts in whole numbers (idx(x) converts)`, t);
      const was = loops; loops = t.v === 'for' ? loops + 1 : 0;   // (no break leaves an over)
      scopes.push(new Map([[n.v, { type: 'i', mut: false }]]));
      const body = block(); scopes.pop(); loops = was;
      return { k: t.v, name: n.v, from, to, eights, body, tok: t };
    }
    if (t.t === 'kw' && t.v === 'array') {
      next();
      const n = next();
      if (n.t !== 'name') err(`expected a name after 'array'`, n);
      if (scopes.at(-1).has(n.v)) err(`'${n.v}' is already declared here`, n);
      if (TAKEN.has(n.v)) err(`'${n.v}' is a word of C: take another name`, n);
      expect('['); const s = next(); if (s.t !== 'int' || !+s.v) err(`the size of '${n.v}' must be a number`, s); expect(']');
      expect('='); const e = expr(); expect(';');
      if (e.type === 'b') err(`'${n.v}' must hold floats or indices`, n);
      const x = { type: `${e.type}[]`, mut: true };
      scopes.at(-1).set(n.v, x);
      return { k: 'array', name: n.v, size: +s.v, type: e.type, e, x };
    }
    if (t.t === 'kw' && t.v === 'call') {
      next(); const n = next(); expect(';');
      if (!Object.hasOwn(opts.pieces ?? {}, n.v)) err(`no piece of C called '${n.v}'`, n);
      return { k: 'call', c: opts.pieces[n.v], tok: t };
    }
    if (t.t === 'kw' && t.v === 'break') { next(); expect(';'); if (!loops) err('break outside a repeat', t); return { k: 'break' }; }
    if (is('{')) return block();
    // an assignment
    const lv = lvalue();
    const op = next();
    if (!['=', '+=', '-=', '*=', '/='].includes(op.v)) err(`expected an assignment, found '${op.v}'`, op);
    const e = expr(); expect(';');
    if (lv.type === 'f' && e.type === 'b') err('a truth value cannot be stored in a float', op);
    if (lv.type === 'i' && e.type !== 'i') err('a float cannot be stored in an index (idx(x) converts)', op);
    if (lv.type === 'f' && e.type === 'd' && !e.con) err('a precise number cannot be stored in a float (f(x) rounds it)', op);
    if (lv.x?.mut === false) err(`'${lv.name}' cannot change here`, op);
    return { k: 'assign', lv, op: op.v, e: lv.type === 'f' || lv.type === 'd' ? as(e, lv.type) : e, tok: op };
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
      return { k: 'index', name: t.v, i: k, type: type[0], x, tok: t };
    }
    if (type.endsWith('[]')) err(`'${t.v}' is an array: give an index`, t);
    if (x.mut === false) err(`'${t.v}' is a let: it cannot change`, t);
    return { k: 'name', name: t.v, type, x, tok: t };
  }

  const BIN = [['||'], ['&&'], ['==', '!='], ['<', '>', '<=', '>='], ['+', '-'], ['*', '/', '%']];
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
    if (l.type === 'i' && r.type !== 'i' && !l.lit) err(`'${o}' mixes an index and a float (f(x) converts)`, op);
    if (r.type === 'i' && l.type !== 'i' && !r.lit) err(`'${o}' mixes a float and an index (f(x) converts)`, op);
    // a constant beside a float is a float, beside a precise number a precise number
    const lit = l.lit && r.lit, con = l.con && r.con, types = [l, r].filter((e) => !e.con || con).map((e) => e.type), num = ['d', 'f', 'i'].find((t) => types.includes(t));
    const wide = num === 'i' && (l.type !== 'i' || r.type !== 'i') ? 'f' : num;
    if (wide !== 'i') { l = as(l, wide); r = as(r, wide); }
    if (o === '%' && wide !== 'i') err(`'%' is for indices`, op);
    return { k: 'bin', o, l, r, type: ['==', '!=', '<', '>', '<=', '>='].includes(o) ? 'b' : wide, lit, con };
  }
  function unary() {
    if (is('-')) { next(); const e = unary(); if (e.type === 'b') err("'-' on a truth value", peek()); return { k: 'neg', e, type: e.type, lit: e.lit, con: e.con }; }
    if (is('!')) { const t = next(); const e = unary(); if (e.type !== 'b') err("'!' needs a comparison", t); return { k: 'not', e, type: 'b' }; }
    return atom();
  }
  function atom() {
    const t = next();
    if (t.t === 'float') return { k: 'num', v: t.v, type: 'f', con: true };
    if (t.t === 'int') return { k: 'num', v: t.v, type: 'i', lit: true, con: true };
    if (t.t === 'mode') { if (opts.refs && !opts.refs.includes(t.v)) err(`no per-mode value '@${t.v}' here`, t); return { k: 'mode', name: t.v, type: 'f' }; }
    if (t.t === 'p' && t.v === '(') { const e = expr(); expect(')'); return { k: 'paren', e, type: e.type, lit: e.lit, con: e.con }; }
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
      if (CAST[t.v]) return { k: 'call', fn: t.v, args: args.map((a) => (t.v === 'd' ? as(a, 'd') : a)), type: fn.t };
      if (fn.ci && args.every((a) => a.type === 'i')) return { k: 'call', fn: t.v, args, type: 'i' };
      for (const a of args) if (a.type === 'i' && !a.lit) err(`${t.v} of an index (f(x) converts)`, t);
      const type = args.some((a) => a.type === 'd') ? 'd' : 'f';
      if (type === 'd' && !fn.cd) err(`${t.v} takes floats (f(x) rounds a precise number)`, t);
      return { k: 'call', fn: t.v, args: args.map((a) => as(a, type)), type };
    }
    const x = lookup(t.v);
    if (x == null) err(`unknown name '${t.v}'`, t);
    const type = x.type ?? x;
    if (is('[')) {
      if (!type.endsWith('[]')) err(`'${t.v}' is not an array`, t);
      next(); const k = expr(); expect(']');
      if (k.type !== 'i') err(`the index of '${t.v}' must be a whole number (idx(x) converts)`, t);
      return { k: 'index', name: t.v, i: k, type: type[0], x, tok: t };
    }
    if (type.endsWith('[]')) err(`'${t.v}' is an array: give an index`, t);
    return { k: 'name', name: t.v, type, x, tok: t };
  }

  const body = [];
  while (peek().t !== 'eof') body.push(stmt());
  if (opts.keep) for (const [n, x] of scopes[0]) opts.names[n] = x;
  const ast = { k: 'block', body, top: true };
  sideBySide(ast, err);
  return ast;
}

/* ------------------------------ loops side by side: the rules checked ------------------------------ */

/** Every expression in e, from the outside in. */
function* within(e) {
  yield e;
  for (const x of [e.l, e.r, e.e, e.i, ...(e.args ?? [])]) if (x) yield* within(x);
}

/** The rules of over (above). */
function sideBySide(ast, err) {
  let over = null, own, added, seen;      // the over we are in; its own locals; what it adds to, and what it reads, of the names outside
  const read = (e) => { if (over) for (const x of within(e)) if (x.name && !own.has(x.x) && !x.x?.model) seen.push(x); };
  const walk = (s) => {
    switch (s.k) {
      case 'block': s.body.forEach(walk); break;
      case 'decl': case 'array': read(s.e); if (over) own.add(s.x); break;
      case 'assign': {
        const v = s.lv;
        if (v.i) read(v.i);
        read(s.e);
        if (over && v.k !== 'mode' && !own.has(v.x) && !v.x?.model) {
          if (s.op !== '+=' && s.op !== '-=') err(`'${v.name}' is not this over's own: it can only be added to`, s.tok);
          added.add(v.name);
        }
        break;
      }
      case 'call': if (over) err('a piece of C cannot be in an over', s.tok); break;
      case 'if': read(s.c); walk(s.then); if (s.other) walk(s.other); break;
      case 'repeat': walk(s.body); break;
      case 'for': read(s.from); read(s.to); walk(s.body); break;
      case 'over': {
        if (over) err('an over cannot be in another (a for can)', s.tok);
        over = s; own = new Set(); added = new Set(); seen = [];
        walk(s.body);
        const both = seen.find((x) => added.has(x.name));
        if (both) err(`'${both.name}' is added to by this over: it cannot be read in it`, both.tok);
        over = null;
        break;
      }
    }
  };
  walk(ast);
}

/* ------------------------------ writing ------------------------------ */

/** A counted loop in C. An over's turns don't meet (sideBySide): the compiler need not check that they don't. */
function cLoop(pad, { k, name: v, eights }, from, to, body) {
  if (!eights) return `${pad}for (unsigned ${v} = ${from}, ${v}_to = ${to}; ${v} < ${v}_to; ${v}++) ${body}`;
  return `${pad}{ const unsigned ${v}_from = ${from}, ${v}_to = ${v}_from + ((${to} - ${v}_from) & ~7u);
#pragma clang loop ${k === 'over' ? 'vectorize(assume_safety) ' : ''}vectorize_width(8) interleave_count(1)
${pad}for (unsigned ${v} = ${v}_from; ${v} < ${v}_to; ${v}++) ${body} }`;
}

const C_TYPE = { f: 'float', i: 'unsigned', b: '_Bool', d: 'double' };

function write(ast, o) {
  const index = o.index ?? ((n, k) => `${n}[${k}]`), ref = o.ref ?? ((n) => `@${n}`);
  let depth = 0;
  const num = (e) => {
    if (e.type === 'i') return `${e.v}u`;
    const v = /[.eE]/.test(e.v) ? e.v : `${e.v}.0`;
    return e.type === 'f' ? `${v}f` : v;
  };
  const ex = (e) => {
    switch (e.k) {
      case 'num': return num(e);
      case 'name': return e.name;
      case 'mode': return ref(e.name);
      case 'index': return index(e.name, ex(e.i));
      case 'paren': return `(${ex(e.e)})`;
      case 'neg': return `-${ex(e.e)}`;
      case 'not': return `!${ex(e.e)}`;
      case 'bin': return `${ex(e.l)} ${e.o} ${ex(e.r)}`;
      case 'call': {
        const fn = FNS[e.fn], a = e.args.map(ex);
        if (CAST[e.fn]) return `((${CAST[e.fn]})(${a[0]}))`;
        return `${e.type === 'd' ? fn.cd : e.type === 'i' ? fn.ci : fn.c}(${a.join(', ')})`;
      }
    }
    throw new Error(e.k);
  };
  const st = (s, ind) => {
    const pad = '  '.repeat(ind);
    switch (s.k) {
      case 'block': return s.top ? s.body.map((x) => st(x, ind)).join('\n') : `${pad}{\n${s.body.map((x) => st(x, ind + 1)).join('\n')}\n${pad}}`;
      case 'decl': return `${pad}${s.mut ? '' : 'const '}${C_TYPE[s.type]} ${s.name} = ${ex(s.e)};`;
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
        const out = `${pad}for (unsigned ${v} = 0u; ${v} < ${n}; ${v}++) ${st(s.body, ind).trimStart()}`;
        depth--; return out;
      }
      case 'for': case 'over': return cLoop(pad, s, ex(s.from), ex(s.to), st(s.body, ind).trimStart());
      case 'array': {
        const v = `it${depth}_`, zero = s.e.k === 'num' ? +s.e.v === 0 : s.e.k === 'call' && s.e.args[0].k === 'num' && +s.e.args[0].v === 0;
        const head = `${pad}${C_TYPE[s.type]} ${s.name}[${s.size}]${zero ? ' = {0}' : ''};`;
        return zero ? head : `${head} for (unsigned ${v} = 0u; ${v} < ${s.size}u; ${v}++) { ${s.name}[${v}] = ${ex(s.e)}; }`;
      }
      case 'break': return `${pad}break;`;
      case 'call': return `{\n${s.c.trim()}\n}`;
    }
    throw new Error(s.k);
  };
  return st(ast, 0);
}

export function compile(src, opts = {}) {
  if (!src || !src.trim()) return '';
  return write(parse(src, opts), opts);
}
