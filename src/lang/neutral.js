/**
 * The assemblies' neutral language (src/parts): parsed, checked and typed once, then written as C (the CPU's
 * WebAssembly) or WGSL (the GPU). A typo, an unknown name or a wrong argument count is an error at build time with
 * the line it is on, not a compile error in generated code far away.
 *
 *   stmt   := 'let' NAME '=' expr ';' | 'var' NAME '=' expr ';'
 *           | lvalue ('=' | '+=' | '-=' | '*=' | '/=') expr ';'      lvalue: NAME | @NAME | NAME '[' expr ']'
 *           | 'if' '(' expr ')' block ('else' (block | if-stmt))?
 *           | 'repeat' '(' NAME | INT ')' block | 'once' block | block | 'break' ';'
 *           | '__raw' '(' INT ')' ';'?                a piece of target code, kept as it is (opts.raws); in an
 *                                                     expression, a float written in target code
 *           | 'for' '(' NAME ':' expr '..' expr ('by' '8')? ')' block      one after another, up to but not with the second
 *           | 'over' '(' NAME ':' expr '..' expr ('by' '8')? ')' block     side by side, in any order (below); by 8: their
 *                                                     number is a multiple of eight (the leftovers are dropped), so C's
 *                                                     compiler can take short ones whole, eight at a time
 *           | 'array' NAME '[' INT ']' '=' expr ';'                 a small array of the code's own, filled
 *           | 'sum' NAME ('[' INT ']')? '=' zero ';' | 'gather' (NAME (',' NAME)*)? ';'
 *   expr   := || && (== !=) (< > <= >=) (+ -) (* / %) unary(- !) postfix(call) atom
 *   atom   := FLOAT | INT | NAME | @NAME | NAME '[' expr ']' | fn '(' args ')' | '(' expr ')'
 *
 * Types: f (float), i (an index: unsigned), b (a truth value), d (a precise number: a double in C, a float in WGSL,
 * which has no other). Floats are written with a dot or an exponent
 * (1.0, 2e-3); whole numbers are indices, or floats where a float is needed (as WGSL's abstract numbers are).
 * Locals take the type of what they are set to. A float beside a precise number becomes one; back takes f(x). Functions:
 * sqrt abs max min floor (floats, precise numbers; max and min of indices too), pow (floats), f(x) (to a float), d(x) (to a precise
 * number), idx(x) (to an index), step2(u, up, K1, K2, g) (a mode's explicit step).
 *
 * Loops side by side. `over` says that its turns do not depend on one another: C runs them in order (and its compiler
 * several at once), the GPU's threads share them out. So within one, only its own locals, the arrays of the model and sums
 * may change, and each turn must keep to its own elements of what it changes. A `sum` starts at zero and is only added to: `+=` (or `-=`) in an
 * over, or outside one, there also of other sums times what every thread knows (pull[n] += share*got). `gather a, b;`, in the block that declared
 * them, makes them whole: only then can they be read, and no more be added to. What an over has changed can be read by another, or
 * outside, once anything has been gathered after it (`gather;` alone will do). An array of the model changes only in an over. A gather cannot be in an if.
 * All of this is checked, but for each turn keeping to its own elements: C would give the same without the gathers, a GPU would not.
 *
 * compile(src, opts) -> text. opts:
 *   target    'c' | 'wgsl'
 *   names     { name: 'f' | 'i' | 'b' | 'd' | 'f[]' | 'i[]' | 'd[]' }: what the code may use besides its own locals; or
 *             { type, mut: false (it cannot change), model: true (an array of the model: the rules above) }
 *   ref(n)    how @n (this mode's value of n) is written; refs: the names @ may use (all, if not given)
 *   index(name, k)   how an array element is written (k: the index, written); default name[k]
 *   raws      target code for __raw(n)
 *   keep      true: the code's own top-level names stay declared after it (added to names), for the code that
 *             follows it in the same function (a step's phases share their scalars)
 *   workers   (wgsl) the threads that share an over
 *   again     the code is run over and over (a step): what one round leaves changed, the next one meets
 *   where     a label for errors
 */

const FNS = {
  sqrt: { n: 1, c: '__builtin_sqrtf', cd: '__builtin_sqrt', w: 'sqrt', t: 'f' },
  abs: { n: 1, c: '__builtin_fabsf', cd: '__builtin_fabs', w: 'abs', t: 'f' },
  max: { n: 2, c: 'pa_max', cd: 'pa_maxd', ci: 'pa_maxi', w: 'max', t: 'f' },
  min: { n: 2, c: 'pa_min', cd: 'pa_mind', ci: 'pa_mini', w: 'min', t: 'f' },
  pow: { n: 2, c: 'pa_powf', w: 'pow', t: 'f' },
  floor: { n: 1, c: '__builtin_floorf', cd: '__builtin_floor', w: 'floor', t: 'f' },
  step2: { n: 5, c: 'pa_step', w: 'step2', t: 'f' },
  f: { n: 1, c: null, w: 'f32', t: 'f' },
  d: { n: 1, c: null, w: 'f32', t: 'd' },
  idx: { n: 1, c: null, w: 'u32', t: 'i' },
};
// Names a program may not take: C or WGSL has them already (those a short name is likely to meet).
const TAKEN = new Set(('as asm auto become bool case cast catch char class common const continue default delete demote discard do double enum explicit export '
  + 'extends extern external f16 f32 false final finally float fn friend from get goto handle i32 impl inline inout int interface layout long loop lowp macro '
  + 'match meta mod module move mut namespace new nil null of operator out override package pass patch precise private protected ptr pub public ref register '
  + 'require resource restrict return self set shared short signed sizeof smooth static std struct super switch target template this throw trait true try type '
  + 'typedef typeof u32 union unless unsigned using varying vec2 vec3 vec4 virtual void volatile while with yield').split(' '));
const KEYWORDS = new Set(['let', 'var', 'if', 'else', 'repeat', 'once', 'break', '__raw', 'for', 'over', 'array', 'sum', 'gather']);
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
      if (TAKEN.has(n.v)) err(`'${n.v}' is a word of C or WGSL: take another name`, n);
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
    if (t.t === 'kw' && (t.v === 'array' || t.v === 'sum')) {
      next();
      const n = next();
      if (n.t !== 'name') err(`expected a name after '${t.v}'`, n);
      if (scopes.at(-1).has(n.v)) err(`'${n.v}' is already declared here`, n);
      if (TAKEN.has(n.v)) err(`'${n.v}' is a word of C or WGSL: take another name`, n);
      let size = 0;
      if (t.v === 'array' || is('[')) { expect('['); const s = next(); if (s.t !== 'int' || !+s.v) err(`the size of '${n.v}' must be a number`, s); size = +s.v; expect(']'); }
      expect('='); const e = expr(); expect(';');
      if (e.type === 'b' || (t.v === 'sum' && e.type === 'i')) err(`'${n.v}' must hold floats${t.v === 'array' ? ' or indices' : ''}`, n);
      if (t.v === 'sum' && !(e.k === 'num' || (e.k === 'call' && e.fn === 'd' && e.args[0].k === 'num')) || (t.v === 'sum' && +(e.v ?? e.args[0].v) !== 0)) err(`a sum starts at zero: 0.0 or d(0.0)`, n);
      const x = { type: e.type + (size ? '[]' : ''), mut: true, sum: t.v === 'sum', size };
      scopes.at(-1).set(n.v, x);
      return { k: t.v, name: n.v, size, type: e.type, e, x, tok: n };
    }
    if (t.t === 'kw' && t.v === 'gather') {
      next(); const list = [];
      if (!is(';')) do {
        const n = next(), x = n.t === 'name' ? scopes.at(-1).get(n.v) : null;
        if (!x?.sum) err(`gather takes sums declared in this block, not '${n.v}'`, n);
        list.push({ name: n.v, x });
      } while (is(',') && next());
      expect(';');
      return { k: 'gather', list, tok: t };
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
  function rawRef() {
    expect('('); const n = next(); expect(')');
    if (n.t !== 'int' || opts.raws?.[+n.v] == null) err('no such raw code', n);
    return +n.v;
  }
  function atom() {
    const t = next();
    if (t.t === 'kw' && t.v === '__raw') return { k: 'rawx', n: rawRef(), type: 'f' };   // a float in target code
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
  sideBySide(ast, err, opts.again);
  return ast;
}

/* ------------------------------ loops side by side: the rules checked ------------------------------ */

/** Every expression in e, from the outside in. */
function* within(e) {
  yield e;
  for (const x of [e.l, e.r, e.e, e.i, ...(e.args ?? [])]) if (x) yield* within(x);
}
const isSum = (e) => !!e.x?.sum;

/** The rules of over, sum and gather (above). Notes on the tree what the writers need: an assignment to a sum outside an over that every
 *  thread knows (once: the GPU must count it once). */
function sideBySide(ast, err, again) {
  const whole = new Set();                // the sums gathered
  let over = null, inIf = 0, own = null;
  let changed = new Map();                // arrays of the model changed since the last gather: by which over
  // a sum not gathered yet appears in e only as a share of a sum: times and over what every thread knows, plus others like it
  const share = (e) => {
    const has = [...within(e)].some((x) => isSum(x) && !whole.has(x.x));
    if (!has) return false;
    const no = () => err('a sum that is not gathered can only be added to another, times what is known (gather it first)', [...within(e)].find(isSum).tok);
    if (isSum(e)) { if (e.i) read(e.i); return true; }
    if (e.k === 'paren' || e.k === 'neg' || (e.k === 'call' && (e.fn === 'f' || e.fn === 'd'))) return share(e.e ?? e.args[0]);
    if (e.k !== 'bin') no();
    if (e.o === '*') { const l = share(e.l), r = share(e.r); if (l && r) no(); read(l ? e.r : e.l); return true; }
    if (e.o === '/') { if (!share(e.l)) no(); read(e.r); return true; }
    if (e.o === '+' || e.o === '-') { if (!share(e.l) || !share(e.r)) no(); return true; }
    return no();
  };
  const read = (e) => {
    for (const x of within(e)) {
      if (isSum(x) && !whole.has(x.x)) err(`'${x.name}' is a sum that is not gathered yet`, x.tok);
      if (x.k === 'index') clean(x);
    }
  };
  const clean = (x) => {
    const by = changed.get(x.name);
    if (by && by !== over) err(`'${x.name}' was changed by another over: gather before it is used again`, x.tok);
  };
  const walk = (s) => {
    switch (s.k) {
      case 'block': s.body.forEach(walk); break;
      case 'decl': read(s.e); if (over) own.add(s.name); break;
      case 'array': read(s.e); if (over) own.add(s.name); break;
      case 'sum': whole.delete(s.x); if (over) err('a sum cannot be declared in an over (a var can)', s.tok); break;
      case 'gather':
        if (over) err('gather cannot be in an over', s.tok);
        if (inIf) err('gather cannot be in an if (on a GPU every thread must meet there)', s.tok);
        for (const g of s.list) { if (whole.has(g.x)) err(`'${g.name}' is gathered already`, s.tok); whole.add(g.x); }
        changed = new Map();
        break;
      case 'assign': {
        const v = s.lv;
        if (v.i) read(v.i);
        if (isSum(v)) {
          if (whole.has(v.x)) err(`'${v.name}' is gathered: nothing can be added to it`, s.tok);
          if (s.op !== '+=' && s.op !== '-=') err(`'${v.name}' is a sum: it can only be added to`, s.tok);
          if (over) read(s.e); else if (!share(s.e)) { read(s.e); s.once = true; }
          break;
        }
        read(s.e);
        if (v.x?.model) {
          if (!over) err(`'${v.name}' can only change in an over`, s.tok);
          clean(v); changed.set(v.name, over);
        } else if (over && v.k !== 'mode' && !own.has(v.name)) err(`'${v.name}' is not this over's own: use a sum`, s.tok);
        break;
      }
      case 'if': { read(s.c); inIf++; walk(s.then); if (s.other) walk(s.other); inIf--; break; }
      case 'repeat': walk(s.body); break;
      case 'for': {
        read(s.from); read(s.to);
        walk(s.body); walk(s.body);   // (twice: what one turn leaves changed, the next one meets)
        break;
      }
      case 'over':
        if (over) err('an over cannot be in another (a for can)', s.tok);
        read(s.from); read(s.to);
        over = s; own = new Set(); walk(s.body); over = null; own = null;
        break;
      case 'once': if (over) err('once cannot be in an over', s.tok); walk(s.body); break;
    }
  };
  walk(ast);
  if (again) walk(ast);
}

/* ------------------------------ writing ------------------------------ */

/** A counted loop in C. An over's turns don't meet (sideBySide): its compiler need not check that they don't. */
function cLoop(pad, { k, name: v, eights }, from, to, body) {
  if (!eights) return `${pad}for (unsigned ${v} = ${from}, ${v}_to = ${to}; ${v} < ${v}_to; ${v}++) ${body}`;
  return `${pad}{ const unsigned ${v}_from = ${from}, ${v}_to = ${v}_from + ((${to} - ${v}_from) & ~7u);
#pragma clang loop ${k === 'over' ? 'vectorize(assume_safety) ' : ''}vectorize_width(8) interleave_count(1)
${pad}for (unsigned ${v} = ${v}_from; ${v} < ${v}_to; ${v}++) ${body} }`;
}

const C_TYPE = { f: 'float', i: 'unsigned', b: '_Bool', d: 'double' };
const W_TYPE = { f: 'f32', i: 'u32', b: 'bool', d: 'f32' };

function write(ast, o) {
  const C = o.target === 'c', index = o.index ?? ((n, k) => `${n}[${k}]`), ref = o.ref ?? ((n) => `@${n}`);
  let depth = 0;
  const num = (e) => {
    if (e.type !== 'i') { const v = /[.eE]/.test(e.v) ? e.v : `${e.v}.0`; return C && e.type === 'f' ? `${v}f` : v; }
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
        if (C && CAST[e.fn]) return `((${CAST[e.fn]})(${a[0]}))`;
        return `${!C ? fn.w : e.type === 'd' ? fn.cd : e.type === 'i' ? fn.ci : fn.c}(${a.join(', ')})`;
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
        return !C && s.once ? `${pad}if (li == 0u) { ${lv} ${s.op} ${ex(s.e)}; }` : `${pad}${lv} ${s.op} ${ex(s.e)};`;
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
      case 'for': {
        const v = s.name, body = st(s.body, ind).trimStart();
        return C ? cLoop(pad, s, ex(s.from), ex(s.to), body)
          : `${pad}for (var ${v} = ${ex(s.from)}; ${v} < ${ex(s.to)}; ${v}++) ${body}`;
      }
      case 'over': {
        const v = s.name;
        if (C) return cLoop(pad, s, ex(s.from), ex(s.to), st(s.body, ind).trimStart());
        // the threads take turns one after another, and go on from there in the next over: at_ counts them all
        const W = `${o.workers}u`;
        return `${pad}{ let ${v}_a = ${ex(s.from)}; let ${v}_b = max(${v}_a, ${ex(s.to)});\n${pad}for (var ${v} = ${v}_a + (li + ${W} - at_ % ${W}) % ${W}; ${v} < ${v}_b; ${v} += ${W}) ${st(s.body, ind).trimStart()}\n${pad}at_ += ${v}_b - ${v}_a; }`;
      }
      case 'array': case 'sum': {
        if (!s.size) return `${pad}${C ? C_TYPE[s.type] : 'var'} ${s.name}${C ? '' : `: ${W_TYPE[s.type]}`} = ${ex(s.e)};`;
        const v = `it${depth}_`, zero = s.e.k === 'num' ? +s.e.v === 0 : s.e.k === 'call' && s.e.args[0].k === 'num' && +s.e.args[0].v === 0;
        const head = C ? `${pad}${C_TYPE[s.type]} ${s.name}[${s.size}]${zero ? ' = {0}' : ''};` : `${pad}var ${s.name}: array<${W_TYPE[s.type]}, ${s.size}>;`;
        // (WGSL: in a loop a var starts at zero again each time round)
        return zero ? head : `${head} for (${C ? 'unsigned' : 'var'} ${v} = 0u; ${v} < ${s.size}u; ${v}++) { ${s.name}[${v}] = ${ex(s.e)}; }`;
      }
      case 'gather': {
        if (C) return '';
        const all = s.list.flatMap(({ name, x }) => (x.size ? Array.from({ length: x.size }, (_, k) => `${name}[${k}]`) : [name]));
        if (!all.length) return `${pad}workgroupBarrier(); storageBarrier();`;
        const out = [`${pad}storageBarrier();`];
        for (let k = 0; k < all.length; k += 8) {
          const g = all.slice(k, k + 8), v = (q) => `vec4f(${[0, 1, 2, 3].map((j) => g[q + j] ?? '0.0').join(', ')})`;
          out.push(`${pad}{ let S_ = sum8(${v(0)}, ${v(4)}, li, sgi, sgs); ${g.map((n, j) => `${n} = S_[${j >> 2}][${j & 3}];`).join(' ')} }`);
        }
        return out.join('\n');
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
