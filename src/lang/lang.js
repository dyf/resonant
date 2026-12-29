/**
 * The instrument language: a tiny, checked subset shared by WGSL and C.
 *
 * An instrument's per-cell update is written once in this language and
 * compiled to both backends. Grammar:
 *
 *   stmt   := 'let' NAME '=' expr ';'          immutable local
 *           | 'var' NAME '=' expr ';'          mutable local
 *           | lvalue '=' expr ';'              lvalue: a var, `un`, `ud`, or C_name
 *           | 'if' '(' expr ')' block ('else' (block | if-stmt))?
 *           | 'return' expr ';'                helpers only
 *   expr   := usual precedence: || && == != < > <= >= + - * / unary-
 *   atom   := FLOAT | NAME | $param | U(dx,dy) | F_field(dx,dy) | C_carry
 *           | PREV | fn(args) | '(' expr ')'
 *
 * Names provided by the engine: hitF, fingerDamp, fingerForce, actA and actZ (the actuator's
 * acceleration in displacement per step^2, and its position: a hi-hat rod carrying a cymbal), airP (what the air between two
 * facing plates pushes this cell by, displacement per step^2: src/engine/air.js; 0 without one).
 * Outputs: `un` (next displacement, required); `ud` (optional, default 1): the
 * factor that turns a force into displacement in this update, 1/(1 + damping),
 * which the engine's plate coupling (src/engine/coupling.js) needs.
 * Built-in functions: exp sin cos sqrt abs max min.
 * Float literals must contain a dot or exponent (2.0, not 2).
 *
 * Laws (src/engine/laws.js): pieces of the engine's own kernels (mode 'law'), statements that read the names they are given,
 * set the variables they are given, and leave what they declare for the code after them.
 *
 * Geometry (src/lang/geometry.js): an instrument's outline and per-cell fields are helper-like bodies of the
 * cell's x, y (in instrument radii) that end in a return, with more built-ins: atan2 hypot pow floor, and
 * spot(x, y), a fixed pseudo-random number in [0, 1) for a place. They run once, when a grid is built, in double
 * precision: emitted as JavaScript ('js') and C++ ('cpp').
 *
 * Controls (src/lang/control.js): an instrument's step count and parameters as functions of its controls and the
 * rate, also in double, also as JavaScript and C++: bodies whose arguments are the inputs, with the built-ins
 * pow ceil floor besides the update's; the step count ends in a return, the parameters body assigns each
 * parameter once, unconditionally, as `$name = expr;` (mode 'output'). exp sin cos pow are the portable ones
 * (src/engine/math.js), so both runtimes get the same parameters to the bit.
 */

export const STENCIL_RADIUS = 2;
export const ENGINE_INPUTS = ['hitF', 'fingerDamp', 'fingerForce', 'actA', 'actZ', 'airP'];
const BUILTINS = { exp: 1, sin: 1, cos: 1, sqrt: 1, abs: 1, max: 2, min: 2 };
const GEOMETRY_BUILTINS = { atan2: 2, hypot: 2, pow: 2, floor: 1, spot: 2 };
const CONTROL_BUILTINS = { pow: 2, ceil: 1, floor: 1 };
const KEYWORDS = new Set(['let', 'var', 'if', 'else', 'return']);

export class LangError extends Error {
  constructor(msg, tok, where) {
    super(`${where ? where + ': ' : ''}${msg}${tok ? ` (line ${tok.line}, column ${tok.col})` : ''}`);
    this.name = 'LangError';
  }
}

/* ------------------------------ tokenizer ------------------------------ */

function tokenize(src, where) {
  const toks = [];
  let i = 0, line = 1, col = 1;
  const push = (t, v) => toks.push({ t, v, line, col });
  const adv = (n) => { for (let k = 0; k < n; k++) { if (src[i] === '\n') { line++; col = 1; } else col++; i++; } };
  while (i < src.length) {
    const c = src[i];
    if (/\s/.test(c)) { adv(1); continue; }
    if (src.startsWith('//', i)) { while (i < src.length && src[i] !== '\n') adv(1); continue; }
    let m;
    if ((m = /^(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?/.exec(src.slice(i)))) {
      const isFloat = m[0].includes('.') || /[eE]/.test(m[0]);
      push(isFloat ? 'float' : 'int', m[0]); adv(m[0].length); continue;
    }
    if ((m = /^\$?[A-Za-z_]\w*/.exec(src.slice(i)))) {
      push(m[0][0] === '$' ? 'param' : KEYWORDS.has(m[0]) ? 'kw' : 'name', m[0].replace(/^\$/, ''));
      adv(m[0].length); continue;
    }
    if ((m = /^(<=|>=|==|!=|&&|\|\||[-+*/<>=(){},;!])/.exec(src.slice(i)))) { push('p', m[0]); adv(m[0].length); continue; }
    throw new LangError(`unexpected character '${c}'`, { line, col }, where);
  }
  toks.push({ t: 'eof', v: '', line, col });
  return toks;
}

/* ------------------------------- parser -------------------------------- */

/**
 * Parse and check source.
 * ctx: { params, fields, carries, helpers: {name: arity}, mode: 'update'|'helper'|'output'|'law', args: [], where,
 *        geometry | control (more built-ins), outputs (mode 'output': the $names it assigns, all of them),
 *        vars (mode 'law': the variables of the code round it that it may set) }
 */
export function parse(src, ctx) {
  const where = ctx.where || '';
  const toks = tokenize(src, where);
  let p = 0;
  const peek = () => toks[p];
  const next = () => toks[p++];
  const err = (msg, tok = peek()) => { throw new LangError(msg, tok, where); };
  const expect = (v) => { const t = next(); if (t.v !== v || (t.t !== 'p' && t.t !== 'kw')) err(`expected '${v}' but found '${t.v || 'end of input'}'`, t); return t; };

  // scopes: each maps name -> {mutable}
  const scopes = [new Map([...(ctx.args || []).map((a) => [a, { mutable: false }]), ...(ctx.vars || []).map((a) => [a, { mutable: true }])])];
  const engines = ctx.mode === 'law' ? [] : ENGINE_INPUTS;   // (a law may be what works those out)
  const lookup = (n) => { for (let s = scopes.length - 1; s >= 0; s--) if (scopes[s].has(n)) return scopes[s].get(n); return null; };
  let assignedUn = false, sawReturn = false, depth = 0;
  const assigned = new Set();

  function intArg() {
    let sign = 1;
    if (peek().v === '-') { next(); sign = -1; }
    const t = next();
    if (t.t !== 'int') err('grid offsets must be whole numbers like -1, 0, 2', t);
    const v = sign * parseInt(t.v, 10);
    if (Math.abs(v) > STENCIL_RADIUS) err(`offset ${v} is outside the stencil (at most ±${STENCIL_RADIUS})`, t);
    return v;
  }
  function offsetPair() { expect('('); const dx = intArg(); expect(','); const dy = intArg(); expect(')'); return [dx, dy]; }

  function atom() {
    const t = next();
    if (t.t === 'float') return { t: 'num', v: t.v };
    if (t.t === 'int') err(`write ${t.v}.0, not ${t.v}: numbers must be floats`, t);
    if (t.t === 'param') {
      if (ctx.mode === 'output') err(`'$${t.v}' is an output; it can be assigned but not read`, t);
      if (!ctx.params.includes(t.v)) err(`unknown parameter '$${t.v}' (declared: ${ctx.params.map((x) => '$' + x).join(', ') || 'none'})`, t);
      return { t: 'param', name: t.v };
    }
    if (t.v === '(' && t.t === 'p') { const e = expr(); expect(')'); return e; }
    if (t.t !== 'name') err(`unexpected '${t.v || 'end of input'}'`, t);
    const n = t.v;
    const inUpdate = ctx.mode === 'update';
    if (n === 'U') { if (!inUpdate) err('U() is only available in the update, not in helpers', t); const [dx, dy] = offsetPair(); return { t: 'U', dx, dy }; }
    if (n === 'PREV') { if (!inUpdate) err('PREV is only available in the update', t); return { t: 'PREV' }; }
    if (n.startsWith('F_')) {
      const f = n.slice(2);
      if (!ctx.fields.includes(f)) err(`unknown field '${n}' (declared: ${ctx.fields.map((x) => 'F_' + x).join(', ') || 'none'})`, t);
      if (!inUpdate) err('fields are only available in the update', t);
      const [dx, dy] = offsetPair(); return { t: 'F', name: f, dx, dy };
    }
    if (n.startsWith('C_')) {
      const c = n.slice(2);
      if (!ctx.carries.includes(c)) err(`unknown carried value '${n}' (declared: ${ctx.carries.map((x) => 'C_' + x).join(', ') || 'none'})`, t);
      if (!inUpdate) err('carried values are only available in the update', t);
      return { t: 'C', name: c };
    }
    if (peek().v === '(') {
      const builtins = ctx.geometry ? { ...BUILTINS, ...GEOMETRY_BUILTINS } : ctx.control ? { ...BUILTINS, ...CONTROL_BUILTINS } : BUILTINS;
      const arity = builtins[n] ?? (ctx.helpers || {})[n];
      if (arity === undefined) err(`unknown function '${n}'`, t);
      next(); const args = [];
      if (peek().v !== ')') { args.push(expr()); while (peek().v === ',') { next(); args.push(expr()); } }
      expect(')');
      if (args.length !== arity) err(`'${n}' takes ${arity} argument${arity > 1 ? 's' : ''}, got ${args.length}`, t);
      return { t: 'call', fn: n, helper: !(n in builtins), args };
    }
    if (engines.includes(n)) { if (!inUpdate) err(`'${n}' is only available in the update`, t); return { t: 'ext', name: n }; }
    if (n === 'un' || n === 'ud') err(`'${n}' is an output; it can be assigned but not read`, t);
    if (!lookup(n)) err(`unknown name '${n}'`, t);
    return { t: 'var', name: n };
  }
  function unary() { if (peek().v === '-' || peek().v === '!') { const op = next().v; return { t: 'neg', op, a: unary() }; } return atom(); }
  const LEVELS = [['||'], ['&&'], ['==', '!='], ['<', '>', '<=', '>='], ['+', '-'], ['*', '/']];
  function binary(level) {
    if (level === LEVELS.length) return unary();
    let a = binary(level + 1);
    while (peek().t === 'p' && LEVELS[level].includes(peek().v)) { const op = next().v; a = { t: 'bin', op, a, b: binary(level + 1) }; }
    return a;
  }
  function expr() { return binary(0); }

  function block() {
    expect('{'); scopes.push(new Map()); depth++; const body = [];
    while (peek().v !== '}') { if (peek().t === 'eof') err("missing '}'"); body.push(stmt()); }
    next(); scopes.pop(); depth--; return body;
  }

  function stmt() {
    const t = peek();
    if (sawReturn) err('nothing may follow return', t);
    if (t.t === 'kw' && (t.v === 'let' || t.v === 'var')) {
      next(); const nt = next();
      if (nt.t !== 'name') err('expected a name', nt);
      if (nt.v === 'un' || nt.v === 'ud' || nt.v.startsWith('C_') || nt.v.startsWith('F_') || engines.includes(nt.v) || nt.v in BUILTINS || nt.v === 'U' || nt.v === 'PREV')
        err(`'${nt.v}' is reserved`, nt);
      if (scopes[scopes.length - 1].has(nt.v)) err(`'${nt.v}' is already declared`, nt);
      expect('='); const e = expr(); expect(';');
      scopes[scopes.length - 1].set(nt.v, { mutable: t.v === 'var' });
      return { t: 'decl', mutable: t.v === 'var', name: nt.v, e };
    }
    if (t.t === 'kw' && t.v === 'if') {
      next(); expect('('); const cond = expr(); expect(')');
      const then = block(); let els = null;
      if (peek().v === 'else') { next(); els = peek().v === 'if' ? [stmt()] : block(); }
      return { t: 'if', cond, then, els };
    }
    if (t.t === 'kw' && t.v === 'return') {
      if (ctx.mode !== 'helper') err('return is only allowed in helpers', t);
      next(); const e = expr(); expect(';'); sawReturn = true; return { t: 'return', e };
    }
    if (t.t === 'param' && ctx.mode === 'output') {
      next();
      if (depth) err(`assign '$${t.v}' outside any if: every output is set once, unconditionally`, t);
      if (!ctx.outputs.includes(t.v)) err(`unknown output '$${t.v}' (declared: ${ctx.outputs.map((x) => '$' + x).join(', ')})`, t);
      if (assigned.has(t.v)) err(`'$${t.v}' is already assigned`, t);
      expect('='); const e = expr(); expect(';');
      assigned.add(t.v);
      return { t: 'assign', target: { kind: 'output', name: t.v }, e };
    }
    if (t.t === 'name') {
      next(); let target;
      if (t.v === 'un') { if (ctx.mode !== 'update') err("'un' can only be set in the update", t); target = { kind: 'un' }; assignedUn = true; }
      else if (t.v === 'ud') { if (ctx.mode !== 'update') err("'ud' can only be set in the update", t); target = { kind: 'ud' }; }
      else if (t.v.startsWith('C_')) {
        const c = t.v.slice(2); if (!ctx.carries.includes(c)) err(`unknown carried value '${t.v}'`, t);
        target = { kind: 'carry', name: c };
      } else {
        const v = lookup(t.v); if (!v) err(`unknown name '${t.v}'`, t); if (!v.mutable) err(`'${t.v}' was declared with let; use var to change it`, t);
        target = { kind: 'var', name: t.v };
      }
      expect('='); const e = expr(); expect(';');
      return { t: 'assign', target, e };
    }
    err(`unexpected '${t.v || 'end of input'}'`, t);
  }

  const body = [];
  while (peek().t !== 'eof') body.push(stmt());
  if (ctx.mode === 'update' && !assignedUn) throw new LangError("the update never sets 'un'", null, where);
  if (ctx.mode === 'helper' && !sawReturn) throw new LangError('a helper must end with return', null, where);
  if (ctx.mode === 'output') {
    const missing = ctx.outputs.filter((o) => !assigned.has(o));
    if (missing.length) throw new LangError(`never assigns ${missing.map((x) => '$' + x).join(', ')}`, null, where);
  }
  return body;
}

/* ------------------------------- emitters ------------------------------ */

/** Index offset for neighbour (dx,dy) on a row-major grid of width G, in unsigned arithmetic. */
export function offsetExpr(dx, dy) {
  let s = '';
  if (dy) s += `${dy > 0 ? '+' : '-'}${Math.abs(dy)}u*G`;
  if (dx) s += `${dx > 0 ? '+' : '-'}${Math.abs(dx)}u`;
  return s;
}
export const fieldId = (name, dx, dy) => `f_${name}_${dx < 0 ? 'm' + -dx : dx}_${dy < 0 ? 'm' + -dy : dy}`;

// the kernels' own sin and exp (src/engine/laws.js), where WGSL's are not good enough
const PRECISE_FN = { exp: 'exp_acc', sin: 'sin_acc' };
const C_FN = { exp: 'expf', sin: 'sinf', cos: 'cosf', sqrt: 'sqrtf', abs: 'fabsf', max: 'fmaxf', min: 'fminf' };
// geometry, in double precision (spot: the runtime's own, src/lang/geometry.js and runtime/include/resonant/geometry.hpp)
const JS_FN = { exp: 'Math.exp', sin: 'Math.sin', cos: 'Math.cos', sqrt: 'Math.sqrt', abs: 'Math.abs', max: 'Math.max', min: 'Math.min',
  atan2: 'Math.atan2', hypot: 'hypot', pow: 'Math.pow', floor: 'Math.floor', spot: 'spot' };
const CPP_FN = { exp: 'std::exp', sin: 'std::sin', cos: 'std::cos', sqrt: 'std::sqrt', abs: 'std::fabs', max: 'std::fmax', min: 'std::fmin',
  atan2: 'std::atan2', hypot: 'resonant::hypot', pow: 'std::pow', floor: 'std::floor', spot: 'resonant::spot' };

/**
 * target: 'wgsl' | 'c' (the update and its helpers, in float); 'js' | 'cpp' (geometry, in double)
 * names: { helperPrefix, slot, precise (sin and exp the kernels' own), near(dx, dy) -> the register that has the cell there } — slot suffix for per-cell GPU registers
 */
export function emit(ast, target, names = {}) {
  if (target === 'js' || target === 'cpp') return emitGeometry(ast, target, names);
  const W = target === 'wgsl';
  const sfx = names.slot ?? '';
  const ex = (e) => {
    switch (e.t) {
      case 'num': return W ? e.v : `${e.v}f`;
      case 'var': return e.name;
      // a ramped parameter: its value at the batch's start plus its change per step times the step (s)
      case 'param': return names.ramps?.includes(e.name) ? `(Q.${e.name} + Q.${e.name}_step * ${W ? 'f32(s)' : '(float)s'})` : `Q.${e.name}`;
      case 'U': return names.near?.(e.dx, e.dy) ?? `A[U+k${offsetExpr(e.dx, e.dy)}]`;
      case 'PREV': return names.prev ? `${names.prev}${sfx}` : 'A[V+k]';
      case 'F': return W ? `${fieldId(e.name, e.dx, e.dy)}${sfx}` : `F_${e.name}[k${offsetExpr(e.dx, e.dy)}]`;
      case 'C': return W ? `c_${e.name}${sfx}` : `C_${e.name}[k]`;
      case 'ext': return e.name;
      case 'call': return `${e.helper ? (names.helperPrefix || '') + e.fn : W ? (names.precise && PRECISE_FN[e.fn]) || e.fn : C_FN[e.fn]}(${e.args.map(ex).join(', ')})`;
      case 'neg': return `${e.op}(${ex(e.a)})`;
      case 'bin': return `(${ex(e.a)} ${e.op} ${ex(e.b)})`;
    }
    throw new Error('emit: unknown node ' + e.t);
  };
  const st = (s, ind) => {
    switch (s.t) {
      case 'decl': return `${ind}${W ? (s.mutable ? 'var' : 'let') : s.mutable ? 'float' : 'const float'} ${s.name} = ${ex(s.e)};`;
      case 'assign': {
        const lhs = s.target.kind === 'un' || s.target.kind === 'ud' ? s.target.kind : s.target.kind === 'carry' ? (W ? `c_${s.target.name}${sfx}` : `C_${s.target.name}[k]`) : s.target.name;
        return `${ind}${lhs} = ${ex(s.e)};`;
      }
      case 'if': return `${ind}if (${ex(s.cond)}) {\n${s.then.map((x) => st(x, ind + '  ')).join('\n')}\n${ind}}` +
        (s.els ? ` else {\n${s.els.map((x) => st(x, ind + '  ')).join('\n')}\n${ind}}` : '');
      case 'return': return `${ind}return ${ex(s.e)};`;
    }
    throw new Error('emit: unknown statement ' + s.t);
  };
  return ast.map((s) => st(s, names.indent || '')).join('\n');
}

// controls: the portable functions (src/engine/math.js, runtime/include/resonant/pmath.hpp), and ceil
const JS_CONTROL_FN = { ...JS_FN, exp: 'exp', sin: 'sin', cos: 'cos', pow: 'pow', ceil: 'Math.ceil' };
const CPP_CONTROL_FN = { ...CPP_FN, exp: 'resonant::pm::exp', sin: 'resonant::pm::sin', cos: 'resonant::pm::cos', pow: 'resonant::pm::pow', ceil: 'std::ceil' };

/** names: helperPrefix, indent; control (its built-ins: the portable functions); output(name) -> an output's lvalue */
function emitGeometry(ast, target, names) {
  const J = target === 'js', FN = names.control ? (J ? JS_CONTROL_FN : CPP_CONTROL_FN) : J ? JS_FN : CPP_FN;
  const ex = (e) => {
    switch (e.t) {
      case 'num': return e.v;
      case 'var': return e.name;
      case 'call': return `${e.helper ? (names.helperPrefix || '') + e.fn : FN[e.fn]}(${e.args.map(ex).join(', ')})`;
      case 'neg': return `${e.op}(${ex(e.a)})`;
      case 'bin': return `(${ex(e.a)} ${e.op} ${ex(e.b)})`;
    }
    throw new Error('emit: geometry has no ' + e.t);
  };
  const st = (s, ind) => {
    switch (s.t) {
      case 'decl': return `${ind}${J ? (s.mutable ? 'let' : 'const') : s.mutable ? 'double' : 'const double'} ${s.name} = ${ex(s.e)};`;
      case 'assign': return `${ind}${s.target.kind === 'output' ? names.output(s.target.name) : s.target.name} = ${ex(s.e)};`;
      case 'if': return `${ind}if (${ex(s.cond)}) {\n${s.then.map((x) => st(x, ind + '  ')).join('\n')}\n${ind}}` +
        (s.els ? ` else {\n${s.els.map((x) => st(x, ind + '  ')).join('\n')}\n${ind}}` : '');
      case 'return': return `${ind}return ${ex(s.e)};`;
    }
    throw new Error('emit: geometry has no ' + s.t);
  };
  return ast.map((s) => st(s, names.indent || '')).join('\n');
}

/** All distinct (field, dx, dy) references in an AST. */
export function fieldRefs(ast) {
  const out = new Map();
  const walk = (n) => {
    if (!n || typeof n !== 'object') return;
    if (Array.isArray(n)) return n.forEach(walk);
    if (n.t === 'F') out.set(`${n.name}|${n.dx}|${n.dy}`, { name: n.name, dx: n.dx, dy: n.dy });
    for (const k of Object.keys(n)) if (typeof n[k] === 'object') walk(n[k]);
  };
  walk(ast);
  return [...out.values()];
}

/** Parse and check an instrument's update and helpers. Throws LangError with the instrument name. */
export function compileInstrument(spec) {
  const helpers = Object.fromEntries((spec.helpers || []).map((h) => [h.name, h.args.length]));
  const base = { params: spec.params, fields: spec.fields, carries: spec.carries, helpers };
  const helperAsts = (spec.helpers || []).map((h) => ({
    ...h, ast: parse(h.body, { ...base, helpers: {}, mode: 'helper', args: h.args, where: `${spec.name} helper ${h.name}` }),
  }));
  const update = parse(spec.update, { ...base, mode: 'update', where: `${spec.name} update` });
  return { update, helpers: helperAsts, fieldRefs: fieldRefs(update) };
}
