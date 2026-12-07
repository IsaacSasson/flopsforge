// Parser for the Python subset used in ML notebooks: assignments, calls, literals,
// comprehensions, imports, and the block structure of def/for/if/with/try.
// Every node keeps [start, end) offsets into the cell source so code can be quoted back.

import { tokenize, splitFString, PySyntaxError } from './tokenizer.js';

const COMPARE_OPS = new Set(['<', '>', '==', '>=', '<=', '!=', 'in', 'not in', 'is', 'is not']);
const BIN_BP = {
  '|': 7, '^': 8, '&': 9, '<<': 10, '>>': 10,
  '+': 11, '-': 11, '*': 12, '/': 12, '//': 12, '%': 12, '@': 12,
};
const COMPOUND = new Set(['def', 'for', 'if', 'elif', 'else', 'while', 'with', 'try', 'except', 'finally', 'class', 'async']);

class TokenStream {
  constructor(tokens, src) {
    this.t = tokens;
    this.i = 0;
    this.src = src;
  }
  peek(k = 0) { return this.t[this.i + k]; }
  next() { return this.t[this.i++]; }
  atEnd() { return this.i >= this.t.length; }
  isOp(v, k = 0) { const x = this.t[this.i + k]; return !!x && x.type === 'op' && x.value === v; }
  isName(v, k = 0) { const x = this.t[this.i + k]; return !!x && x.type === 'name' && x.value === v; }
  expectOp(v) {
    const x = this.next();
    if (!x || x.type !== 'op' || x.value !== v) {
      throw new PySyntaxError(`expected '${v}'`, x ? x.start : (this.t.length ? this.t[this.t.length - 1].end : 0));
    }
    return x;
  }
  lastEnd() { return this.i > 0 ? this.t[this.i - 1].end : 0; }
}

// ---------- expressions ----------

function parseExpr(ts, minBP = 0) {
  let left = parsePrefix(ts);
  for (;;) {
    const tok = ts.peek();
    if (!tok) break;

    // postfix: call, subscript, attribute
    if (tok.type === 'op' && (tok.value === '(' || tok.value === '[' || tok.value === '.')) {
      if (16 < minBP) break;
      left = parsePostfix(ts, left);
      continue;
    }
    if (tok.type === 'op' && tok.value === '**') {
      if (14 < minBP) break;
      ts.next();
      const right = parseExpr(ts, 13); // right-assoc, allows unary on the right
      left = node('BinOp', left.start, right.end, { op: '**', left, right });
      continue;
    }
    if (tok.type === 'op' && BIN_BP[tok.value] !== undefined) {
      const bp = BIN_BP[tok.value];
      if (bp < minBP) break;
      ts.next();
      const right = parseExpr(ts, bp + 1);
      left = node('BinOp', left.start, right.end, { op: tok.value, left, right });
      continue;
    }
    // comparisons (chained)
    const cmp = peekCompare(ts);
    if (cmp) {
      if (6 < minBP) break;
      const ops = [];
      const comparators = [];
      let c;
      while ((c = peekCompare(ts))) {
        for (let k = 0; k < c.width; k++) ts.next();
        ops.push(c.op);
        comparators.push(parseExpr(ts, 7));
      }
      left = node('Compare', left.start, comparators[comparators.length - 1].end, { left, ops, comparators });
      continue;
    }
    if (tok.type === 'name' && (tok.value === 'and' || tok.value === 'or')) {
      const bp = tok.value === 'or' ? 3 : 4;
      if (bp < minBP) break;
      ts.next();
      const right = parseExpr(ts, bp + 1);
      left = node('BoolOp', left.start, right.end, { op: tok.value, left, right });
      continue;
    }
    if (tok.type === 'name' && tok.value === 'if') {
      // ternary; must not swallow the `if` of a comprehension (callers use minBP >= 3 there)
      if (2 < minBP) break;
      ts.next();
      const test = parseExpr(ts, 3);
      if (!ts.isName('else')) throw new PySyntaxError("expected 'else'", ts.lastEnd());
      ts.next();
      const orelse = parseExpr(ts, 2);
      left = node('IfExp', left.start, orelse.end, { test, body: left, orelse });
      continue;
    }
    if (tok.type === 'op' && tok.value === ':=') {
      if (1 < minBP) break;
      ts.next();
      const value = parseExpr(ts, 1);
      left = node('NamedExpr', left.start, value.end, { target: left, value });
      continue;
    }
    break;
  }
  return left;
}

function peekCompare(ts) {
  const a = ts.peek();
  if (!a) return null;
  if (a.type === 'op' && COMPARE_OPS.has(a.value)) return { op: a.value, width: 1 };
  if (a.type === 'name' && a.value === 'in') return { op: 'in', width: 1 };
  if (a.type === 'name' && a.value === 'not' && ts.isName('in', 1)) return { op: 'not in', width: 2 };
  if (a.type === 'name' && a.value === 'is') {
    if (ts.isName('not', 1)) return { op: 'is not', width: 2 };
    return { op: 'is', width: 1 };
  }
  return null;
}

function parsePrefix(ts) {
  const tok = ts.next();
  if (!tok) throw new PySyntaxError('unexpected end of expression', ts.lastEnd());
  if (tok.type === 'number') return node('Num', tok.start, tok.end, { value: tok.value });
  if (tok.type === 'string') return parseStrings(ts, tok);
  if (tok.type === 'name') {
    switch (tok.value) {
      case 'None': return node('Const', tok.start, tok.end, { value: null });
      case 'True': return node('Const', tok.start, tok.end, { value: true });
      case 'False': return node('Const', tok.start, tok.end, { value: false });
      case 'not': {
        const operand = parseExpr(ts, 5);
        return node('UnaryOp', tok.start, operand.end, { op: 'not', operand });
      }
      case 'lambda': {
        while (!ts.atEnd() && !ts.isOp(':')) ts.next();
        ts.expectOp(':');
        const body = parseExpr(ts, 2);
        return node('Lambda', tok.start, body.end, { body });
      }
      case 'await': {
        const operand = parseExpr(ts, 15);
        return operand;
      }
      case 'yield': {
        const value = ts.atEnd() ? null : parseTestList(ts);
        return node('Unknown', tok.start, value ? value.end : tok.end, {});
      }
      default:
        return node('Name', tok.start, tok.end, { id: tok.value });
    }
  }
  if (tok.type === 'op') {
    switch (tok.value) {
      case '-': case '+': case '~': {
        const operand = parseExpr(ts, 13);
        return node('UnaryOp', tok.start, operand.end, { op: tok.value, operand });
      }
      case '*': {
        const value = parseExpr(ts, 7);
        return node('Starred', tok.start, value.end, { value });
      }
      case '**': {
        const value = parseExpr(ts, 7);
        return node('DoubleStarred', tok.start, value.end, { value });
      }
      case '...': return node('Const', tok.start, tok.end, { value: '...' });
      case '(': return parseParen(ts, tok);
      case '[': return parseBracket(ts, tok);
      case '{': return parseBrace(ts, tok);
      default:
        throw new PySyntaxError(`unexpected '${tok.value}'`, tok.start);
    }
  }
  throw new PySyntaxError('unexpected token', tok.start);
}

function parseStrings(ts, first) {
  const toks = [first];
  while (ts.peek() && ts.peek().type === 'string') toks.push(ts.next());
  const last = toks[toks.length - 1];
  const anyF = toks.some(t => t.fstring);
  if (!anyF) {
    return node('Str', first.start, last.end, { value: toks.map(t => t.value).join('') });
  }
  // f-string: build parts with parsed expressions
  const parts = [];
  for (const t of toks) {
    if (!t.fstring) {
      parts.push({ kind: 'lit', text: t.value });
      continue;
    }
    for (const p of splitFString(t.value)) {
      if (p.kind === 'lit') parts.push(p);
      else {
        let expr = null;
        try { expr = parseExpressionText(p.text); } catch { expr = null; }
        parts.push({ kind: 'expr', text: p.text.trim(), format: p.format, selfDoc: p.selfDoc, expr });
      }
    }
  }
  return node('Str', first.start, last.end, { value: null, fstring: true, parts });
}

function parseParen(ts, open) {
  if (ts.isOp(')')) {
    const close = ts.next();
    return node('Tuple', open.start, close.end, { elts: [] });
  }
  const first = parseExpr(ts, 0);
  if (ts.isName('for') || ts.isName('async')) {
    const generators = parseComprehensionClauses(ts);
    const close = ts.expectOp(')');
    return node('Comp', open.start, close.end, { kind: 'gen', elt: first, generators });
  }
  if (ts.isOp(')')) {
    const close = ts.next();
    first.parens = true;
    return { ...first, start: open.start, end: close.end, parens: true };
  }
  const elts = [first];
  while (ts.isOp(',')) {
    ts.next();
    if (ts.isOp(')')) break;
    elts.push(parseExpr(ts, 0));
  }
  const close = ts.expectOp(')');
  return node('Tuple', open.start, close.end, { elts });
}

function parseBracket(ts, open) {
  if (ts.isOp(']')) {
    const close = ts.next();
    return node('List', open.start, close.end, { elts: [] });
  }
  const first = parseExpr(ts, 0);
  if (ts.isName('for') || ts.isName('async')) {
    const generators = parseComprehensionClauses(ts);
    const close = ts.expectOp(']');
    return node('Comp', open.start, close.end, { kind: 'list', elt: first, generators });
  }
  const elts = [first];
  while (ts.isOp(',')) {
    ts.next();
    if (ts.isOp(']')) break;
    elts.push(parseExpr(ts, 0));
  }
  const close = ts.expectOp(']');
  return node('List', open.start, close.end, { elts });
}

function parseBrace(ts, open) {
  if (ts.isOp('}')) {
    const close = ts.next();
    return node('Dict', open.start, close.end, { keys: [], values: [] });
  }
  // dict with leading **spread
  if (ts.isOp('**')) {
    return parseDictRest(ts, open, null, null);
  }
  const first = parseExpr(ts, 0);
  if (ts.isOp(':')) {
    ts.next();
    const value = parseExpr(ts, 0);
    if (ts.isName('for') || ts.isName('async')) {
      const generators = parseComprehensionClauses(ts);
      const close = ts.expectOp('}');
      return node('DictComp', open.start, close.end, { key: first, value, generators });
    }
    return parseDictRest(ts, open, first, value);
  }
  if (ts.isName('for') || ts.isName('async')) {
    const generators = parseComprehensionClauses(ts);
    const close = ts.expectOp('}');
    return node('Comp', open.start, close.end, { kind: 'set', elt: first, generators });
  }
  const elts = [first];
  while (ts.isOp(',')) {
    ts.next();
    if (ts.isOp('}')) break;
    elts.push(parseExpr(ts, 0));
  }
  const close = ts.expectOp('}');
  return node('Set', open.start, close.end, { elts });
}

function parseDictRest(ts, open, firstKey, firstValue) {
  const keys = [];
  const values = [];
  if (firstKey) {
    keys.push(firstKey);
    values.push(firstValue);
    if (ts.isOp(',')) ts.next();
  }
  while (!ts.isOp('}')) {
    if (ts.atEnd()) throw new PySyntaxError("expected '}'", ts.lastEnd());
    if (ts.isOp('**')) {
      ts.next();
      keys.push(null);
      values.push(parseExpr(ts, 7));
    } else {
      const k = parseExpr(ts, 0);
      ts.expectOp(':');
      keys.push(k);
      values.push(parseExpr(ts, 0));
    }
    if (ts.isOp(',')) ts.next();
    else break;
  }
  const close = ts.expectOp('}');
  return node('Dict', open.start, close.end, { keys, values });
}

function parseComprehensionClauses(ts) {
  const generators = [];
  while (ts.isName('for') || ts.isName('async')) {
    if (ts.isName('async')) ts.next();
    ts.next(); // for
    const target = parseTargetList(ts);
    if (!ts.isName('in')) throw new PySyntaxError("expected 'in'", ts.lastEnd());
    ts.next();
    const iter = parseExpr(ts, 3);
    const ifs = [];
    while (ts.isName('if')) {
      ts.next();
      ifs.push(parseExpr(ts, 3));
    }
    generators.push({ target, iter, ifs });
  }
  return generators;
}

// targets of for-loops/comprehensions: names, attribute/subscript, tuples; stops before `in`
function parseTargetList(ts) {
  const first = parseExpr(ts, 7);
  if (!ts.isOp(',')) return first;
  const elts = [first];
  while (ts.isOp(',')) {
    ts.next();
    if (ts.isName('in') || ts.isOp('=')) break;
    elts.push(parseExpr(ts, 7));
  }
  return node('Tuple', first.start, elts[elts.length - 1].end, { elts });
}

function parsePostfix(ts, left) {
  const tok = ts.next();
  if (tok.value === '.') {
    const name = ts.next();
    if (!name || name.type !== 'name') throw new PySyntaxError('expected attribute name', tok.end);
    return node('Attribute', left.start, name.end, { value: left, attr: name.value });
  }
  if (tok.value === '(') {
    const args = [];
    while (!ts.isOp(')')) {
      if (ts.atEnd()) throw new PySyntaxError("expected ')'", ts.lastEnd());
      if (ts.isOp('*') || ts.isOp('**')) {
        const star = ts.next().value === '*' ? 1 : 2;
        const value = parseExpr(ts, 0);
        args.push({ name: null, value, star });
      } else if (ts.peek().type === 'name' && ts.isOp('=', 1)) {
        const name = ts.next().value;
        ts.next(); // =
        const value = parseExpr(ts, 0);
        args.push({ name, value, star: 0 });
      } else {
        let value = parseExpr(ts, 0);
        if (ts.isName('for') || ts.isName('async')) {
          const generators = parseComprehensionClauses(ts);
          value = node('Comp', value.start, ts.lastEnd(), { kind: 'gen', elt: value, generators });
        }
        args.push({ name: null, value, star: 0 });
      }
      if (ts.isOp(',')) ts.next();
      else break;
    }
    const close = ts.expectOp(')');
    return node('Call', left.start, close.end, { func: left, args });
  }
  // subscript
  const items = [];
  while (!ts.isOp(']')) {
    if (ts.atEnd()) throw new PySyntaxError("expected ']'", ts.lastEnd());
    items.push(parseSliceItem(ts));
    if (ts.isOp(',')) ts.next();
    else break;
  }
  const close = ts.expectOp(']');
  const index = items.length === 1 ? items[0] : node('Tuple', tok.start, close.end, { elts: items });
  return node('Subscript', left.start, close.end, { value: left, index });
}

function parseSliceItem(ts) {
  const start = ts.peek().start;
  let lower = null, upper = null, step = null;
  if (!ts.isOp(':')) {
    lower = parseExpr(ts, 0);
    if (!ts.isOp(':')) return lower;
  }
  ts.next(); // :
  if (!ts.isOp(']') && !ts.isOp(',') && !ts.isOp(':')) upper = parseExpr(ts, 0);
  if (ts.isOp(':')) {
    ts.next();
    if (!ts.isOp(']') && !ts.isOp(',')) step = parseExpr(ts, 0);
  }
  return node('Slice', start, ts.lastEnd(), { lower, upper, step });
}

// comma-separated expressions at statement level -> Tuple when more than one
function parseTestList(ts) {
  const first = parseExpr(ts, 0);
  if (!ts.isOp(',')) return first;
  const elts = [first];
  while (ts.isOp(',')) {
    ts.next();
    if (ts.atEnd() || ts.isOp('=') || ts.isOp(':') || ts.isOp(';')) break;
    elts.push(parseExpr(ts, 0));
  }
  return node('Tuple', first.start, elts[elts.length - 1].end, { elts });
}

function node(type, start, end, props) {
  return { type, start, end, ...props };
}

// Parses a standalone expression string (used for f-string fields). Offsets are relative to the text.
export function parseExpressionText(text) {
  const lines = tokenize(text);
  const toks = lines.flatMap(l => l.tokens);
  const ts = new TokenStream(toks, text);
  const e = parseTestList(ts);
  return e;
}

// ---------- statements ----------

function parseSimpleStatements(tokens, src) {
  // split on top-level ';'
  const groups = [];
  let cur = [];
  let depth = 0;
  for (const t of tokens) {
    if (t.type === 'op') {
      if (t.value === '(' || t.value === '[' || t.value === '{') depth++;
      if (t.value === ')' || t.value === ']' || t.value === '}') depth--;
      if (t.value === ';' && depth === 0) {
        if (cur.length) groups.push(cur);
        cur = [];
        continue;
      }
    }
    cur.push(t);
  }
  if (cur.length) groups.push(cur);
  return groups.map(g => parseSimpleStatement(g, src));
}

function parseSimpleStatement(tokens, src) {
  const start = tokens[0].start;
  const end = tokens[tokens.length - 1].end;
  const head = tokens[0];
  try {
    if (head.type === 'name') {
      switch (head.value) {
        case 'import': return parseImport(tokens, start, end);
        case 'from': return parseFromImport(tokens, start, end);
        case 'return': {
          const ts = new TokenStream(tokens.slice(1), src);
          const value = ts.atEnd() ? null : parseTestList(ts);
          return { type: 'Return', value, start, end };
        }
        case 'pass': case 'break': case 'continue': case 'global': case 'nonlocal':
        case 'del': case 'assert': case 'raise':
          return { type: 'Noop', start, end, keyword: head.value };
        default: break;
      }
    }
    const ts = new TokenStream(tokens, src);
    const first = parseTestList(ts);
    if (ts.atEnd()) return { type: 'Expr', value: first, start, end };
    const t = ts.peek();
    if (t.type === 'op' && t.value === '=') {
      const targets = [first];
      let value = null;
      while (ts.isOp('=')) {
        ts.next();
        const e = parseTestList(ts);
        if (ts.isOp('=')) targets.push(e);
        else value = e;
      }
      return { type: 'Assign', targets, value, start, end };
    }
    if (t.type === 'op' && /^(\+|-|\*|\/|\/\/|%|\*\*|@|&|\||\^|<<|>>)=$/.test(t.value)) {
      ts.next();
      const value = parseTestList(ts);
      return { type: 'AugAssign', target: first, op: t.value.slice(0, -1), value, start, end };
    }
    if (t.type === 'op' && t.value === ':') {
      // annotated assignment: x: int = 3
      ts.next();
      parseExpr(ts, 0);
      let value = null;
      if (ts.isOp('=')) {
        ts.next();
        value = parseTestList(ts);
      }
      return { type: 'Assign', targets: [first], value, start, end, annotated: true };
    }
    return { type: 'Unknown', start, end, reason: `unexpected '${t.value}'` };
  } catch (err) {
    return { type: 'Unknown', start, end, reason: err.message };
  }
}

function parseDotted(tokens, k) {
  const parts = [];
  while (k < tokens.length && tokens[k].type === 'name') {
    parts.push(tokens[k].value);
    if (tokens[k + 1] && tokens[k + 1].type === 'op' && tokens[k + 1].value === '.') k += 2;
    else { k += 1; break; }
  }
  return { name: parts.join('.'), k };
}

function parseImport(tokens, start, end) {
  const names = [];
  let k = 1;
  while (k < tokens.length) {
    const d = parseDotted(tokens, k);
    k = d.k;
    let asname = null;
    if (tokens[k] && tokens[k].type === 'name' && tokens[k].value === 'as') {
      asname = tokens[k + 1] ? tokens[k + 1].value : null;
      k += 2;
    }
    names.push({ name: d.name, asname });
    if (tokens[k] && tokens[k].type === 'op' && tokens[k].value === ',') k++;
    else break;
  }
  return { type: 'Import', names, start, end };
}

function parseFromImport(tokens, start, end) {
  let k = 1;
  let leading = '';
  while (tokens[k] && tokens[k].type === 'op' && (tokens[k].value === '.' || tokens[k].value === '...')) {
    leading += tokens[k].value;
    k++;
  }
  const d = parseDotted(tokens, k);
  k = d.k;
  if (!(tokens[k] && tokens[k].type === 'name' && tokens[k].value === 'import')) {
    return { type: 'Unknown', start, end, reason: 'bad from-import' };
  }
  k++;
  const names = [];
  while (k < tokens.length) {
    const t = tokens[k];
    if (t.type === 'op' && (t.value === '(' || t.value === ')' || t.value === ',')) { k++; continue; }
    if (t.type === 'op' && t.value === '*') { names.push({ name: '*', asname: null }); k++; continue; }
    if (t.type !== 'name') { k++; continue; }
    let asname = null;
    if (tokens[k + 1] && tokens[k + 1].type === 'name' && tokens[k + 1].value === 'as') {
      asname = tokens[k + 2] ? tokens[k + 2].value : null;
      names.push({ name: t.value, asname });
      k += 3;
    } else {
      names.push({ name: t.value, asname: null });
      k++;
    }
  }
  return { type: 'ImportFrom', module: leading + d.name, names, start, end };
}

// header line of a compound statement, without the trailing ':' and any inline body
function splitHeader(tokens) {
  let depth = 0;
  for (let k = 0; k < tokens.length; k++) {
    const t = tokens[k];
    if (t.type === 'op') {
      if (t.value === '(' || t.value === '[' || t.value === '{') depth++;
      else if (t.value === ')' || t.value === ']' || t.value === '}') depth--;
      else if (t.value === ':' && depth === 0) {
        // ignore the ':' of a lambda inside the header
        const isLambdaColon = tokens.slice(0, k).some((x, idx) => x.type === 'name' && x.value === 'lambda' && idx > 0 && tokens.slice(idx, k).every(y => !(y.type === 'op' && y.value === ':')));
        if (isLambdaColon) continue;
        return { head: tokens.slice(0, k), inline: tokens.slice(k + 1) };
      }
    }
  }
  return { head: tokens, inline: [] };
}

function parseHeader(kind, headTokens, src, isAsync) {
  const ts = new TokenStream(headTokens.slice(isAsync ? 2 : 1), src);
  switch (kind) {
    case 'def': {
      const nameTok = ts.next();
      const params = [];
      if (ts.isOp('(')) {
        ts.next();
        while (!ts.isOp(')') && !ts.atEnd()) {
          let star = 0;
          if (ts.isOp('*')) { ts.next(); star = 1; }
          else if (ts.isOp('**')) { ts.next(); star = 2; }
          if (ts.isOp(',')) { ts.next(); continue; } // bare *
          if (ts.isOp('/')) { ts.next(); if (ts.isOp(',')) ts.next(); continue; }
          const p = ts.next();
          let def = null;
          if (ts.isOp(':')) { ts.next(); parseExpr(ts, 0); }
          if (ts.isOp('=')) { ts.next(); def = parseExpr(ts, 0); }
          params.push({ name: p ? p.value : '_', default: def, star });
          if (ts.isOp(',')) ts.next();
        }
      }
      return { name: nameTok ? nameTok.value : '_', params };
    }
    case 'for': {
      const target = parseTargetList(ts);
      if (!ts.isName('in')) throw new PySyntaxError("expected 'in'", ts.lastEnd());
      ts.next();
      const iter = parseTestList(ts);
      return { target, iter };
    }
    case 'if': case 'elif': case 'while': {
      const test = ts.atEnd() ? null : parseExpr(ts, 0);
      return { test };
    }
    case 'with': {
      const items = [];
      while (!ts.atEnd()) {
        const ctx = parseExpr(ts, 0);
        let target = null;
        if (ts.isName('as')) { ts.next(); target = parseExpr(ts, 7); }
        items.push({ ctx, target });
        if (ts.isOp(',')) ts.next(); else break;
      }
      return { items };
    }
    case 'class': {
      const nameTok = ts.next();
      return { name: nameTok ? nameTok.value : '_' };
    }
    default:
      return {};
  }
}

// Builds a statement tree from logical lines using indentation.
function buildBlock(lines, idx, indent, src, out) {
  let i = idx;
  while (i < lines.length) {
    const line = lines[i];
    if (line.indent < indent) break;
    if (line.magic !== undefined) {
      out.push({ type: 'Magic', text: line.magic, start: line.start, end: line.end, lineNo: line.lineNo });
      i++;
      continue;
    }
    const toks = line.tokens;
    const head = toks[0];
    if (head.type === 'op' && head.value === '@') { i++; continue; } // decorator
    let kind = head.type === 'name' && COMPOUND.has(head.value) ? head.value : null;
    if (kind === 'async') {
      const second = toks[1];
      kind = second && second.type === 'name' && (second.value === 'def' || second.value === 'for' || second.value === 'with') ? 'async' : null;
    }
    if (!kind) {
      for (const s of parseSimpleStatements(toks, src)) {
        s.lineNo = line.lineNo;
        out.push(s);
      }
      i++;
      continue;
    }
    const realKind = kind === 'async' ? toks[1].value : kind;
    const { head: headToks, inline } = splitHeader(toks);
    let info;
    try {
      info = parseHeader(realKind, headToks, src, kind === 'async');
    } catch (err) {
      out.push({ type: 'Unknown', start: line.start, end: line.end, reason: err.message, lineNo: line.lineNo });
      i++;
      // skip the indented body
      while (i < lines.length && lines[i].indent > line.indent) i++;
      continue;
    }
    const body = [];
    if (inline.length) {
      for (const s of parseSimpleStatements(inline, src)) body.push(s);
      i++;
    } else {
      i++;
      const bodyIndent = i < lines.length ? lines[i].indent : line.indent + 1;
      if (bodyIndent > line.indent) i = buildBlock(lines, i, bodyIndent, src, body);
    }
    out.push({ type: 'Block', kind: realKind, ...info, body, start: line.start, end: line.end, lineNo: line.lineNo });
  }
  return i;
}

// Parses one cell. Returns { stmts, magics, error }
export function parseCell(src) {
  let lines;
  try {
    lines = tokenize(src);
  } catch (err) {
    return { stmts: [], error: err.message };
  }
  const stmts = [];
  try {
    const firstIndent = lines.length ? lines[0].indent : 0;
    buildBlock(lines, 0, firstIndent, src, stmts);
  } catch (err) {
    return { stmts, error: err.message };
  }
  return { stmts, error: null };
}

// Source text of a node
export function nodeText(src, n) {
  return n && n.start !== undefined ? src.slice(n.start, n.end) : '';
}
