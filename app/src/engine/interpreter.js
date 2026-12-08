// Symbolic interpreter for notebook code. It does not run Python; it follows the code far enough
// to know what will be trained, on how much data, and what the notebook printed about it.

import { parseCell, parseExpressionText } from './parser.js';
import { ESTIMATORS, SEARCHES, CV_FUNCS, SPLITTERS, DATASET_LOADERS, makePipelineNames } from './sklearn.js';
import { DATA_CHECK_MARKER, DATA_LINE } from './datacheck.js';
import {
  cellOutputs, OutputCursor, parseNumberText, parseShapeText, parseTimedelta, parseWallTime,
  parseFrameRepr, parseInfo, parseVerbose,
} from './outputs.js';

const MAX_ITEMS = 10000;
const MAX_LOOP = 500;
const MAX_CALL_DEPTH = 6;

class ReturnSignal {
  constructor(value) { this.value = value; }
}

const U = (why = '') => ({ t: 'unknown', why });
const is = (v, t) => v !== null && typeof v === 'object' && v.t === t;
const isNum = v => typeof v === 'number' && Number.isFinite(v);
const pyList = items => ({ t: 'list', items });
const pyTuple = items => ({ t: 'tuple', items });
const pyDict = (keys = [], values = []) => ({ t: 'dict', keys, values });

function dictGet(d, key) {
  const i = d.keys.findIndex(k => k === key);
  return i >= 0 ? d.values[i] : undefined;
}
function dictSet(d, key, value) {
  const i = d.keys.findIndex(k => k === key);
  if (i >= 0) d.values[i] = value;
  else { d.keys.push(key); d.values.push(value); }
}

function rangeItems(r) {
  const out = [];
  const { start, stop, step } = r;
  if (!step) return out;
  for (let x = start; step > 0 ? x < stop : x > stop; x += step) {
    out.push(x);
    if (out.length > MAX_ITEMS) return null;
  }
  return out;
}

export function iterItems(v) {
  if (v == null) return null;
  if (is(v, 'list') || is(v, 'tuple') || is(v, 'set')) return v.items;
  if (is(v, 'range')) return rangeItems(v);
  if (is(v, 'dict')) return v.keys.slice();
  if (is(v, 'dictview')) return v.items;
  if (is(v, 'frame') && v.columns) return v.columns.slice();
  return null;
}

// Python value -> plain JS (lists become arrays, dicts objects); estimators and dists pass through
export function toJS(v) {
  if (v === null || typeof v !== 'object') return v;
  if (is(v, 'list') || is(v, 'tuple') || is(v, 'set')) return v.items.map(toJS);
  if (is(v, 'range')) return (rangeItems(v) || []).slice();
  if (is(v, 'dict')) {
    const o = {};
    v.keys.forEach((k, i) => { o[String(k)] = toJS(v.values[i]); });
    return o;
  }
  return v;
}

function pyRepr(v) {
  if (v === null) return 'None';
  if (v === true) return 'True';
  if (v === false) return 'False';
  if (typeof v === 'string') return `'${v}'`;
  if (typeof v === 'number') return String(v);
  return '?';
}

function basename(path) {
  const s = String(path).split(/[?#]/)[0];
  return s.split(/[\\/]/).pop().toLowerCase();
}

export function interpretNotebook(cells) {
  const it = new Interpreter();
  for (const c of cells) it.runCell(c);
  return it.result();
}

class Interpreter {
  constructor() {
    this.globals = new Map();
    this.scopes = [this.globals];
    this.stmt = 0;
    this.searches = [];
    this.evaluations = []; // cross-validation helpers and standalone fits
    this.timings = [];
    this.issues = [];
    this.cellInfo = [];
    this.frameSeq = 0;
    this.searchSeq = 0;
    this.callDepth = 0;
    this.srcStack = [];
    this.cell = null;
  }

  result() {
    // the name a student can type in a new cell to reach each search (a helper's local `grid` is `rf` outside)
    for (const s of this.searches) {
      s.globalName = null;
      for (const [k, v] of this.globals) if (v === s) { s.globalName = k; if (k === s.varName) break; }
    }
    // The variable holding each fit's training data, for the data cell: the global bound to that very frame
    // (a helper function's parameter X is X_train outside), else the name the fit call starts with
    // a frame still bound to its first name at the end can be measured by that name anywhere after it's made
    for (const [k, v] of this.globals) if (is(v, 'frame') && v.boundAs === k) v.finalName = k;
    for (const ev of [...this.searches, ...this.evaluations].flatMap(s => s.fits || [])) {
      ev.xName = null;
      for (const [k, v] of this.globals) if (v === ev.X) { ev.xName = k; ev.xCell = v.cell; break; }
      const lead = !ev.xName && ev.xText ? /^[A-Za-z_]\w*/.exec(ev.xText) : null;
      const g = lead ? this.globals.get(lead[0]) : null;
      if (is(g, 'frame') || is(g, 'series')) { ev.xName = lead[0]; ev.xCell = g.cell ?? null; }
    }
    return {
      searches: this.searches,
      evaluations: this.evaluations,
      timings: this.timings,
      issues: this.issues,
      cells: this.cellInfo,
    };
  }

  get src() { return this.srcStack[this.srcStack.length - 1] || ''; }
  text(node) { return node && node.start !== undefined ? this.src.slice(node.start, node.end) : ''; }

  issue(kind, message, extra = {}) {
    this.issues.push({ kind, message, cell: this.cell ? this.cell.index : null, ...extra });
  }

  // ---------- cells ----------
  runCell(c) {
    const outs = cellOutputs(c.outputs);
    const executed = c.executionCount != null || (c.outputs && c.outputs.length > 0);
    this.cell = {
      index: c.index,
      displayIndex: c.displayIndex ?? c.index,
      src: c.source,
      outs,
      cursor: new OutputCursor(outs.stdout),
      resultIdx: 0,
      executed,
      firstStmt: this.stmt + 1,
      timedCell: false,
      interrupted: outs.errors.some(e => /KeyboardInterrupt/.test(e.ename)),
      errored: outs.errors.length > 0,
    };
    if (c.source.includes(DATA_CHECK_MARKER)) {
      this.readDataCheck(outs.stdout);
    } else {
      const parsed = parseCell(c.source);
      if (parsed.error) this.issue('parse', `Couldn't read part of this cell: ${parsed.error}`);
      this.srcStack.push(c.source);
      try {
        this.execBlock(parsed.stmts, true);
      } catch (err) {
        if (!(err instanceof ReturnSignal)) this.issue('internal', `Stopped reading this cell early (${err.message})`);
      } finally {
        this.srcStack.pop();
      }
    }
    this.cell.lastStmt = this.stmt;

    if (this.cell.timedCell) {
      const wall = parseWallTime(outs.stdout + '\n' + outs.stderr);
      if (wall != null) this.timings.push({ from: this.cell.firstStmt - 0.5, to: this.cell.lastStmt + 0.5, seconds: wall, cell: c.index, source: '%%time' });
    }
    const verbose = parseVerbose(outs.stdout);
    if (verbose.length) {
      const fitted = this.searches.filter(s => s.fits.some(f => f.cell === c.index));
      verbose.forEach((v, i) => { if (fitted[i]) fitted[i].verbose = v; });
    }
    this.cellInfo.push({
      index: c.index,
      displayIndex: this.cell.displayIndex,
      executed,
      executionCount: c.executionCount ?? null,
      interrupted: this.cell.interrupted,
      errored: this.cell.errored,
      errors: outs.errors,
      firstStmt: this.cell.firstStmt,
      lastStmt: this.cell.lastStmt,
    });
  }

  // ---------- statements ----------
  execBlock(stmts, topLevel = false) {
    let chainTaken = null; // for if/elif/else
    let prevKind = null;
    for (let i = 0; i < stmts.length; i++) {
      const s = stmts[i];
      const isLast = topLevel && i === stmts.length - 1;
      if (s.type === 'Block') {
        const k = s.kind;
        if (k === 'if') {
          const test = s.test ? this.truthy(this.evalExpr(s.test)) : null;
          const take = test !== false;
          if (take) this.execBlock(s.body);
          chainTaken = take;
        } else if (k === 'elif') {
          if (chainTaken === false) {
            const test = s.test ? this.truthy(this.evalExpr(s.test)) : null;
            if (test === true) { this.execBlock(s.body); chainTaken = true; }
          }
        } else if (k === 'else') {
          if (prevKind === 'try' || prevKind === 'except' || prevKind === 'for' || prevKind === 'while') this.execBlock(s.body);
          else if (chainTaken === false) this.execBlock(s.body);
        } else if (k === 'except') {
          // error handlers don't run on the normal path
        } else if (k === 'try' || k === 'finally' || k === 'while') {
          this.execBlock(s.body);
        } else if (k === 'with') {
          for (const item of s.items || []) {
            this.evalExpr(item.ctx);
            if (item.target) this.assign(item.target, U('with target'));
          }
          this.execBlock(s.body);
        } else if (k === 'for') {
          this.execFor(s);
        } else if (k === 'def') {
          this.setName(s.name, { t: 'func', name: s.name, params: s.params, body: s.body, src: this.src });
        } else if (k === 'class') {
          this.setName(s.name, U('class'));
        }
        if (k !== 'elif' && k !== 'else' && k !== 'if') chainTaken = null;
        prevKind = k;
        continue;
      }
      prevKind = null;
      chainTaken = null;
      this.execSimple(s, isLast);
    }
  }

  execFor(s) {
    const iterVal = this.evalExpr(s.iter);
    const items = iterItems(iterVal);
    if (!items) {
      this.assign(s.target, U('loop variable'));
      this.execBlock(s.body);
      return;
    }
    let count = 0;
    for (const item of items) {
      if (++count > MAX_LOOP) {
        this.issue('loop', 'Stopped following a long loop after 500 iterations');
        break;
      }
      this.assign(s.target, item);
      this.execBlock(s.body);
    }
  }

  execSimple(s, isLast) {
    this.stmt++;
    switch (s.type) {
      case 'Import':
        for (const n of s.names) {
          if (n.asname) this.setName(n.asname, { t: 'module', qual: n.name });
          else this.setName(n.name.split('.')[0], { t: 'module', qual: n.name.split('.')[0] });
        }
        return;
      case 'ImportFrom':
        for (const n of s.names) {
          if (n.name === '*') continue;
          const qual = `${s.module}.${n.name}`;
          this.setName(n.asname || n.name, SEARCHES[n.name] || ESTIMATORS[n.name] ? { t: 'ref', qual, name: n.name } : { t: 'module', qual, name: n.name });
        }
        return;
      case 'Assign': {
        const value = this.evalExpr(s.value);
        for (const target of s.targets) this.assign(target, value);
        if (is(value, 'search') && !value.varName && s.targets[0] && s.targets[0].type === 'Name') value.varName = s.targets[0].id;
        if (is(value, 'evaluation') && !value.varName && s.targets[0] && s.targets[0].type === 'Name') value.varName = s.targets[0].id;
        return;
      }
      case 'AugAssign': {
        const cur = this.evalExpr(s.target);
        const val = this.evalExpr(s.value);
        this.assign(s.target, this.binop(s.op, cur, val));
        return;
      }
      case 'Expr': {
        const value = this.evalExpr(s.value);
        if (isLast && !(s.value.type === 'Call' && this.isPrintCall(s.value))) this.matchDisplayResult(s.value, value, true);
        return;
      }
      case 'Return':
        throw new ReturnSignal(s.value ? this.evalExpr(s.value) : null);
      case 'Magic':
        this.execMagic(s);
        return;
      case 'Unknown':
        this.issue('parse', `Skipped a line it couldn't read (${s.reason})`, { text: this.src.slice(s.start, s.end).slice(0, 80) });
        return;
      default:
        return;
    }
  }

  execMagic(s) {
    const text = s.text;
    if (/^%%time\b/.test(text)) { this.cell.timedCell = true; return; }
    if (/^%%timeit\b/.test(text)) { this.issue('timeit', '%%timeit runs the cell many times, so its total time is much longer than one run'); return; }
    const m = /^%time\s+(.+)$/.exec(text);
    if (m) {
      // run the timed statement, then read the "Wall time" that follows
      const from = this.stmt;
      const parsed = parseCell(m[1]);
      this.srcStack.push(m[1]);
      try { this.execBlock(parsed.stmts); } finally { this.srcStack.pop(); }
      const rest = this.cell.cursor.text.slice(this.cell.cursor.pos);
      const wall = parseWallTime(rest);
      if (wall != null) this.timings.push({ from: from + 0.5, to: this.stmt + 0.5, seconds: wall, cell: this.cell.index, source: '%time' });
    }
  }

  // ---------- names and assignment ----------
  lookup(name) {
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      if (this.scopes[i].has(name)) return this.scopes[i].get(name);
    }
    return undefined;
  }

  setName(name, value) {
    this.scopes[this.scopes.length - 1].set(name, value);
    // the first global name a frame gets, for the data cell (which prints variables by name)
    if (this.scopes.length === 1 && is(value, 'frame') && !value.boundAs) value.boundAs = name;
  }

  // Text a new top-level cell can use for this argument. Inside a helper function the argument may be a
  // parameter (X instead of X_train), so look for the global bound to the same object.
  topLevelText(node, value) {
    if (!node) return null;
    if (this.scopes.length === 1) return this.text(node);
    if (node.type === 'Name' && this.scopes.slice(1).every(s => !s.has(node.id)) && this.globals.has(node.id)) return node.id;
    if (value && typeof value === 'object') for (const [k, v] of this.globals) if (v === value) return k;
    return null;
  }

  assign(target, value) {
    if (!target) return;
    switch (target.type) {
      case 'Name':
        this.setName(target.id, value);
        return;
      case 'Tuple':
      case 'List': {
        const items = iterItems(value);
        target.elts.forEach((el, i) => {
          if (el.type === 'Starred') {
            this.assign(el.value, items ? pyList(items.slice(i, items.length - (target.elts.length - 1 - i))) : U());
          } else {
            this.assign(el, items && i < items.length ? items[i] : U('unpacking'));
          }
        });
        return;
      }
      case 'Subscript': {
        const container = this.evalExpr(target.value);
        const key = this.evalExpr(target.index);
        if (is(container, 'dict') && (typeof key === 'string' || isNum(key))) dictSet(container, key, value);
        else if (is(container, 'list') && isNum(key) && key < container.items.length) container.items[key] = value;
        else if (is(container, 'frame')) {
          // df['new_col'] = ... adds a column
          if (typeof key === 'string' && container.columns && !container.columns.includes(key)) {
            container.columns = [...container.columns, key];
            container.cols = container.columns.length;
          } else if (typeof key === 'string' && !container.columns && isNum(container.cols)) {
            container.cols = null;
          }
        }
        return;
      }
      case 'Attribute': {
        const obj = this.evalExpr(target.value);
        if (is(obj, 'estimator')) obj.params[target.attr] = toJS(value);
        return;
      }
      default:
        return;
    }
  }

  truthy(v) {
    if (v === null || v === false || v === 0 || v === '') return false;
    if (v === true || (isNum(v) && v !== 0) || (typeof v === 'string' && v !== '')) return true;
    if (is(v, 'list') || is(v, 'tuple')) return v.items.length > 0;
    return null;
  }

  // ---------- expressions ----------
  evalExpr(node) {
    if (!node) return null;
    try {
      return this.evalNode(node);
    } catch (err) {
      if (err instanceof ReturnSignal) throw err;
      return U(`error: ${err.message}`);
    }
  }

  evalNode(node) {
    switch (node.type) {
      case 'Num': return node.value;
      case 'Str': return node.fstring ? this.fstringValue(node) : node.value;
      case 'Const': return node.value === '...' ? U('ellipsis') : node.value;
      case 'Name': return this.evalName(node.id);
      case 'List': return pyList(this.evalElts(node.elts));
      case 'Tuple': return pyTuple(this.evalElts(node.elts));
      case 'Set': return { t: 'set', items: this.evalElts(node.elts) };
      case 'Dict': {
        const d = pyDict();
        node.keys.forEach((k, i) => {
          const v = this.evalExpr(node.values[i]);
          if (k === null) {
            if (is(v, 'dict')) v.keys.forEach((kk, j) => dictSet(d, kk, v.values[j]));
          } else {
            const key = this.evalExpr(k);
            dictSet(d, typeof key === 'object' && key !== null ? this.text(k) : key, v);
          }
        });
        return d;
      }
      case 'Comp': return this.evalComp(node);
      case 'DictComp': return this.evalDictComp(node);
      case 'Attribute': return this.getAttr(this.evalExpr(node.value), node.attr, node);
      case 'Subscript': return this.subscript(this.evalExpr(node.value), node.index, node);
      case 'Call': return this.evalCall(node);
      case 'UnaryOp': {
        const v = this.evalExpr(node.operand);
        if (node.op === '-' && isNum(v)) return -v;
        if (node.op === '+' && isNum(v)) return v;
        if (node.op === 'not') { const t = this.truthy(v); return t === null ? U() : !t; }
        if (node.op === '-' && is(v, 'elapsed')) return { ...v, mult: -v.mult };
        return U('unary');
      }
      case 'BinOp': return this.binop(node.op, this.evalExpr(node.left), this.evalExpr(node.right));
      case 'BoolOp': {
        const l = this.evalExpr(node.left);
        const lt = this.truthy(l);
        if (node.op === 'and') return lt === false ? l : lt === true ? this.evalExpr(node.right) : U();
        return lt === true ? l : lt === false ? this.evalExpr(node.right) : U();
      }
      case 'Compare': return this.compare(node);
      case 'IfExp': {
        const t = this.truthy(this.evalExpr(node.test));
        if (t === true) return this.evalExpr(node.body);
        if (t === false) return this.evalExpr(node.orelse);
        return this.evalExpr(node.body);
      }
      case 'Starred': return this.evalExpr(node.value);
      case 'NamedExpr': {
        const v = this.evalExpr(node.value);
        this.assign(node.target, v);
        return v;
      }
      case 'Slice': return { t: 'slice', lower: this.evalExpr(node.lower), upper: this.evalExpr(node.upper), step: this.evalExpr(node.step) };
      case 'Lambda': return U('lambda');
      default: return U(node.type);
    }
  }

  evalElts(elts) {
    const out = [];
    for (const e of elts) {
      if (e.type === 'Starred') {
        const items = iterItems(this.evalExpr(e.value));
        if (items) out.push(...items);
        else out.push(U('starred'));
      } else out.push(this.evalExpr(e));
    }
    return out;
  }

  evalName(id) {
    const v = this.lookup(id);
    if (v !== undefined) return v;
    if (BUILTINS.has(id)) return { t: 'builtin', name: id };
    if (ESTIMATORS[id] || SEARCHES[id] || SPLITTERS[id] || CV_FUNCS[id] || DATASET_LOADERS[id] || id === 'Pipeline' || id === 'make_pipeline' || id === 'train_test_split') {
      return { t: 'ref', qual: id, name: id };
    }
    return U(`name ${id}`);
  }

  evalComp(node) {
    const out = [];
    const run = (gi) => {
      if (out.length > MAX_ITEMS) return false;
      if (gi === node.generators.length) {
        out.push(this.evalExpr(node.elt));
        return true;
      }
      const g = node.generators[gi];
      const items = iterItems(this.evalExpr(g.iter));
      if (!items) return false;
      for (const item of items) {
        this.assign(g.target, item);
        const ok = g.ifs.every(c => this.truthy(this.evalExpr(c)) !== false);
        if (ok && run(gi + 1) === false) return false;
      }
      return true;
    };
    const scope = new Map();
    this.scopes.push(scope);
    let ok;
    try { ok = run(0); } finally { this.scopes.pop(); }
    if (!ok) return U('comprehension');
    if (node.kind === 'set') return { t: 'set', items: out };
    return pyList(out);
  }

  evalDictComp(node) {
    const d = pyDict();
    const scope = new Map();
    this.scopes.push(scope);
    try {
      const g = node.generators[0];
      const items = iterItems(this.evalExpr(g.iter));
      if (!items) return U('dict comprehension');
      for (const item of items) {
        this.assign(g.target, item);
        if (g.ifs.every(c => this.truthy(this.evalExpr(c)) !== false)) dictSet(d, this.evalExpr(node.key), this.evalExpr(node.value));
      }
    } finally {
      this.scopes.pop();
    }
    return d;
  }

  fstringValue(node) {
    let s = '';
    for (const p of node.parts) {
      if (p.kind === 'lit') { s += p.text; continue; }
      const v = p.expr ? this.evalFieldExpr(p) : U();
      if (typeof v === 'string' && !p.format) s += v;
      else if (Number.isInteger(v) && !p.format) s += String(v);
      else return U('formatted string');
    }
    return s;
  }

  evalFieldExpr(part) {
    // f-string fields were parsed from their own text; evaluate with that text as the source
    this.srcStack.push(part.text);
    try { return this.evalExpr(part.expr); } finally { this.srcStack.pop(); }
  }

  binop(op, a, b) {
    if (isNum(a) && isNum(b)) {
      switch (op) {
        case '+': return a + b;
        case '-': return a - b;
        case '*': return a * b;
        case '/': return b === 0 ? U() : a / b;
        case '//': return b === 0 ? U() : Math.floor(a / b);
        case '%': return b === 0 ? U() : ((a % b) + b) % b;
        case '**': return a ** b;
        default: return U(op);
      }
    }
    // elapsed time arithmetic
    if (op === '-' && is(a, 'timer') && is(b, 'timer')) {
      return { t: 'elapsed', from: b.stmt, to: a.stmt, mult: a.unit === 'ns' ? 1e9 : 1, td: a.unit === 'datetime' };
    }
    if (is(a, 'elapsed') && isNum(b)) {
      if (op === '/') return { ...a, mult: a.mult / b };
      if (op === '*') return { ...a, mult: a.mult * b };
      if (op === '+' || op === '-') return a;
    }
    if (isNum(a) && is(b, 'elapsed') && op === '*') return { ...b, mult: b.mult * a };
    // element-wise arithmetic keeps an array's shape
    if (['+', '-', '*', '/', '//', '%', '**'].includes(op)) {
      if (is(a, 'frame') && (isNum(b) || is(b, 'frame') || is(b, 'series'))) return this.frameCopy(a);
      if (is(b, 'frame') && isNum(a)) return this.frameCopy(b);
      if (is(a, 'series') && (isNum(b) || is(b, 'series'))) return { ...a };
      if (is(b, 'series') && isNum(a)) return { ...b };
    }
    if (typeof a === 'string' && typeof b === 'string' && op === '+') return a + b;
    if ((is(a, 'list') || is(a, 'tuple')) && (is(b, 'list') || is(b, 'tuple')) && op === '+') return { t: a.t, items: [...a.items, ...b.items] };
    if (is(a, 'list') && isNum(b) && op === '*' && b >= 0 && a.items.length * b <= MAX_ITEMS) return pyList(Array.from({ length: b }, () => a.items).flat());
    if (typeof a === 'string' && op === '%') return U('formatted string');
    return U(`op ${op}`);
  }

  compare(node) {
    let left = this.evalExpr(node.left);
    for (let i = 0; i < node.ops.length; i++) {
      const right = this.evalExpr(node.comparators[i]);
      const op = node.ops[i];
      let r;
      const prim = v => v === null || typeof v !== 'object';
      if (prim(left) && prim(right)) {
        switch (op) {
          case '==': r = left === right; break;
          case '!=': r = left !== right; break;
          case '<': r = left < right; break;
          case '>': r = left > right; break;
          case '<=': r = left <= right; break;
          case '>=': r = left >= right; break;
          case 'is': r = left === right; break;
          case 'is not': r = left !== right; break;
          default: return U();
        }
      } else if (op === 'in' || op === 'not in') {
        const items = iterItems(right);
        if (!items || !prim(left)) return U();
        r = items.includes(left);
        if (op === 'not in') r = !r;
      } else return U();
      if (!r) return false;
      left = right;
    }
    return true;
  }

  // ---------- attributes and subscripts ----------
  getAttr(obj, attr, node) {
    if (is(obj, 'module')) {
      const qual = `${obj.qual}.${attr}`;
      return { t: SEARCHES[attr] || ESTIMATORS[attr] ? 'ref' : 'module', qual, name: attr };
    }
    if (is(obj, 'ref')) return { t: 'module', qual: `${obj.qual}.${attr}`, name: attr };
    if (is(obj, 'frame')) {
      switch (attr) {
        case 'shape': return isNum(obj.rows) && isNum(obj.cols) ? pyTuple([obj.rows, obj.cols]) : { t: 'shapeof', of: obj };
        case 'columns': return obj.columns ? pyList(obj.columns.slice()) : U('columns');
        case 'values': return this.frameCopy(obj);
        case 'T': return this.frame(obj.cols, obj.rows, null, obj);
        case 'iloc': case 'loc': return { t: 'indexer', of: obj, kind: attr };
        default:
          if (obj.columns && obj.columns.includes(attr)) return { t: 'series', rows: obj.rows };
          return { t: 'bound', obj, attr };
      }
    }
    if (is(obj, 'series')) {
      if (attr === 'shape') return isNum(obj.rows) ? pyTuple([obj.rows]) : U();
      if (attr === 'values') return obj;
      return { t: 'bound', obj, attr };
    }
    if (is(obj, 'search')) {
      if (attr === 'best_estimator_') return { t: 'fitted', of: obj };
      if (attr === 'best_params_' || attr === 'best_score_' || attr === 'cv_results_' || attr === 'best_index_' || attr === 'refit_time_') return { t: 'searchattr', search: obj, attr };
      return { t: 'bound', obj, attr };
    }
    if (is(obj, 'bunch')) {
      if (attr === 'data') return obj.data;
      if (attr === 'target') return obj.target;
      if (attr === 'frame') return obj.frameAll || obj.data;
      return U('bunch attribute');
    }
    if (is(obj, 'pipeline') && attr === 'named_steps') return { t: 'namedsteps', of: obj };
    if (is(obj, 'estimator') && Object.prototype.hasOwnProperty.call(obj.params, attr)) return obj.params[attr];
    if (is(obj, 'elapsed') && attr === 'total_seconds') return { t: 'bound', obj, attr };
    if (obj === null || typeof obj !== 'object' || is(obj, 'unknown')) {
      if (typeof obj === 'string' || is(obj, 'list') || is(obj, 'dict')) return { t: 'bound', obj, attr };
      return { t: 'bound', obj, attr };
    }
    return { t: 'bound', obj, attr };
  }

  subscript(obj, indexNode, node) {
    const idx = this.evalExpr(indexNode);
    if (is(obj, 'list') || is(obj, 'tuple')) {
      if (isNum(idx)) {
        const i = idx < 0 ? obj.items.length + idx : idx;
        return i >= 0 && i < obj.items.length ? obj.items[i] : U('index');
      }
      if (is(idx, 'slice')) return { t: obj.t, items: sliceItems(obj.items, idx) };
      return U('index');
    }
    if (is(obj, 'dict')) {
      const v = dictGet(obj, idx);
      return v === undefined ? U('key') : v;
    }
    if (is(obj, 'namedsteps')) {
      const st = obj.of.steps.find(s => s.name === idx);
      return st ? st.model : U('step');
    }
    if (is(obj, 'range') && isNum(idx)) {
      const items = rangeItems(obj);
      return items && items[idx < 0 ? items.length + idx : idx] !== undefined ? items[idx < 0 ? items.length + idx : idx] : U();
    }
    if (is(obj, 'frame')) {
      if (typeof idx === 'string') return { t: 'series', rows: obj.rows, column: idx };
      if (is(idx, 'list')) {
        const names = idx.items.filter(x => typeof x === 'string');
        return this.frame(obj.rows, names.length, names.length === idx.items.length ? names : null, obj);
      }
      if (is(idx, 'slice')) {
        const rows = isNum(obj.rows) ? sliceCount(obj.rows, idx) : isNum(idx.upper) && idx.upper > 0 && !isNum(idx.lower) ? idx.upper : null;
        return isNum(idx.lower) || isNum(idx.upper) ? this.sampleOf(obj, rows) : this.frame(rows, obj.cols, obj.columns, obj);
      }
      return this.frame(null, obj.cols, obj.columns, obj); // boolean filter
    }
    if (is(obj, 'indexer')) return this.indexerSubscript(obj, idx, indexNode);
    // x[:, np.newaxis] / x[:, None] turns a 1-D array into one column
    if (is(obj, 'series') && is(idx, 'tuple') && idx.items.length === 2 && is(idx.items[0], 'slice')) return this.frame(obj.rows, 1, null, obj);
    if (is(obj, 'series') && is(idx, 'slice')) return { ...obj, rows: isNum(obj.rows) ? sliceCount(obj.rows, idx) : null };
    if (is(obj, 'shapeof')) {
      if (idx === 0) return { t: 'dim', of: obj.of, axis: 0 };
      if (idx === 1) return { t: 'dim', of: obj.of, axis: 1 };
    }
    if (is(obj, 'searchattr') && obj.attr === 'cv_results_') return U('cv_results_');
    return U('subscript');
  }

  indexerSubscript(ix, idx, indexNode) {
    const fr = ix.of;
    let rowSel = idx;
    let colSel = null;
    if (is(idx, 'tuple') && idx.items.length === 2) {
      rowSel = idx.items[0];
      colSel = idx.items[1];
    }
    let rows = fr.rows;
    const rowSlice = is(rowSel, 'slice') && (isNum(rowSel.lower) || isNum(rowSel.upper));
    if (is(rowSel, 'slice') && isNum(fr.rows)) rows = sliceCount(fr.rows, rowSel);
    else if (rowSlice && isNum(rowSel.upper) && rowSel.upper > 0 && !isNum(rowSel.lower)) rows = rowSel.upper;
    else if (isNum(rowSel)) return { t: 'series', rows: fr.cols };
    else if (!is(rowSel, 'slice')) rows = null;
    if (colSel === null) return rowSlice ? this.sampleOf(fr, rows) : this.frame(rows, fr.cols, fr.columns, fr);
    if (isNum(colSel) || typeof colSel === 'string') return { t: 'series', rows };
    if (is(colSel, 'slice')) {
      if (ix.kind === 'iloc' && isNum(fr.cols)) {
        const cols = sliceCount(fr.cols, colSel);
        const names = fr.columns ? sliceItems(fr.columns, colSel) : null;
        return this.frame(rows, cols, names, fr);
      }
      return this.frame(rows, null, null, fr);
    }
    if (is(colSel, 'list')) {
      const names = colSel.items.every(x => typeof x === 'string') ? colSel.items : null;
      return this.frame(rows, colSel.items.length, names, fr);
    }
    return this.frame(rows, null, null, fr);
  }

  // ---------- calls ----------
  isPrintCall(node) {
    return node.func.type === 'Name' && node.func.id === 'print' && !this.lookup('print');
  }

  evalArgs(node) {
    const args = [];
    const kwargs = {};
    const argNodes = [];
    const kwNodes = {};
    for (const a of node.args) {
      if (a.star === 1) {
        const items = iterItems(this.evalExpr(a.value));
        if (items) args.push(...items);
        continue;
      }
      if (a.star === 2) {
        const d = this.evalExpr(a.value);
        if (is(d, 'dict')) d.keys.forEach((k, i) => { kwargs[String(k)] = d.values[i]; });
        continue;
      }
      const v = this.evalExpr(a.value);
      if (a.name) { kwargs[a.name] = v; kwNodes[a.name] = a.value; }
      else { args.push(v); argNodes.push(a.value); }
    }
    return { args, kwargs, argNodes, kwNodes };
  }

  evalCall(node) {
    if (this.isPrintCall(node)) {
      this.handlePrint(node);
      return null;
    }
    const fn = this.evalExpr(node.func);
    const { args, kwargs, argNodes, kwNodes } = this.evalArgs(node);
    const call = { node, args, kwargs, argNodes, kwNodes };

    if (is(fn, 'builtin')) return this.callBuiltin(fn.name, call);
    if (is(fn, 'ref') || is(fn, 'module')) return this.callLibrary(fn, call);
    if (is(fn, 'func')) return this.callUser(fn, call);
    if (is(fn, 'bound')) return this.callMethod(fn.obj, fn.attr, call);
    return U('call');
  }

  callUser(fn, call) {
    if (this.callDepth >= MAX_CALL_DEPTH) return U('deep call');
    const scope = new Map();
    let pos = 0;
    for (const p of fn.params) {
      if (p.star === 1) { scope.set(p.name, pyTuple(call.args.slice(pos))); pos = call.args.length; continue; }
      if (p.star === 2) { scope.set(p.name, pyDict(Object.keys(call.kwargs), Object.values(call.kwargs))); continue; }
      if (Object.prototype.hasOwnProperty.call(call.kwargs, p.name)) scope.set(p.name, call.kwargs[p.name]);
      else if (pos < call.args.length) scope.set(p.name, call.args[pos++]);
      else if (p.default) {
        this.srcStack.push(fn.src);
        try { scope.set(p.name, this.evalExpr(p.default)); } finally { this.srcStack.pop(); }
      } else scope.set(p.name, U('missing argument'));
    }
    this.scopes.push(scope);
    this.srcStack.push(fn.src);
    this.callDepth++;
    let ret = null;
    try {
      this.execBlock(fn.body);
    } catch (err) {
      if (err instanceof ReturnSignal) ret = err.value;
      else throw err;
    } finally {
      this.callDepth--;
      this.srcStack.pop();
      this.scopes.pop();
    }
    return ret;
  }

  callBuiltin(name, call) {
    const { args, kwargs } = call;
    const a0 = args[0];
    switch (name) {
      case 'range': {
        const nums = args.map(x => (isNum(x) ? x : null));
        if (nums.some(x => x === null) || !nums.length) return U('range');
        if (nums.length === 1) return { t: 'range', start: 0, stop: nums[0], step: 1 };
        return { t: 'range', start: nums[0], stop: nums[1], step: nums[2] ?? 1 };
      }
      case 'list': case 'tuple': case 'sorted': case 'set': {
        if (!args.length) return name === 'tuple' ? pyTuple([]) : pyList([]);
        const items = iterItems(a0);
        if (!items) return U(name);
        let out = items.slice();
        if (name === 'sorted') out.sort((x, y) => (x > y ? 1 : x < y ? -1 : 0));
        return name === 'tuple' ? pyTuple(out) : name === 'set' ? { t: 'set', items: [...new Set(out)] } : pyList(out);
      }
      case 'reversed': {
        const items = iterItems(a0);
        return items ? pyList(items.slice().reverse()) : U();
      }
      case 'dict': {
        const d = is(a0, 'dict') ? pyDict(a0.keys.slice(), a0.values.slice()) : pyDict();
        Object.entries(kwargs).forEach(([k, v]) => dictSet(d, k, v));
        return d;
      }
      case 'len': {
        if (is(a0, 'frame') || is(a0, 'series')) return isNum(a0.rows) ? a0.rows : { t: 'dim', of: a0, axis: 0 };
        const items = iterItems(a0);
        if (items) return items.length;
        if (typeof a0 === 'string') return a0.length;
        return U('len');
      }
      case 'int': return isNum(a0) ? Math.trunc(a0) : typeof a0 === 'string' && /^-?\d+$/.test(a0.trim()) ? Number(a0) : is(a0, 'elapsed') ? a0 : U();
      case 'float': return isNum(a0) ? a0 : typeof a0 === 'string' && Number.isFinite(Number(a0)) ? Number(a0) : is(a0, 'elapsed') ? a0 : U();
      case 'round': {
        if (is(a0, 'elapsed')) return a0;
        if (!isNum(a0)) return U();
        const nd = isNum(args[1]) ? args[1] : 0;
        const f = 10 ** nd;
        return Math.round(a0 * f) / f;
      }
      case 'abs': return isNum(a0) ? Math.abs(a0) : is(a0, 'elapsed') ? a0 : U();
      case 'min': case 'max': case 'sum': {
        const items = args.length === 1 ? iterItems(a0) : args;
        if (!items || !items.every(isNum)) return U();
        if (name === 'sum') return items.reduce((x, y) => x + y, 0);
        return name === 'min' ? Math.min(...items) : Math.max(...items);
      }
      case 'str': return typeof a0 === 'string' ? a0 : Number.isInteger(a0) ? String(a0) : U('str');
      case 'bool': { const t = this.truthy(a0); return t === null ? U() : t; }
      case 'enumerate': {
        const items = iterItems(a0);
        const start = isNum(args[1]) ? args[1] : 0;
        return items ? pyList(items.map((x, i) => pyTuple([i + start, x]))) : U();
      }
      case 'zip': {
        const lists = args.map(iterItems);
        if (lists.some(l => !l)) return U();
        const n = Math.min(...lists.map(l => l.length));
        return pyList(Array.from({ length: n }, (_, i) => pyTuple(lists.map(l => l[i]))));
      }
      case 'display':
        for (const v of args) this.matchDisplayResult(call.argNodes[args.indexOf(v)], v, false);
        return null;
      default:
        return U(name);
    }
  }

  callLibrary(fn, call) {
    const name = fn.name || fn.qual.split('.').pop();
    const qual = fn.qual || name;
    const { args, kwargs } = call;

    if (ESTIMATORS[name]) return this.makeEstimator(name, call);
    if (SEARCHES[name]) return this.makeSearch(name, call);
    if (SPLITTERS[name]) {
      const spec = SPLITTERS[name];
      const params = { ...spec.defaults };
      spec.positional.forEach((p, i) => { if (i < args.length) params[p] = toJS(args[i]); });
      Object.entries(kwargs).forEach(([k, v]) => { params[k] = toJS(v); });
      return { t: 'cv', cls: name, kind: spec.kind, params };
    }
    if (CV_FUNCS[name]) return this.makeCvEvaluation(name, call);
    if (name === 'Pipeline') return this.makePipeline(kwargs.steps ?? args[0], false, call);
    if (name === 'make_pipeline') return this.makePipeline(pyList(args), true, call);
    if (name === 'TransformedTargetRegressor') return kwargs.regressor ?? args[0] ?? U();
    if (name === 'clone' || (qual.startsWith('copy.') && (name === 'deepcopy' || name === 'copy'))) return cloneValue(args[0]);
    if (name === 'train_test_split') return this.trainTestSplit(call);
    if (DATASET_LOADERS[name]) {
      const ds = DATASET_LOADERS[name];
      const data = this.rootFrame(ds.rows, ds.cols, null, `sklearn.datasets.${name}`);
      const target = { t: 'series', rows: ds.rows };
      if (kwargs.return_X_y === true) return pyTuple([data, target]);
      return { t: 'bunch', data, target, task: ds.task, classes: ds.classes };
    }
    if (name === 'make_classification' || name === 'make_regression' || name === 'make_blobs' || name === 'make_friedman1') {
      const rows = isNum(kwargs.n_samples) ? kwargs.n_samples : 100;
      const cols = isNum(kwargs.n_features) ? kwargs.n_features : name === 'make_regression' ? 100 : name === 'make_friedman1' ? 10 : name === 'make_blobs' ? 2 : 20;
      return pyTuple([this.rootFrame(rows, cols, null, `sklearn.datasets.${name}`), { t: 'series', rows }]);
    }
    if (/^(pandas\.)?read_(csv|excel|parquet|table|json|feather)$/.test(qual) || /^read_(csv|excel|parquet|table|json|feather)$/.test(name)) {
      return this.readFile(args[0] ?? kwargs.filepath_or_buffer ?? kwargs.io);
    }
    if (name === 'get_dummies' && qual.startsWith('pandas')) return this.getDummies(call);
    if (name === 'DataFrame' && qual.startsWith('pandas')) {
      const src = args[0] ?? kwargs.data;
      if (is(src, 'frame')) return this.frameCopy(src);
      if (is(src, 'dict')) {
        const lens = src.values.map(v => (iterItems(v) || []).length);
        return this.frame(lens.length ? Math.max(...lens) : null, src.keys.length, src.keys.map(String), 'DataFrame');
      }
      return this.frame(null, null, null, 'DataFrame');
    }
    if (name === 'concat' && qual.startsWith('pandas')) return this.frame(null, null, null, 'concat');

    // timers
    if (qual === 'time.perf_counter' || qual === 'time.time' || qual === 'time.monotonic' || qual === 'time.process_time' || qual === 'timeit.default_timer' || name === 'perf_counter' || name === 'default_timer') {
      return { t: 'timer', stmt: this.stmt, unit: 's', fn: name };
    }
    if (qual === 'time.perf_counter_ns' || qual === 'time.time_ns' || name === 'perf_counter_ns') return { t: 'timer', stmt: this.stmt, unit: 'ns', fn: name };
    if (/datetime(\.datetime)?\.now$/.test(qual) || (name === 'now' && /datetime/.test(qual))) return { t: 'timer', stmt: this.stmt, unit: 'datetime', fn: 'now' };

    // numpy helpers
    if (qual.startsWith('numpy') || qual.startsWith('np.')) return this.callNumpy(name, call);

    // scipy.stats / sklearn.utils.fixes distributions
    if (/^(scipy\.stats|sklearn\.utils\.fixes|stats)\b/.test(qual) || ['randint', 'uniform', 'loguniform', 'reciprocal', 'expon', 'norm', 'truncnorm', 'poisson', 'geom'].includes(name)) {
      return { t: 'dist', name, args: args.map(toJS), kwargs: Object.fromEntries(Object.entries(kwargs).map(([k, v]) => [k, toJS(v)])) };
    }
    return U(`call ${qual}`);
  }

  // shape of arrays made by numpy's random generators and constructors
  randomArray(name, args, kwargs) {
    const dims = v => {
      if (isNum(v)) return [v];
      const items = iterItems(v);
      return items && items.every(isNum) ? items : null;
    };
    let shape = null;
    switch (name) {
      case 'rand': case 'randn':
        shape = args.length ? (args.every(isNum) ? args : null) : [];
        break;
      case 'random': case 'random_sample': case 'standard_normal': case 'sample':
        shape = dims(kwargs.size ?? args[0]);
        break;
      case 'normal': case 'uniform': case 'randint': case 'integers': case 'lognormal': case 'exponential': case 'poisson': case 'binomial':
        shape = dims(kwargs.size ?? args[name === 'exponential' || name === 'poisson' ? 1 : 2]);
        break;
      case 'choice': shape = dims(kwargs.size ?? args[1]); break;
      case 'zeros': case 'ones': case 'empty': case 'full': shape = dims(kwargs.shape ?? args[0]); break;
      default: return U(`random.${name}`);
    }
    if (!shape) return U('array shape');
    if (shape.length === 1) return { t: 'series', rows: shape[0], source: `a generated array of ${shape[0]} values` };
    if (shape.length === 2) return this.rootFrame(shape[0], shape[1], null, `a generated ${shape[0]} × ${shape[1]} array`);
    return U('array shape');
  }

  callNumpy(name, call) {
    const { args, kwargs } = call;
    const n = x => (isNum(x) ? x : null);
    if (name === 'RandomState' || name === 'default_rng' || name === 'Generator') return { t: 'rng' };
    if (['rand', 'randn', 'random', 'random_sample', 'standard_normal', 'normal', 'uniform', 'randint', 'choice', 'zeros', 'ones', 'empty', 'full', 'lognormal', 'exponential', 'poisson', 'binomial'].includes(name)) {
      return this.randomArray(name, args, kwargs);
    }
    switch (name) {
      case 'arange': {
        const nums = args.map(n);
        if (nums.some(x => x === null) || !nums.length) return U('arange');
        let [start, stop, step] = nums.length === 1 ? [0, nums[0], 1] : [nums[0], nums[1], nums[2] ?? 1];
        if (isNum(kwargs.step)) step = kwargs.step;
        const out = [];
        for (let x = start; step > 0 ? x < stop - 1e-12 : x > stop + 1e-12; x += step) {
          out.push(Math.round(x * 1e12) / 1e12);
          if (out.length > MAX_ITEMS) return U('arange');
        }
        return pyList(out);
      }
      case 'linspace': case 'logspace': case 'geomspace': {
        const a = n(args[0]); const b = n(args[1]);
        const num = n(args[2] ?? kwargs.num) ?? 50;
        const endpoint = kwargs.endpoint !== false;
        if (a === null || b === null || num > MAX_ITEMS) return U(name);
        const out = [];
        const div = endpoint ? num - 1 : num;
        for (let i = 0; i < num; i++) {
          const t = div === 0 ? 0 : i / div;
          if (name === 'linspace') out.push(a + (b - a) * t);
          else if (name === 'logspace') out.push((n(kwargs.base) ?? 10) ** (a + (b - a) * t));
          else out.push(Math.exp(Math.log(a) + (Math.log(b) - Math.log(a)) * t));
        }
        return pyList(out.map(x => Math.round(x * 1e12) / 1e12));
      }
      case 'array': case 'asarray': {
        const a0 = args[0];
        if (is(a0, 'frame') || is(a0, 'series')) return a0;
        const items = iterItems(a0);
        return items ? pyList(items.slice()) : U('array');
      }
      case 'sqrt': return isNum(args[0]) ? Math.sqrt(args[0]) : U();
      case 'log': return isNum(args[0]) ? Math.log(args[0]) : U();
      case 'log2': return isNum(args[0]) ? Math.log2(args[0]) : U();
      case 'log10': return isNum(args[0]) ? Math.log10(args[0]) : U();
      case 'exp': return isNum(args[0]) ? Math.exp(args[0]) : U();
      case 'round': return isNum(args[0]) ? Math.round(args[0] * 10 ** (n(args[1]) ?? 0)) / 10 ** (n(args[1]) ?? 0) : U();
      default: return U(`numpy.${name}`);
    }
  }

  callMethod(obj, attr, call) {
    const { args, kwargs } = call;
    // fitting
    if ((is(obj, 'search') || is(obj, 'estimator') || is(obj, 'pipeline')) && (attr === 'fit' || attr === 'fit_transform' || attr === 'fit_predict')) {
      const X = args[0] ?? kwargs.X;
      const y = args[1] ?? kwargs.y;
      const ev = {
        stmt: this.stmt, cell: this.cell.index, X, y, interrupted: this.cell.interrupted, executed: this.cell.executed,
        xText: this.topLevelText(call.argNodes[0] ?? call.kwNodes.X, X),
        yText: this.topLevelText(call.argNodes[1] ?? call.kwNodes.y, y),
      };
      if (is(obj, 'search')) {
        obj.fits.push(ev);
        return attr === 'fit' ? obj : U();
      }
      const isTransformer = is(obj, 'estimator') && ESTIMATORS[obj.cls] && ESTIMATORS[obj.cls].task === 'transform';
      if (!isTransformer) {
        this.evaluations.push({ t: 'evaluation', kind: 'fit', id: `e${this.evaluations.length + 1}`, model: obj, fits: [ev], cell: this.cell.index, nodeText: this.text(call.node), varName: null });
      }
      if (attr === 'fit_transform') return this.transformResult(obj, X);
      return attr === 'fit' ? obj : U();
    }
    if ((is(obj, 'estimator') || is(obj, 'pipeline')) && attr === 'transform') return this.transformResult(obj, args[0]);
    if ((is(obj, 'estimator') || is(obj, 'pipeline') || is(obj, 'fitted') || is(obj, 'search')) && (attr === 'predict' || attr === 'predict_proba')) {
      const X = args[0];
      return { t: 'series', rows: is(X, 'frame') ? X.rows : null };
    }
    if ((is(obj, 'estimator') || is(obj, 'pipeline')) && attr === 'set_params') {
      for (const [k, v] of Object.entries(kwargs)) {
        if (is(obj, 'pipeline') && k.includes('__')) {
          const [step, ...rest] = k.split('__');
          const st = obj.steps.find(s => s.name === step);
          if (st && is(st.model, 'estimator')) st.model.params[rest.join('__')] = toJS(v);
        } else if (is(obj, 'estimator')) obj.params[k] = toJS(v);
      }
      return obj;
    }
    if (is(obj, 'elapsed') && attr === 'total_seconds') return { ...obj, td: false };
    if (is(obj, 'rng')) return this.randomArray(attr, args, kwargs);

    // DataFrame methods
    if (is(obj, 'frame')) return this.frameMethod(obj, attr, call);
    if (is(obj, 'series')) {
      if (attr === 'reshape') {
        const shape = args.length === 1 && iterItems(args[0]) ? iterItems(args[0]) : args;
        if (shape.length === 2 && (shape[1] === 1) && (shape[0] === -1 || shape[0] === obj.rows)) return this.frame(obj.rows, 1, null, obj);
        return U('reshape');
      }
      if (['to_numpy', 'ravel', 'flatten', 'copy', 'astype', 'reset_index', 'dropna', 'fillna', 'squeeze'].includes(attr)) return obj;
      return U(`series.${attr}`);
    }
    // dict / list / str methods
    if (is(obj, 'dict')) {
      if (attr === 'items') return { t: 'dictview', items: obj.keys.map((k, i) => pyTuple([k, obj.values[i]])) };
      if (attr === 'keys') return { t: 'dictview', items: obj.keys.slice() };
      if (attr === 'values') return { t: 'dictview', items: obj.values.slice() };
      if (attr === 'get') { const v = dictGet(obj, args[0]); return v === undefined ? (args[1] ?? null) : v; }
      if (attr === 'copy') return pyDict(obj.keys.slice(), obj.values.slice());
      if (attr === 'update') {
        if (is(args[0], 'dict')) args[0].keys.forEach((k, i) => dictSet(obj, k, args[0].values[i]));
        Object.entries(kwargs).forEach(([k, v]) => dictSet(obj, k, v));
        return null;
      }
      if (attr === 'pop') {
        const i = obj.keys.indexOf(args[0]);
        if (i < 0) return args[1] ?? U();
        const v = obj.values[i];
        obj.keys.splice(i, 1); obj.values.splice(i, 1);
        return v;
      }
      return U(`dict.${attr}`);
    }
    if (is(obj, 'list')) {
      if (attr === 'append') { obj.items.push(args[0]); return null; }
      if (attr === 'extend') { const it = iterItems(args[0]); if (it) obj.items.push(...it); return null; }
      if (attr === 'copy') return pyList(obj.items.slice());
      if (attr === 'tolist') return obj;
      return U(`list.${attr}`);
    }
    if (typeof obj === 'string') {
      if (attr === 'format') return U('formatted string');
      if (attr === 'join') { const it = iterItems(args[0]); return it && it.every(x => typeof x === 'string') ? it.join(obj) : U(); }
      if (attr === 'upper') return obj.toUpperCase();
      if (attr === 'lower') return obj.toLowerCase();
      return U(`str.${attr}`);
    }
    if (is(obj, 'searchattr') || is(obj, 'fitted')) return U('result');
    return U(`method ${attr}`);
  }

  frameMethod(fr, attr, call) {
    const { args, kwargs } = call;
    switch (attr) {
      case 'drop': {
        let names = null;
        let axisCols = false;
        if (kwargs.columns !== undefined) { names = kwargs.columns; axisCols = true; }
        else if (kwargs.index !== undefined) { axisCols = false; names = kwargs.index; }
        else {
          names = args[0] ?? kwargs.labels;
          const axis = kwargs.axis ?? args[1];
          axisCols = axis === 1 || axis === 'columns';
        }
        const list = typeof names === 'string' ? [names] : (iterItems(names) || null);
        let result;
        if (!axisCols) result = this.frame(fr.rows != null && list ? fr.rows - list.length : null, fr.cols, fr.columns, fr);
        else if (fr.columns && list && list.every(x => typeof x === 'string')) {
          const cols = fr.columns.filter(c => !list.includes(c));
          result = this.frame(fr.rows, cols.length, cols, fr);
        } else if (isNum(fr.cols) && list) result = this.frame(fr.rows, fr.cols - list.length, null, fr);
        else result = this.frame(fr.rows, null, null, fr);
        if (kwargs.inplace === true) {
          fr.rows = result.rows; fr.cols = result.cols; fr.columns = result.columns;
          return null;
        }
        return result;
      }
      case 'copy': case 'reset_index': case 'fillna': case 'astype': case 'sort_values': case 'sort_index': case 'to_numpy': case 'interpolate':
        if (kwargs.inplace === true) return null;
        return this.frameCopy(fr);
      case 'dropna': case 'drop_duplicates':
        if (kwargs.inplace === true) return null;
        return this.frame(fr.rows, fr.cols, fr.columns, fr);
      case 'sample': {
        let rows = null;
        if (isNum(kwargs.n) || isNum(args[0])) rows = kwargs.n ?? args[0];
        else if (isNum(kwargs.frac) && isNum(fr.rows)) rows = Math.round(fr.rows * kwargs.frac);
        return this.sampleOf(fr, rows, isNum(kwargs.frac) ? kwargs.frac : null);
      }
      case 'head': case 'tail': {
        const k = isNum(args[0]) ? args[0] : isNum(kwargs.n) ? kwargs.n : 5;
        return this.sampleOf(fr, isNum(fr.rows) ? Math.min(k, fr.rows) : k);
      }
      case 'select_dtypes': return this.frame(fr.rows, null, null, fr);
      case 'info': {
        const info = parseInfo(this.cell.outs.stdout);
        if (info) this.applyShape(fr, info.rows, info.cols, 'printed by .info()');
        return null;
      }
      case 'rename': return this.frameCopy(fr);
      case 'ravel': case 'flatten':
        return { t: 'series', rows: isNum(fr.rows) && isNum(fr.cols) ? fr.rows * fr.cols : null, source: fr.source };
      case 'reshape': {
        const shape = args.length === 1 && iterItems(args[0]) ? iterItems(args[0]) : args;
        const total = isNum(fr.rows) && isNum(fr.cols) ? fr.rows * fr.cols : null;
        if (shape.length === 2 && total != null) {
          const [a, b] = shape;
          if (a === -1 && isNum(b) && b > 0) return this.frame(total / b, b, null, fr);
          if (b === -1 && isNum(a) && a > 0) return this.frame(a, total / a, null, fr);
          if (isNum(a) && isNum(b)) return this.frame(a, b, null, fr);
        }
        return U('reshape');
      }
      default:
        return U(`DataFrame.${attr}`);
    }
  }

  // The data cell's lines (see datacheck.js) give each variable's size and two-value column count
  readDataCheck(stdout) {
    for (const m of stdout.matchAll(DATA_LINE)) {
      const target = this.globals.get(m[1]);
      this.applyShape(target, Number(m[2]), Number(m[3]), `your data cell (cell ${this.cell.displayIndex})`);
      if (is(target, 'frame') && m[4] !== undefined && Number(target.cols) === Number(m[3])) target.binary = Number(m[4]);
    }
  }

  // ---------- data ----------
  // parent: the frame this one comes from, or a source name for new data. A derived frame keeps the parent's
  // source and lineage: its two-value column count while the columns stay the same, whether it was one-hot
  // encoded, whether the student took a sample on the way, and `keep`, the share of the loaded dataset's rows
  // it holds (when that can be traced).
  frame(rows, cols, columns, parent) {
    const p = parent && typeof parent === 'object' ? parent : null;
    const fr = { t: 'frame', id: ++this.frameSeq, rows: isNum(rows) ? rows : null, cols: isNum(cols) ? cols : null, columns: columns || null, source: (p ? p.source : parent) || '', cell: this.cell ? this.cell.displayIndex : null, cellIndex: this.cell ? this.cell.index : null };
    if (is(p, 'frame')) fr.parent = p;
    if (p) {
      if (p.encoded) fr.encoded = true;
      if (p.sampled) fr.sampled = true;
      if (isNum(p.binary) && fr.cols === p.cols) fr.binary = p.binary;
      if (isNum(p.keep)) fr.keep = fr.rows === p.rows ? p.keep : isNum(fr.rows) && isNum(p.rows) && p.rows > 0 ? p.keep * fr.rows / p.rows : null;
    }
    return fr;
  }

  // a sample of the rows (df.sample, head, a row slice): already a speed-up, so not suggested again
  sampleOf(parent, rows, fraction = null) {
    const fr = this.frame(rows, parent.cols, parent.columns, parent);
    fr.sampled = true;
    if (isNum(fraction) && isNum(parent.keep)) fr.keep = parent.keep * fraction;
    return fr;
  }

  // a whole dataset as loaded: every row (keep = 1)
  rootFrame(rows, cols, columns, source) {
    const fr = this.frame(rows, cols, columns, source);
    fr.keep = 1;
    return fr;
  }

  frameCopy(fr) {
    return this.frame(fr.rows, fr.cols, fr.columns ? fr.columns.slice() : null, fr);
  }

  readFile(pathVal) {
    // the size of a file is only known once the notebook prints it (or the data cell measures it)
    return this.rootFrame(null, null, null, typeof pathVal === 'string' ? basename(pathVal) : 'a data file');
  }

  getDummies(call) {
    const fr = call.args[0] ?? call.kwargs.data;
    if (!is(fr, 'frame')) return this.frame(null, null, null, 'get_dummies');
    // how many columns come out depends on the values in the data, which only the notebook can measure
    const out = this.frame(fr.rows, null, null, fr);
    out.encoded = true;
    return out;
  }

  trainTestSplit(call) {
    const { args, kwargs } = call;
    let test = kwargs.test_size;
    let train = kwargs.train_size;
    if (test == null && train == null) test = 0.25;
    const out = [];
    for (const a of args) {
      const n = is(a, 'frame') || is(a, 'series') ? a.rows : null;
      let nTest = null;
      let nTrain = null;
      if (isNum(n)) {
        if (isNum(test)) nTest = test < 1 ? Math.ceil(test * n) : test;
        if (isNum(train)) nTrain = train < 1 ? Math.floor(train * n) : train;
        if (nTrain == null && nTest != null) nTrain = n - nTest;
        if (nTest == null && nTrain != null) nTest = n - nTrain;
      }
      const make = rows => (is(a, 'frame') ? this.frame(rows, a.cols, a.columns, a) : { t: 'series', rows });
      const trainPart = make(nTrain);
      const testPart = make(nTest);
      trainPart.splitOf = a;
      trainPart.splitRole = 'train';
      trainPart.splitFraction = isNum(train) && train < 1 ? train : isNum(test) && test < 1 ? 1 - test : null;
      if (is(a, 'frame')) {
        const f = trainPart.splitFraction;
        trainPart.keep = isNum(f) && isNum(a.keep) ? a.keep * f : isNum(a.keep) && isNum(nTrain) && isNum(n) ? a.keep * nTrain / n : null;
        testPart.keep = isNum(f) && isNum(a.keep) ? a.keep * (1 - f) : null;
        if (isNum(f) && f < 0.45) trainPart.sampled = true;
      }
      out.push(trainPart, testPart);
    }
    return pyList(out);
  }

  transformResult(model, X) {
    if (!is(X, 'frame')) return this.frame(null, null, null, 'transformed data');
    let cols = X.cols;
    const steps = is(model, 'pipeline') ? model.steps.map(s => s.model) : [model];
    for (const st of steps) {
      if (!is(st, 'estimator')) { cols = null; break; }
      const spec = ESTIMATORS[st.cls];
      if (!spec || spec.task !== 'transform') break;
      if (spec.family === 'poly' && isNum(cols)) {
        const deg = Math.round(st.params.degree ?? 2);
        let out = comb(cols + deg, deg);
        if (st.params.include_bias === false) out -= 1;
        cols = out;
      } else if (spec.family === 'reduce') cols = isNum(st.params.n_components) ? st.params.n_components : null;
      else if (spec.family === 'select') cols = isNum(st.params.k) ? Math.min(st.params.k, cols ?? Infinity) : cols;
      else if (spec.family === 'unknownWidth' || spec.family === 'spline' || spec.family === 'bins') cols = null;
    }
    return this.frame(X.rows, cols, cols === X.cols ? X.columns : null, X);
  }

  applyShape(target, rows, cols, how) {
    if (!is(target, 'frame') && !is(target, 'series')) return;
    if (isNum(rows)) target.rows = rows;
    if (is(target, 'frame') && isNum(cols)) {
      if (target.columns && target.columns.length !== cols) target.columns = null;
      target.cols = cols;
    }
    target.shapeSource = how;
  }

  // ---------- estimators, pipelines, searches ----------
  makeEstimator(name, call) {
    const spec = ESTIMATORS[name];
    const params = { ...spec.defaults };
    spec.positional.forEach((p, i) => { if (i < call.args.length) params[p] = toJS(call.args[i]); });
    for (const [k, v] of Object.entries(call.kwargs)) params[k] = toJS(v);
    // base estimators of ensembles (AdaBoost/Bagging) only matter through their depth
    const base = call.kwargs.estimator ?? call.kwargs.base_estimator;
    if (is(base, 'estimator') && base.params.max_depth != null) params.base_depth = base.params.max_depth;
    delete params.estimator;
    delete params.base_estimator;
    return { t: 'estimator', cls: name, params, text: this.text(call.node) };
  }

  makePipeline(stepsVal, auto, call) {
    const items = iterItems(stepsVal);
    if (!items) return U('pipeline steps');
    let steps;
    if (auto) {
      const names = makePipelineNames(items.map(m => (is(m, 'estimator') ? m.cls : 'step')));
      steps = items.map((m, i) => ({ name: names[i], model: m }));
    } else {
      steps = items.map((pair, i) => {
        const p = iterItems(pair) || [];
        return { name: typeof p[0] === 'string' ? p[0] : `step${i}`, model: p[1] };
      });
    }
    const memory = call.kwargs.memory;
    return { t: 'pipeline', steps, text: this.text(call.node), cached: memory != null && memory !== null };
  }

  argTexts(call, positionalNames) {
    const parts = [];
    call.argNodes.forEach((n, i) => parts.push({ name: positionalNames[i] || null, text: this.text(n), positional: true }));
    for (const [k, n] of Object.entries(call.kwNodes)) parts.push({ name: k, text: this.text(n), cellText: this.cellArgText(n, call.kwargs[k]), positional: false });
    return parts;
  }

  // An argument as a new top-level cell can write it. Inside a helper function, a setting such as
  // cv=cv or scoring=scoring names a parameter: use its value, or the global holding the same object
  // (a KFold), or null when neither exists.
  cellArgText(node, value) {
    if (this.scopes.length === 1 || node.type !== 'Name' || !this.scopes.slice(1).some(s => s.has(node.id))) return this.text(node);
    if (value === null || typeof value === 'number' || typeof value === 'string' || typeof value === 'boolean') return pyRepr(value);
    if (value && typeof value === 'object') for (const [k, v] of this.globals) if (v === value) return k;
    return null;
  }

  makeSearch(name, call) {
    const spec = SEARCHES[name];
    const opts = { ...spec.defaults };
    spec.positional.forEach((p, i) => { if (i < call.args.length) opts[p] = call.args[i]; });
    for (const [k, v] of Object.entries(call.kwargs)) opts[k] = v;
    const rec = {
      t: 'search',
      id: `s${++this.searchSeq}`,
      cls: name,
      estimator: opts.estimator,
      grid: opts[spec.gridKey],
      opts: Object.fromEntries(Object.entries(opts).filter(([k]) => k !== 'estimator' && k !== spec.gridKey).map(([k, v]) => [k, is(v, 'cv') ? v : toJS(v)])),
      cell: this.cell.index,
      callText: this.text(call.node),
      args: this.argTexts(call, spec.positional),
      gridText: call.kwNodes[spec.gridKey] ? this.text(call.kwNodes[spec.gridKey]) : call.argNodes[1] ? this.text(call.argNodes[1]) : null,
      gridVar: (call.kwNodes[spec.gridKey] || call.argNodes[1] || {}).type === 'Name' ? (call.kwNodes[spec.gridKey] || call.argNodes[1]).id : null,
      fits: [],
      varName: null,
      printed: {},
    };
    this.searches.push(rec);
    return rec;
  }

  makeCvEvaluation(name, call) {
    const spec = CV_FUNCS[name];
    const opts = { ...spec.defaults };
    spec.positional.forEach((p, i) => { if (i < call.args.length) opts[p] = call.args[i]; });
    for (const [k, v] of Object.entries(call.kwargs)) opts[k] = v;
    const ev = {
      t: 'evaluation',
      kind: name,
      id: `e${this.evaluations.length + 1}`,
      model: opts.estimator,
      cv: opts.cv,
      nJobs: toJS(opts.n_jobs),
      returnTrainScore: opts.return_train_score === true,
      paramName: typeof opts.param_name === 'string' ? opts.param_name : null,
      paramRange: opts.param_range != null ? toJS(opts.param_range) : null,
      trainSizes: opts.train_sizes != null ? toJS(opts.train_sizes) : null,
      fits: [{ stmt: this.stmt, cell: this.cell.index, X: opts.X, y: opts.y, interrupted: this.cell.interrupted, executed: this.cell.executed }],
      cell: this.cell.index,
      nodeText: this.text(call.node),
      varName: null,
    };
    this.evaluations.push(ev);
    return U('scores');
  }

  // ---------- printed output ----------
  handlePrint(node) {
    const posArgs = node.args.filter(a => !a.name && !a.star);
    const kw = {};
    node.args.filter(a => a.name).forEach(a => { kw[a.name] = this.evalExpr(a.value); });
    const sep = typeof kw.sep === 'string' ? kw.sep : ' ';
    const end = typeof kw.end === 'string' ? kw.end : '\n';
    if (kw.file !== undefined) return; // printing to a file or stderr
    const parts = [];
    posArgs.forEach((a, i) => {
      if (i > 0 && sep) parts.push({ lit: sep });
      parts.push(...this.printParts(a.value));
    });
    if (!parts.length) parts.push({ lit: '' });
    const caps = this.cell.cursor.match(parts.map(p => (p.lit !== undefined ? { lit: p.lit } : { cap: p.cap })), end);
    if (!caps) return;
    let ci = 0;
    for (const p of parts) {
      if (p.lit !== undefined) continue;
      this.applyCapture(p, caps[ci++]);
    }
  }

  // Turns one print() argument into literal text and captured fields
  printParts(node) {
    if (node.type === 'Str' && !node.fstring) return [{ lit: node.value }];
    if (node.type === 'Str' && node.fstring) {
      const out = [];
      for (const p of node.parts) {
        if (p.kind === 'lit') { out.push({ lit: p.text }); continue; }
        const value = p.expr ? this.evalFieldExpr(p) : U();
        if (p.selfDoc) out.push({ lit: `${p.text}=` });
        out.push(this.fieldPart(value, p.text, p.format, p.selfDoc));
      }
      return out;
    }
    if (node.type === 'BinOp' && node.op === '%' && node.left.type === 'Str' && !node.left.fstring) {
      const right = node.right;
      const valueNodes = right.type === 'Tuple' ? right.elts : [right];
      return this.percentParts(node.left.value, valueNodes);
    }
    if (node.type === 'Call' && node.func.type === 'Attribute' && node.func.attr === 'format' && node.func.value.type === 'Str' && !node.func.value.fstring) {
      return this.braceParts(node.func.value.value, node);
    }
    const value = this.evalExpr(node);
    return [this.fieldPart(value, this.text(node), '', false)];
  }

  fieldPart(value, exprText, format, selfDoc) {
    if (!selfDoc && !format) {
      if (typeof value === 'string') return { lit: value };
      if (Number.isInteger(value)) return { lit: String(value) };
      if (value === null) return { lit: 'None' };
      if (value === true || value === false) return { lit: value ? 'True' : 'False' };
    }
    let cap = 'any';
    if (is(value, 'elapsed')) cap = value.td && !format ? 'td' : 'num';
    else if (/\.shape\s*$/.test(exprText) || is(value, 'shapeof')) cap = 'shape';
    else if (/best_params_\s*$/.test(exprText)) cap = 'dict';
    else if (/best_score_\s*$/.test(exprText) || isNum(value) || /^[:]?[ ,]?\.?\d*[efg%]$/.test(format.replace(/^:/, '')) || /f$|e$|g$|d$/.test(format)) cap = 'num';
    else if (is(value, 'dim')) cap = 'num';
    return { cap, value, exprText: exprText.trim(), format };
  }

  percentParts(fmt, valueNodes) {
    const out = [];
    let i = 0;
    let vi = 0;
    let lit = '';
    while (i < fmt.length) {
      if (fmt[i] === '%' && fmt[i + 1] === '%') { lit += '%'; i += 2; continue; }
      if (fmt[i] === '%') {
        const m = /^%(?:\([^)]*\))?[#0\- +]*\d*(?:\.\d+)?[hlL]?([diouxXeEfFgGcrsa])/.exec(fmt.slice(i));
        if (!m) { lit += fmt[i++]; continue; }
        if (lit) out.push({ lit });
        lit = '';
        const node = valueNodes[vi++];
        const value = node ? this.evalExpr(node) : U();
        const conv = m[1];
        const numeric = 'diouxXeEfFgG'.includes(conv);
        if (!numeric && (typeof value === 'string')) out.push({ lit: value });
        else out.push({ cap: numeric || is(value, 'elapsed') ? (is(value, 'elapsed') && value.td && !numeric ? 'td' : 'num') : (node && /\.shape\s*$/.test(this.text(node)) ? 'shape' : 'any'), value, exprText: node ? this.text(node) : '' });
        i += m[0].length;
        continue;
      }
      lit += fmt[i++];
    }
    if (lit) out.push({ lit });
    return out;
  }

  braceParts(fmt, callNode) {
    const posNodes = callNode.args.filter(a => !a.name && !a.star).map(a => a.value);
    const kwNodes = Object.fromEntries(callNode.args.filter(a => a.name).map(a => [a.name, a.value]));
    const out = [];
    let auto = 0;
    let lit = '';
    const re = /\{\{|\}\}|\{([^{}:!]*)(![rsa])?(:[^{}]*)?\}/g;
    let last = 0;
    let m;
    while ((m = re.exec(fmt))) {
      lit += fmt.slice(last, m.index);
      last = re.lastIndex;
      if (m[0] === '{{') { lit += '{'; continue; }
      if (m[0] === '}}') { lit += '}'; continue; }
      if (lit) out.push({ lit });
      lit = '';
      const key = m[1];
      const node = key === '' ? posNodes[auto++] : /^\d+$/.test(key) ? posNodes[Number(key)] : kwNodes[key];
      const value = node ? this.evalExpr(node) : U();
      out.push(this.fieldPart(value, node ? this.text(node) : '', (m[3] || '').slice(1), false));
    }
    lit += fmt.slice(last);
    if (lit) out.push({ lit });
    return out;
  }

  applyCapture(part, text) {
    const v = part.value;
    if (is(v, 'elapsed')) {
      const seconds = part.cap === 'td' ? parseTimedelta(text) : (parseNumberText(text) ?? NaN) / v.mult;
      if (Number.isFinite(seconds) && seconds >= 0) {
        this.timings.push({ from: v.from, to: v.to, seconds, cell: this.cell.index, source: 'print', text: `${part.exprText} = ${text}` });
      }
      return;
    }
    if (part.cap === 'shape') {
      const shape = parseShapeText(text);
      if (!shape) return;
      const base = part.exprText.replace(/\.shape\s*$/, '');
      const target = is(v, 'shapeof') ? v.of : this.evalTextValue(base);
      this.applyShape(target, shape.rows, shape.cols, `printed ${part.exprText}`);
      return;
    }
    if (is(v, 'dim')) {
      const x = parseNumberText(text);
      if (x != null) this.applyShape(v.of, v.axis === 0 ? x : null, v.axis === 1 ? x : null, `printed ${part.exprText}`);
      return;
    }
    if (is(v, 'searchattr')) {
      if (v.attr === 'best_score_') { const x = parseNumberText(text); if (x != null) { v.search.printed.bestScore = x; (v.search.printed.bestScores = v.search.printed.bestScores || []).push({ value: x, cell: this.cell.index }); } }
      if (v.attr === 'best_params_') v.search.printed.bestParams = parsePyLiteral(text);
      if (v.attr === 'refit_time_') v.search.printed.refitTime = parseNumberText(text);
    }
  }

  evalTextValue(text) {
    try {
      const node = parseExpressionText(text);
      this.srcStack.push(text);
      try { return this.evalExpr(node); } finally { this.srcStack.pop(); }
    } catch {
      return U();
    }
  }

  // bare expression at the end of a cell, or display(x)
  matchDisplayResult(node, value, isResult) {
    const results = this.cell.outs.results;
    let r = null;
    if (isResult) r = [...results].reverse().find(x => x.isResult) || null;
    else {
      while (this.cell.resultIdx < results.length && results[this.cell.resultIdx].isResult) this.cell.resultIdx++;
      r = results[this.cell.resultIdx++] || null;
    }
    if (!r || r.plain == null || !node) return;
    const exprText = this.text(node);
    if (/\.shape\s*$/.test(exprText) || is(value, 'shapeof')) {
      const shape = parseShapeText(r.plain);
      if (shape) this.applyShape(is(value, 'shapeof') ? value.of : this.evalTextValue(exprText.replace(/\.shape\s*$/, '')), shape.rows, shape.cols, `displayed ${exprText}`);
      return;
    }
    if (is(value, 'frame')) {
      const fr = parseFrameRepr(r.plain);
      if (fr && !(node.type === 'Call')) this.applyShape(value, fr.rows, fr.cols, `displayed ${exprText}`);
      return;
    }
    if (is(value, 'searchattr')) this.applyCapture({ cap: 'any', value, exprText }, r.plain);
    if (isNum(value) || is(value, 'dim')) {
      if (is(value, 'dim')) this.applyCapture({ cap: 'num', value, exprText }, r.plain);
    }
  }
}

const BUILTINS = new Set(['range', 'list', 'tuple', 'dict', 'set', 'len', 'int', 'float', 'round', 'abs', 'min', 'max', 'sum', 'str', 'bool', 'enumerate', 'zip', 'sorted', 'reversed', 'display', 'print']);

function sliceItems(items, sl) {
  const n = items.length;
  const norm = (x, d) => (isNum(x) ? (x < 0 ? Math.max(0, n + x) : Math.min(n, x)) : d);
  const step = isNum(sl.step) ? sl.step : 1;
  if (step === 1) return items.slice(norm(sl.lower, 0), norm(sl.upper, n));
  const out = [];
  if (step > 0) for (let i = norm(sl.lower, 0); i < norm(sl.upper, n); i += step) out.push(items[i]);
  return out;
}

function sliceCount(n, sl) {
  const norm = (x, d) => (isNum(x) ? (x < 0 ? Math.max(0, n + x) : Math.min(n, x)) : d);
  const step = isNum(sl.step) && sl.step > 0 ? sl.step : 1;
  const lo = norm(sl.lower, 0);
  const hi = norm(sl.upper, n);
  return Math.max(0, Math.ceil((hi - lo) / step));
}

function comb(n, k) {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}

function cloneValue(v) {
  if (is(v, 'estimator')) return { ...v, params: { ...v.params } };
  if (is(v, 'pipeline')) return { ...v, steps: v.steps.map(s => ({ name: s.name, model: cloneValue(s.model) })) };
  return v;
}

// Parses a printed Python literal such as "{'max_depth': None, 'n_estimators': 200}"
export function parsePyLiteral(text) {
  try {
    const node = parseExpressionText(String(text).trim());
    const ev = new Interpreter();
    ev.srcStack.push(String(text).trim());
    return toJS(ev.evalExpr(node));
  } catch {
    return null;
  }
}

export { pyRepr };
