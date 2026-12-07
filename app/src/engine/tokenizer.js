// Tokenizer for the subset of Python found in ML notebooks.
// Produces logical lines (statements) with their indentation, the way Python itself groups them:
// newlines inside brackets and after a backslash do not end a statement.

const OPERATORS = [
  '**=', '//=', '>>=', '<<=', '...',
  '->', ':=', '**', '//', '==', '!=', '<=', '>=', '<<', '>>',
  '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '@=',
  '+', '-', '*', '/', '%', '@', '&', '|', '^', '~', '<', '>',
  '(', ')', '[', ']', '{', '}', ',', ':', '.', ';', '=', '!',
];

const NAME_START = /[A-Za-z_À-￿]/;
const NAME_CHAR = /[A-Za-z0-9_À-￿]/;
const STRING_PREFIX = /^(?:[rRbBuUfF]|[rR][bBfF]|[bBfF][rR])$/;

export class PySyntaxError extends Error {
  constructor(message, pos) {
    super(message);
    this.pos = pos;
  }
}

// Returns an array of logical lines: { indent, tokens, start, end, lineNo }
// Each token: { type: 'name'|'number'|'string'|'op', value, start, end, raw?, prefix?, fstring? }
export function tokenize(src) {
  const lines = [];
  let i = 0;
  const n = src.length;
  let depth = 0; // bracket depth
  let current = null; // logical line being built
  let lineNo = 1;
  let atLineStart = true;
  let indentCol = 0;

  const startLine = (pos) => {
    current = { indent: indentCol, tokens: [], start: pos, end: pos, lineNo };
  };
  const finishLine = () => {
    if (current && current.tokens.length) {
      current.end = current.tokens[current.tokens.length - 1].end;
      lines.push(current);
    }
    current = null;
  };
  const push = (tok) => {
    if (!current) startLine(tok.start);
    current.tokens.push(tok);
  };

  while (i < n) {
    const ch = src[i];

    // measure indentation at the start of a physical line (outside brackets)
    if (atLineStart && depth === 0) {
      let col = 0;
      let j = i;
      while (j < n && (src[j] === ' ' || src[j] === '\t')) {
        col += src[j] === '\t' ? 4 : 1;
        j++;
      }
      // blank line or comment-only line: skip entirely
      if (j >= n || src[j] === '\n' || src[j] === '\r' || src[j] === '#') {
        while (j < n && src[j] !== '\n') j++;
        i = j + 1;
        lineNo++;
        continue;
      }
      // IPython magics (%time, %%time, %matplotlib) and shell escapes (!pip) at line start
      if (!current && (src[j] === '%' || src[j] === '!')) {
        let k = j;
        while (k < n && src[k] !== '\n') k++;
        lines.push({ indent: col, tokens: [], magic: src.slice(j, k).trim(), start: j, end: k, lineNo });
        i = k + 1;
        lineNo++;
        continue;
      }
      indentCol = col;
      atLineStart = false;
      i = j;
      continue;
    }

    if (ch === '\n') {
      lineNo++;
      if (depth === 0) {
        finishLine();
        atLineStart = true;
      }
      i++;
      continue;
    }
    if (ch === '\r' || ch === ' ' || ch === '\t' || ch === '\f') {
      i++;
      continue;
    }
    if (ch === '\\' && (src[i + 1] === '\n' || (src[i + 1] === '\r' && src[i + 2] === '\n'))) {
      i += src[i + 1] === '\n' ? 2 : 3;
      lineNo++;
      continue;
    }
    if (ch === '#') {
      while (i < n && src[i] !== '\n') i++;
      continue;
    }

    // names, keywords, and string prefixes
    if (NAME_START.test(ch)) {
      let j = i + 1;
      while (j < n && NAME_CHAR.test(src[j])) j++;
      const word = src.slice(i, j);
      if ((src[j] === '"' || src[j] === "'") && STRING_PREFIX.test(word)) {
        const tok = readString(src, j, word);
        tok.start = i;
        push(tok);
        i = tok.end;
        continue;
      }
      push({ type: 'name', value: word, start: i, end: j });
      i = j;
      continue;
    }

    if (ch === '"' || ch === "'") {
      const tok = readString(src, i, '');
      push(tok);
      i = tok.end;
      continue;
    }

    if (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(src[i + 1] || ''))) {
      const m = /^(?:0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?)[jJ]?/.exec(src.slice(i));
      const raw = m[0];
      push({ type: 'number', value: parseNumber(raw), raw, start: i, end: i + raw.length });
      i += raw.length;
      continue;
    }

    let op = null;
    for (const cand of OPERATORS) {
      if (src.startsWith(cand, i)) {
        op = cand;
        break;
      }
    }
    if (!op) {
      // unknown character (e.g. `$` or `?` from IPython help); keep going
      push({ type: 'op', value: ch, start: i, end: i + 1 });
      i++;
      continue;
    }
    if (op === '(' || op === '[' || op === '{') depth++;
    if (op === ')' || op === ']' || op === '}') depth = Math.max(0, depth - 1);
    push({ type: 'op', value: op, start: i, end: i + op.length });
    i += op.length;
  }
  finishLine();
  return lines;
}

function parseNumber(raw) {
  const clean = raw.replace(/_/g, '');
  if (/[jJ]$/.test(clean)) return NaN; // complex numbers are not useful here
  if (/^0[xX]/.test(clean)) return parseInt(clean.slice(2), 16);
  if (/^0[oO]/.test(clean)) return parseInt(clean.slice(2), 8);
  if (/^0[bB]/.test(clean)) return parseInt(clean.slice(2), 2);
  return Number(clean);
}

function readString(src, i, prefix) {
  const quote = src[i];
  const triple = src.startsWith(quote.repeat(3), i);
  const delim = triple ? quote.repeat(3) : quote;
  const isRaw = /[rR]/.test(prefix);
  const isF = /[fF]/.test(prefix);
  let j = i + delim.length;
  let value = '';
  while (j < src.length) {
    if (src.startsWith(delim, j)) {
      return {
        type: 'string',
        value,
        start: i,
        end: j + delim.length,
        prefix,
        fstring: isF,
        raw: src.slice(i, j + delim.length),
      };
    }
    const c = src[j];
    if (!triple && c === '\n') break; // unterminated single-line string
    if (c === '\\' && !isRaw && j + 1 < src.length) {
      const e = src[j + 1];
      const map = { n: '\n', t: '\t', r: '\r', '\\': '\\', "'": "'", '"': '"', '0': '\0', a: '\x07', b: '\b', f: '\f', v: '\v' };
      if (e === '\n') {
        j += 2;
        continue;
      }
      value += map[e] !== undefined ? map[e] : '\\' + e;
      j += 2;
      continue;
    }
    if (c === '\\' && isRaw && j + 1 < src.length) {
      value += c + src[j + 1];
      j += 2;
      continue;
    }
    value += c;
    j++;
  }
  // unterminated: return what we have so tokenizing can continue
  return { type: 'string', value, start: i, end: j, prefix, fstring: isF, raw: src.slice(i, j), unterminated: true };
}

// Splits an f-string body into literal text and {expression[:format]} parts.
export function splitFString(body) {
  const parts = [];
  let i = 0;
  let lit = '';
  while (i < body.length) {
    const c = body[i];
    if (c === '{' && body[i + 1] === '{') {
      lit += '{';
      i += 2;
      continue;
    }
    if (c === '}' && body[i + 1] === '}') {
      lit += '}';
      i += 2;
      continue;
    }
    if (c === '{') {
      if (lit) parts.push({ kind: 'lit', text: lit });
      lit = '';
      let depth = 1;
      let j = i + 1;
      let inStr = null;
      while (j < body.length && depth > 0) {
        const d = body[j];
        if (inStr) {
          if (d === inStr) inStr = null;
        } else if (d === '"' || d === "'") inStr = d;
        else if (d === '{' || d === '[' || d === '(') depth++;
        else if (d === '}' || d === ']' || d === ')') depth--;
        if (depth > 0) j++;
      }
      const inner = body.slice(i + 1, j);
      // split off !conversion and :format at top level
      let exprText = inner;
      let format = '';
      let level = 0;
      for (let k = 0; k < inner.length; k++) {
        const d = inner[k];
        if (d === '(' || d === '[' || d === '{') level++;
        else if (d === ')' || d === ']' || d === '}') level--;
        else if (level === 0 && (d === ':' || (d === '!' && inner[k + 1] !== '='))) {
          exprText = inner.slice(0, k);
          format = inner.slice(k);
          break;
        }
      }
      const selfDoc = /=\s*$/.test(exprText) && !/[=!<>]=\s*$/.test(exprText);
      parts.push({ kind: 'expr', text: selfDoc ? exprText.replace(/=\s*$/, '') : exprText, format, selfDoc });
      i = j + 1;
      continue;
    }
    lit += c;
    i++;
  }
  if (lit) parts.push({ kind: 'lit', text: lit });
  return parts;
}
