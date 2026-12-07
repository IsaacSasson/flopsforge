// Reading notebook outputs: stdout text, displayed results, errors, and the small
// formats the engine looks for (shapes, numbers, %%time wall times, pandas reprs).

export function joinText(t) {
  if (t == null) return '';
  return Array.isArray(t) ? t.join('') : String(t);
}

// Normalizes one cell's nbformat outputs.
export function cellOutputs(outputs) {
  let stdout = '';
  let stderr = '';
  const results = []; // text/plain of execute_result / display_data, in order
  const errors = [];
  for (const o of outputs || []) {
    if (o.output_type === 'stream') {
      if (o.name === 'stderr') stderr += joinText(o.text);
      else stdout += joinText(o.text);
    } else if (o.output_type === 'execute_result' || o.output_type === 'display_data') {
      const data = o.data || {};
      const plain = data['text/plain'] !== undefined ? joinText(data['text/plain']) : null;
      results.push({ plain, html: data['text/html'] !== undefined ? joinText(data['text/html']) : null, isResult: o.output_type === 'execute_result' });
    } else if (o.output_type === 'error') {
      errors.push({ ename: o.ename || 'Error', evalue: o.evalue || '' });
    }
  }
  stdout = stdout.replace(/\r\n/g, '\n');
  return { stdout, stderr, results, errors };
}

const NUM = '[-+]?(?:\\d[\\d_,]*\\.?\\d*|\\.\\d+)(?:[eE][-+]?\\d+)?|nan|inf|-inf';
const CAPTURE = {
  num: `(${NUM})`,
  shape: '(\\(\\s*\\d+\\s*,\\s*\\d*\\s*\\))',
  dict: '(\\{[\\s\\S]*?\\})',
  td: '((?:\\d+ days?, )?\\d+:\\d{2}:\\d{2}(?:\\.\\d+)?)',
  any: '([\\s\\S]*?)',
};

function escapeRe(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// Walks stdout in order, matching print() calls to the lines they produced.
export class OutputCursor {
  constructor(text) {
    this.text = text || '';
    this.pos = 0;
  }

  // parts: [{ lit: '...' } | { cap: 'num'|'shape'|'dict'|'td'|'any' }]; the separator is already included as lit parts.
  // Returns the captured strings (one per cap part) or null.
  match(parts, end = '\n') {
    if (!this.text) return null;
    let pattern = '';
    for (const p of parts) pattern += p.lit !== undefined ? escapeRe(p.lit) : CAPTURE[p.cap] || CAPTURE.any;
    const tail = end === '\n' ? '[ \\t]*(?:\\n|$)' : escapeRe(end);
    let re;
    try {
      re = new RegExp(pattern + tail, 'y');
    } catch {
      return null;
    }
    // try at the cursor, then at each following line start (other output may be interleaved)
    let start = this.pos;
    for (let tries = 0; tries < 400 && start <= this.text.length; tries++) {
      re.lastIndex = start;
      const m = re.exec(this.text);
      if (m) {
        this.pos = re.lastIndex;
        return m.slice(1);
      }
      const nl = this.text.indexOf('\n', start);
      if (nl < 0) break;
      start = nl + 1;
    }
    return null;
  }
}

export function parseNumberText(s) {
  if (s == null) return null;
  const t = String(s).trim().replace(/[_,]/g, '');
  if (t === 'nan' || t === 'inf' || t === '-inf') return null;
  const x = Number(t);
  return Number.isFinite(x) ? x : null;
}

export function parseShapeText(s) {
  const m = /\(\s*(\d+)\s*,\s*(\d*)\s*\)/.exec(String(s || ''));
  if (!m) return null;
  return { rows: Number(m[1]), cols: m[2] === '' ? 1 : Number(m[2]) };
}

// "0:11:41.123456" or "1 day, 0:00:03"
export function parseTimedelta(s) {
  const m = /(?:(\d+) days?, )?(\d+):(\d{2}):(\d{2}(?:\.\d+)?)/.exec(String(s || ''));
  if (!m) return null;
  return (Number(m[1] || 0) * 86400) + Number(m[2]) * 3600 + Number(m[3]) * 60 + Number(m[4]);
}

// IPython %%time: "Wall time: 11min 41s", "Wall time: 701 ms", "Wall time: 1h 2min 3s", "Wall time: 6.75 s"
export function parseWallTime(text) {
  const m = /Wall time:\s*([^\n]+)/.exec(text || '');
  if (!m) return null;
  return parseDurationWords(m[1]);
}

export function parseDurationWords(s) {
  let total = 0;
  let found = false;
  const re = /([\d.]+)\s*(h|min|s|ms|µs|us|ns)\b/g;
  let m;
  while ((m = re.exec(s))) {
    const v = Number(m[1]);
    if (!Number.isFinite(v)) continue;
    found = true;
    const unit = m[2];
    total += unit === 'h' ? v * 3600 : unit === 'min' ? v * 60 : unit === 's' ? v : unit === 'ms' ? v / 1000 : unit === 'ns' ? v / 1e9 : v / 1e6;
  }
  return found ? total : null;
}

// pandas DataFrame text repr ends with "[17379 rows x 17 columns]" when truncated
export function parseFrameRepr(text) {
  const m = /\[(\d+) rows x (\d+) columns\]/.exec(text || '');
  return m ? { rows: Number(m[1]), cols: Number(m[2]) } : null;
}

// DataFrame.info() output
export function parseInfo(text) {
  const rows = /RangeIndex:\s*(\d+) entries/.exec(text || '') || /Int64Index:\s*(\d+) entries/.exec(text || '') || /Index:\s*(\d+) entries/.exec(text || '');
  const cols = /Data columns \(total (\d+) columns\)/.exec(text || '');
  if (!rows && !cols) return null;
  return { rows: rows ? Number(rows[1]) : null, cols: cols ? Number(cols[1]) : null };
}

// GridSearchCV(verbose>=1): "Fitting 5 folds for each of 54 candidates, totalling 270 fits"
export function parseVerbose(text) {
  const out = [];
  const re = /Fitting (\d+) folds for each of (\d+) candidates, totalling (\d+) fits/g;
  let m;
  while ((m = re.exec(text || ''))) out.push({ folds: Number(m[1]), candidates: Number(m[2]), fits: Number(m[3]) });
  return out;
}
