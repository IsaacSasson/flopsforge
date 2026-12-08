// Run history. For every search that runs, FlopsForge keeps the estimate it showed before the search ran,
// the time the run really took, and its best CV score, so a student can see how close the estimate was
// and what a change did to time and accuracy, even after editing the original cell.
//
// Saved in the browser (chrome.storage.local, or localStorage on the web page). If the student agrees (the
// box on the first screen) and UPLOAD_URL is set, the same numbers go to the course spreadsheet as ONE row per
// student, sent again whenever a result comes in, so the row always holds all of their runs. Only numbers and
// model settings are sent: never code, variable names, notebook text or who the student is.

import { pyValue, fmtInt } from '../engine/index.js';
import { finalEstimator } from '../engine/search.js';
import { UPLOAD_URL } from './config.js';

const MAX_RUNS = 600;
const MAX_PENDING = 300;
const RETRY_MS = 60000;
const isNum = v => typeof v === 'number' && Number.isFinite(v);
const round = (v, d = 4) => (isNum(v) ? Number(v.toFixed(d)) : null);

// Columns of the spreadsheet, in order (store/upload_script.gs lists the same names)
export const UPLOAD_FIELDS = [
  'id', 'recorded_at', 'updated_at', 'ext_version', 'install_id', 'notebook_id', 'source', 'runtime_profile', 'speed_check_s',
  'search_id', 'group_id', 'run_in_group', 'search_type', 'model', 'family', 'model_settings', 'grid', 'fits', 'folds',
  'n_jobs', 'rows', 'cols', 'changes', 'est_shown_s', 'est_shown_low_s', 'est_shown_high_s', 'est_shown_from',
  'est_shown_at', 'est_after_s', 'est_after_from', 'real_s', 'real_from', 'cell_s', 'best_score', 'scoring',
];

// The student's row in the spreadsheet, in order (store/upload_script.gs lists the same names): a summary,
// every run in words (results), and every run in full (results_json, one object per run with the fields above)
export const STUDENT_FIELDS = [
  'install_id', 'updated_at', 'ext_version', 'first_run_at', 'last_run_at', 'notebooks', 'searches', 'runs', 'timed_runs',
  'reruns', 'runtime_profile', 'speed_check_s', 'total_real_s', 'median_est_off_pct', 'best_speedup_x', 'results', 'results_json',
];
const CELL_LIMIT = 45000; // a spreadsheet cell holds 50,000 characters

// Two 32-bit FNV-1a lanes: ids for telling runs apart, not for secrecy
export function hashStr(s) {
  let a = 0x811c9dc5;
  let b = 0x1b873593;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    a = Math.imul(a ^ c, 16777619);
    b = Math.imul(b ^ c, 2246822507);
  }
  return (a >>> 0).toString(16).padStart(8, '0') + (b >>> 0).toString(16).padStart(8, '0');
}

// One-way id for a notebook (its Drive file id never leaves the browser)
async function anonId(text) {
  try {
    const bytes = new TextEncoder().encode(`flopsforge:${text}`);
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    return [...new Uint8Array(digest)].slice(0, 8).map(x => x.toString(16).padStart(2, '0')).join('');
  } catch {
    return hashStr(`flopsforge:${text}`);
  }
}

function randomId() {
  try {
    return crypto.randomUUID();
  } catch {
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  }
}

// Which notebook a Colab tab shows: its Drive file id, or its path for GitHub and other sources
export function notebookKeyFromUrl(url) {
  try {
    const u = new URL(url);
    const fileId = new URLSearchParams(u.hash.replace(/^#/, '')).get('fileId');
    if (fileId) return `colab:${fileId}`;
    return `colab:${u.pathname}`;
  } catch {
    return null;
  }
}

// ---------- what a search is ----------
function estText(step) {
  if (!step) return '?';
  const params = Object.entries(step.params || {}).map(([k, v]) => `${k}=${pyValue(v)}`).join(', ');
  return `${step.cls || '?'}(${params})`;
}

export function modelSettings(model) {
  if (!model) return '';
  if (model.kind === 'pipeline') return model.steps.map(estText).join(' → ');
  return estText(model);
}

function gridOf(it) {
  const grid = {};
  for (const sg of (it.space && it.space.subgrids) || []) {
    sg.keys.forEach((k, i) => {
      const v = sg.values[i];
      grid[k] = Array.isArray(v) ? `[${v.map(pyValue).join(', ')}]` : pyValue(v && v.dist ? v.dist : v);
    });
  }
  return grid;
}

// The settings that define a version of a search. Any change makes a new version.
export function settingsOf(it) {
  const fe = finalEstimator(it.spec.model);
  return {
    search_type: it.cls,
    model: it.title,
    family: it.est.family || null,
    model_settings: modelSettings(it.spec.model),
    params: fe ? Object.fromEntries(Object.entries(fe.params || {}).map(([k, v]) => [k, pyValue(v)])) : {},
    grid: gridOf(it),
    fits: it.est.totalFits * (it.fitCount || 1),
    folds: isNum(it.est.folds) ? it.est.folds : null,
    n_jobs: isNum(it.spec.searchJobs) ? it.spec.searchJobs : null,
    rows: isNum(it.data.rows) ? it.data.rows : null,
    cols: isNum(it.data.cols) ? it.data.cols : null,
  };
}

const short = k => String(k).replace(/^.*__/, '');

// What changed from the group's first run, in a few words ("n_jobs=-1 · 3-fold CV")
export function changesText(first, cur) {
  if (!first || first === cur) return 'first run';
  const out = [];
  if (first.search_type !== cur.search_type) out.push(cur.search_type);
  if (first.folds !== cur.folds && cur.folds != null) out.push(`${cur.folds}-fold CV`);
  if (first.n_jobs !== cur.n_jobs) out.push(`n_jobs=${cur.n_jobs == null ? 'None' : cur.n_jobs}`);
  if (first.rows !== cur.rows && cur.rows != null) out.push(`${fmtInt(cur.rows)} rows`);
  const fp = first.params || {};
  const cp = cur.params || {};
  for (const k of new Set([...Object.keys(fp), ...Object.keys(cp)])) {
    if (fp[k] !== cp[k]) out.push(`${short(k)}=${cp[k] ?? 'default'}`);
  }
  const fg = first.grid || {};
  const cg = cur.grid || {};
  for (const k of new Set([...Object.keys(fg), ...Object.keys(cg)])) {
    if (fg[k] === cg[k]) continue;
    out.push(cg[k] === undefined ? `no ${short(k)} grid` : `${short(k)}: ${cg[k]}`);
  }
  const uniq = [...new Set(out)];
  out.length = 0;
  out.push(...uniq);
  if (!out.length) return 'same settings';
  return out.length > 3 ? `${out.slice(0, 3).join(' · ')} · +${out.length - 3} more` : out.join(' · ');
}

// ---------- storage ----------
export function makeStorage(mode) {
  if (mode === 'extension') {
    return {
      get: keys => chrome.storage.local.get(keys),
      set: obj => chrome.storage.local.set(obj),
    };
  }
  return {
    async get(keys) {
      const out = {};
      for (const k of keys) {
        try {
          const v = localStorage.getItem(k);
          if (v != null) out[k] = JSON.parse(v);
        } catch {
          // unreadable or blocked storage: start empty
        }
      }
      return out;
    },
    async set(obj) {
      for (const [k, v] of Object.entries(obj)) {
        try {
          localStorage.setItem(k, JSON.stringify(v));
        } catch {
          // storage full or blocked: history just won't persist
        }
      }
    },
  };
}

export class History {
  constructor(storage, { version = '0', uploadUrl = UPLOAD_URL, fetchImpl } = {}) {
    this.storage = storage;
    this.version = version;
    this.uploadUrl = uploadUrl;
    this.fetch = fetchImpl || ((...a) => fetch(...a));
    this.runs = [];
    this.pending = {};
    this.installId = null;
    this.consent = null; // null: not asked yet; true or false once the student chooses
    this.flushing = false;
    this.lastFailure = 0;
    this.lastError = null;
    this.onChange = null;
    this.ready = this.load();
  }

  async load() {
    let saved = {};
    try {
      saved = (await this.storage.get(['ffInstall', 'ffConsent', 'ffRuns', 'ffPending'])) || {};
    } catch {
      saved = {};
    }
    this.runs = Array.isArray(saved.ffRuns) ? saved.ffRuns : [];
    this.pending = saved.ffPending && typeof saved.ffPending === 'object' ? saved.ffPending : {};
    this.consent = saved.ffConsent === true ? true : saved.ffConsent === false ? false : null;
    this.installId = saved.ffInstall || randomId();
    if (!saved.ffInstall) await this.safeSet({ ffInstall: this.installId });
  }

  async safeSet(obj) {
    try {
      await this.storage.set(obj);
    } catch {
      // storage unavailable
    }
  }

  async save() {
    if (this.runs.length > MAX_RUNS) this.runs = this.runs.slice(-MAX_RUNS);
    const keys = Object.keys(this.pending);
    if (keys.length > MAX_PENDING) {
      keys.sort((a, b) => this.pending[a].at - this.pending[b].at).slice(0, keys.length - MAX_PENDING).forEach(k => delete this.pending[k]);
    }
    await this.safeSet({ ffRuns: this.runs, ffPending: this.pending });
  }

  get canUpload() {
    return !!this.uploadUrl;
  }

  async setConsent(value) {
    await this.ready;
    this.consent = value;
    await this.safeSet({ ffConsent: value });
    if (value) this.flush(true);
  }

  runsFor(nbKey) {
    return this.runs.filter(r => r._nb === nbKey);
  }

  stats() {
    const all = this.runs;
    return { total: all.length, sent: all.filter(r => r.sent).length, waiting: all.filter(r => !r.sent).length, lastError: this.lastError };
  }

  // Called after every analysis. ctx: { nbKey, source, machine, speedCheck, cells }
  // Returns how many runs were added or updated.
  async observe(report, ctx) {
    await this.ready;
    if (!report || !ctx || !ctx.nbKey) return 0;
    const nbId = await anonId(ctx.nbKey);
    const now = new Date().toISOString();
    let changed = 0;
    let pendingChanged = false;
    for (const it of report.items) {
      if (!it.est || !it.est.ok) continue;
      const st = settingsOf(it);
      const sig = JSON.stringify(st);
      const pk = hashStr(`${ctx.nbKey}|${it.varName || ''}|${sig}`);
      // the estimate for these settings before they have run: what the student saw (or would have)
      const keepEstimate = () => {
        const snap = { s: round(it.seconds), lo: round(it.low), hi: round(it.high), how: (it.calibration && it.calibration.how) || null, at: now };
        const old = this.pending[pk];
        if (!old || old.s !== snap.s || old.how !== snap.how) {
          this.pending[pk] = snap;
          pendingChanged = true;
        }
      };
      if (!it.executed) { keepEstimate(); continue; }
      if (it.interrupted) continue;
      const cell = (ctx.cells || [])[it.cell] || {};
      const real = it.measured ? round(it.measured.seconds) : null;
      const score = scoreForRun(it, ctx.cells || []);
      const cellS = isNum(cell.elapsed_ms) ? round(cell.elapsed_ms / 1000) : null;
      if (real == null && score == null && cellS == null) continue;
      const after = it.check ? round(it.check.predicted) : null;
      const afterFrom = it.check && it.calibration ? it.calibration.how : null;
      // A run is one execution of the cell. Run in this kernel session, it has an execution count (unique
      // within the session), so a run is that count plus the search's place in the cell. Colab drops every
      // execution count when a notebook is reopened (checked on live Colab), so a cell that ran in an earlier
      // session is matched by its output instead: same search (variable and place in the cell, which tells
      // apart the searches of a loop), same printed time and Colab run time.
      // Settings stay out of both: Colab keeps a cell's old output after its code is edited, and that output
      // must not be saved as a run of the new settings.
      const pos = report.items.filter(x => x.cell === it.cell).indexOf(it);
      const numbered = isNum(cell.execution_count);
      const runKey = numbered ? hashStr(`${ctx.nbKey}|run|${cell.execution_count}|${pos}`) : null;
      const out = real != null || cellS != null ? `${real}|${cellS}` : `score:${score}`;
      const varName = it.varName || null;
      const rec = this.runs.find(r => r._nb === ctx.nbKey && r._out === out && (numbered ? r._run === runKey : r._var === varName && (r._pos ?? 0) === pos));
      if (rec && rec._sig !== sig) {
        // edited since it ran: the output on screen belongs to the old code
        keepEstimate();
        continue;
      }
      if (rec) {
        // the same run read again: fill in what has appeared since (a score printed in a later cell, say)
        let upd = false;
        if (rec.real_s == null && real != null) { rec.real_s = real; rec.real_from = it.measured.source || null; upd = true; }
        if (rec.best_score == null && score != null) { rec.best_score = score; upd = true; }
        if (rec.cell_s == null && cellS != null) { rec.cell_s = cellS; upd = true; }
        if (after != null && (rec.est_after_s == null || Math.abs(rec.est_after_s - after) > 0.05 * after)) { rec.est_after_s = after; rec.est_after_from = afterFrom; upd = true; }
        if (upd) {
          rec.updated_at = now;
          rec.sent = false;
          changed++;
        }
        continue;
      }
      const shown = this.pending[pk] || null;
      if (shown) {
        delete this.pending[pk];
        pendingChanged = true;
      }
      const groupId = hashStr(`${ctx.nbKey}|${it.title}|${it.est.family}`);
      const earlier = this.runs.filter(r => r._nb === ctx.nbKey && r.group_id === groupId);
      const id = hashStr(`${runKey || pk}|${real}|${now}`);
      const scoringArg = (it.args || []).find(a => a.name === 'scoring');
      this.runs.push({
        id,
        recorded_at: now,
        updated_at: now,
        ext_version: this.version,
        install_id: this.installId,
        notebook_id: nbId,
        source: ctx.source || null,
        runtime_profile: ctx.machine || null,
        speed_check_s: ctx.speedCheck && isNum(ctx.speedCheck.seconds) ? round(ctx.speedCheck.seconds) : null,
        search_id: hashStr(`${ctx.nbKey}|${it.varName || it.cls}|${it.title}`),
        group_id: groupId,
        run_in_group: earlier.length + 1,
        search_type: st.search_type,
        model: st.model,
        family: st.family,
        model_settings: st.model_settings,
        grid: st.grid,
        fits: st.fits,
        folds: st.folds,
        n_jobs: st.n_jobs,
        rows: st.rows,
        cols: st.cols,
        changes: changesText(earlier[0] ? earlier[0]._settings : null, earlier[0] ? st : null),
        est_shown_s: shown ? shown.s : null,
        est_shown_low_s: shown ? shown.lo : null,
        est_shown_high_s: shown ? shown.hi : null,
        est_shown_from: shown ? shown.how : null,
        est_shown_at: shown ? shown.at : null,
        est_after_s: after,
        est_after_from: afterFrom,
        real_s: real,
        real_from: real != null ? it.measured.source || null : null,
        cell_s: cellS,
        best_score: score,
        scoring: scoringArg ? String(scoringArg.cellText ?? scoringArg.text ?? '').replace(/^['"]|['"]$/g, '') || null : null,
        // kept on this computer only, never uploaded
        _nb: ctx.nbKey,
        _run: runKey,
        _var: varName,
        _pos: pos,
        _cell: it.cellNumber ?? null,
        _settings: st,
        _sig: sig,
        _out: out,
        sent: false,
      });
      changed++;
    }
    if (changed || pendingChanged) await this.save();
    if (changed) this.flush(true);
    return changed;
  }

  // Sends the student's row (every run, not just the new ones) when anything changed, if the student agreed.
  // The sheet keeps one row per install ID and replaces it each time. Failures retry later; nothing is lost.
  async flush(force = false) {
    await this.ready;
    if (!this.uploadUrl || this.consent !== true || this.flushing) return false;
    if (!force && Date.now() - this.lastFailure < RETRY_MS) return false;
    const unsent = this.runs.filter(r => !r.sent).map(r => [r, r.updated_at]);
    if (!unsent.length) return true;
    this.flushing = true;
    try {
      const student = studentRow(this.runs, { installId: this.installId, version: this.version });
      // text/plain keeps this a simple request (no preflight); the script parses the JSON body
      const res = await this.fetch(this.uploadUrl, { method: 'POST', body: JSON.stringify({ student }) });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const reply = typeof res.json === 'function' ? await res.json().catch(() => null) : null;
      if (reply && reply.ok === false) throw new Error(reply.error || 'rejected');
      const stamp = new Date().toISOString();
      // a run that changed while this was in flight goes in the next send
      for (const [r, at] of unsent) if (r.updated_at === at) r.sent = stamp;
      this.lastError = null;
      await this.save();
      if (this.onChange) this.onChange();
      return true;
    } catch (err) {
      this.lastFailure = Date.now();
      this.lastError = String(err && err.message ? err.message : err);
      return false;
    } finally {
      this.flushing = false;
    }
  }
}

// The best score of this run: printed in the search's own cell, or by a cell that ran after it. A cell that
// last ran before the search printed an older run's score. Without execution counts, the last print counts.
function scoreForRun(it, cells) {
  const prints = (it.printed && it.printed.bestScores) || [];
  if (!prints.length) return it.printed && isNum(it.printed.bestScore) ? round(it.printed.bestScore, 6) : null;
  const count = i => (cells[i] && isNum(cells[i].execution_count) ? cells[i].execution_count : null);
  const own = count(it.cell);
  if (own == null) return round(prints[prints.length - 1].value, 6);
  let best = null;
  for (const p of prints) {
    const c = p.cell === it.cell ? own : count(p.cell);
    if (c == null || c < own) continue;
    if (!best || c >= best.c) best = { c, value: p.value };
  }
  return best ? round(best.value, 6) : null;
}

export function toUpload(r) {
  const out = {};
  for (const f of UPLOAD_FIELDS) {
    const v = r[f];
    out[f] = v && typeof v === 'object' ? JSON.stringify(v) : v ?? null;
  }
  return out;
}

const shortTime = s => (!isNum(s) ? 'no time' : s < 60 ? `${Number(s.toFixed(1))}s` : s < 3600 ? `${Number((s / 60).toFixed(1))}m` : `${Number((s / 3600).toFixed(2))}h`);

// One row for the student: a summary of all their runs, plus each run (oldest first) in words and in full.
// If the runs don't fit in a cell, the oldest are left out of the two run columns (the summary still counts them).
export function studentRow(runs, { installId, version }) {
  const all = [...runs].sort((a, b) => String(a.recorded_at).localeCompare(String(b.recorded_at)));
  const latest = key => { for (let i = all.length - 1; i >= 0; i--) if (all[i][key] != null) return all[i][key]; return null; };
  const timed = all.filter(r => isNum(r.real_s));
  const off = accuracyRows(all).map(a => Math.abs(a.err));
  let speedup = null;
  for (const g of groupRuns(all)) {
    const t = g.runs.filter(r => isNum(r.real_s) && r.real_s > 0);
    if (t.length >= 2) speedup = Math.max(speedup ?? 0, t[0].real_s / t[t.length - 1].real_s);
  }
  const words = r => {
    const est = isNum(r.est_shown_s) ? r.est_shown_s : r.est_after_s;
    const bits = [`${r.model || 'search'} #${r.run_in_group}: ${shortTime(r.real_s ?? r.cell_s)}`];
    if (isNum(est)) bits.push(`est ${shortTime(est)}`);
    if (isNum(r.best_score)) bits.push(`score ${Number(r.best_score.toFixed(4))}`);
    if (r.changes && r.run_in_group > 1) bits.push(String(r.changes));
    return bits.length > 1 ? `${bits[0]} (${bits.slice(1).join(', ')})` : bits[0];
  };
  const full = r => {
    const o = toUpload(r);
    delete o.install_id;
    delete o.ext_version;
    for (const k of Object.keys(o)) if (o[k] == null) delete o[k];
    return o;
  };
  let kept = all;
  let text = kept.map(words).join(' | ');
  let json = JSON.stringify(kept.map(full));
  while (kept.length > 1 && (json.length > CELL_LIMIT || text.length > CELL_LIMIT)) {
    kept = kept.slice(Math.ceil(kept.length / 10));
    text = `(${all.length - kept.length} older runs left out) ` + kept.map(words).join(' | ');
    json = JSON.stringify(kept.map(full));
  }
  return {
    install_id: installId,
    updated_at: new Date().toISOString(),
    ext_version: version,
    first_run_at: all.length ? all[0].recorded_at : null,
    last_run_at: all.length ? all[all.length - 1].recorded_at : null,
    notebooks: new Set(all.map(r => r.notebook_id)).size,
    searches: new Set(all.map(r => r.group_id)).size,
    runs: all.length,
    timed_runs: timed.length,
    reruns: all.filter(r => r.run_in_group > 1).length,
    runtime_profile: latest('runtime_profile'),
    speed_check_s: latest('speed_check_s'),
    total_real_s: timed.length ? round(timed.reduce((t, r) => t + r.real_s, 0), 2) : null,
    median_est_off_pct: off.length ? round(median(off) * 100, 1) : null,
    best_speedup_x: speedup != null ? round(speedup, 2) : null,
    results: text,
    results_json: json,
  };
}

// ---------- reading the history ----------
// Runs with both an estimate and a real time. Prefers the estimate shown before the run.
export function accuracyRows(runs) {
  return runs.filter(r => isNum(r.real_s) && r.real_s > 0 && (isNum(r.est_shown_s) || isNum(r.est_after_s))).map(r => {
    const shown = isNum(r.est_shown_s);
    const est = shown ? r.est_shown_s : r.est_after_s;
    return { run: r, est, real: r.real_s, err: est / r.real_s - 1, shown };
  });
}

export function median(xs) {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Runs of the same model in a notebook, oldest first: the versions a student tried
export function groupRuns(runs) {
  const map = new Map();
  for (const r of runs) {
    if (!map.has(r.group_id)) map.set(r.group_id, { id: r.group_id, model: r.model, runs: [] });
    map.get(r.group_id).runs.push(r);
  }
  for (const g of map.values()) g.runs.sort((a, b) => String(a.recorded_at).localeCompare(String(b.recorded_at)));
  return [...map.values()];
}

export function toCSV(runs) {
  const cols = [...UPLOAD_FIELDS.filter(f => f !== 'install_id'), 'variable', 'cell'];
  const esc = v => {
    if (v == null) return '';
    const s = typeof v === 'object' ? JSON.stringify(v) : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [cols.join(',')];
  for (const r of runs) {
    const up = toUpload(r);
    lines.push(cols.map(c => (c === 'variable' ? esc(r._var) : c === 'cell' ? esc(r._cell) : esc(up[c]))).join(','));
  }
  return `${lines.join('\n')}\n`;
}
