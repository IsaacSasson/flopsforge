// Entry point: notebook JSON in, report out. Pure functions; no DOM, no network.

import { interpretNotebook } from './interpreter.js';
import { estimate, paramSpace, resolveModel, modelLabel, finalEstimator } from './search.js';
import { PROFILES, REFERENCE_MACHINE, SPEED_CHECK_MARKER, SPEED_CHECK_VERSION, SPEED_CHECK_REF_SECONDS } from './cost.js';
import { buildLevers } from './levers.js';
import { fitsFormula, whyLines, breakdownView } from './explain.js';
import { ESTIMATORS, KNOWN_FILES } from './sklearn.js';
import { fmtInt } from './format.js';
import { cellOutputs } from './outputs.js';

export { fmtSeconds, fmtSecondsCoarse, fmtRange, fmtInt, fmtPct, pyValue, paramsText } from './format.js';
export { PROFILES, REFERENCE_MACHINE, SPEED_CHECK_SNIPPET } from './cost.js';

// The speed-check cell: its printed time calibrates the runtime; its own fits are not a search.
// Only readings from the current snippet version count; an older version's reading is reported as stale.
function findSpeedCheck(cells) {
  let found = null;
  let stale = null;
  const cellsToSkip = new Set();
  const current = new RegExp(`${SPEED_CHECK_MARKER} ${SPEED_CHECK_VERSION}:\\s*([\\d.]+)\\s*s`);
  const anyVersion = new RegExp(`${SPEED_CHECK_MARKER}(?: v\\d+)?:\\s*[\\d.]+\\s*s`);
  for (const c of cells) {
    if (!c.source.includes(SPEED_CHECK_MARKER)) continue;
    cellsToSkip.add(c.index);
    const out = cellOutputs(c.outputs).stdout;
    const m = current.exec(out);
    if (m && Number(m[1]) > 0) found = { seconds: Number(m[1]), cell: c.index, cellNumber: c.displayIndex, factor: Number(m[1]) / SPEED_CHECK_REF_SECONDS };
    else if (anyVersion.test(out)) stale = { cell: c.index, cellNumber: c.displayIndex };
  }
  return { speedCheck: found, staleSpeedCheck: found ? null : stale, cellsToSkip };
}

const isNum = v => typeof v === 'number' && Number.isFinite(v);
const is = (v, t) => v !== null && typeof v === 'object' && v.t === t;

const SEARCH_KIND = {
  GridSearchCV: 'grid',
  RandomizedSearchCV: 'random',
  HalvingGridSearchCV: 'halving',
  HalvingRandomSearchCV: 'halving-random',
  BayesSearchCV: 'random',
};

export function normalizeNotebook(nb) {
  const cells = Array.isArray(nb) ? nb : (nb && nb.cells) || [];
  let codeNo = 0;
  const out = [];
  cells.forEach((c, i) => {
    const type = c.cell_type || c.cellType;
    if (type !== 'code') return;
    codeNo++;
    const source = Array.isArray(c.source) ? c.source.join('') : String(c.source || '');
    out.push({ index: i, displayIndex: codeNo, source, outputs: c.outputs || [], executionCount: c.execution_count ?? c.executionCount ?? null });
  });
  return out;
}

function frameDescription(fr) {
  if (!fr) return 'unknown';
  if (fr.shapeSource) return fr.shapeSource;
  const base = fr.splitOf && fr.splitOf.source ? fr.splitOf.source : fr.source;
  if (fr.splitRole === 'train' && fr.splitFraction) return `the ${Math.round(fr.splitFraction * 100)}% training split of ${base}`;
  return base || 'the notebook';
}

// How many columns hold only two values (0/1 flags, get_dummies columns), when the names are known.
// Trees treat those as cheap (see treeColumnWeight in cost.js).
function binaryColumns(fr) {
  if (!is(fr, 'frame') || !Array.isArray(fr.columns) || fr.columns.length !== fr.cols) return null;
  const known = Object.values(KNOWN_FILES).find(k => fr.columns.some(c => k.columns.includes(c) || k.cardinality[String(c).replace(/_[^_]+$/, '')]));
  if (!known) return null;
  return fr.columns.filter(c => known.cardinality[c] === 2 || (!known.columns.includes(c) && known.cardinality[String(c).replace(/_[^_]+$/, '')])).length;
}

// The data a fit sees must be traced from the code (or printed shapes) or entered by the student.
// Guessing it from another frame in the notebook produces confident nonsense, so unknown means ask.
// fullRows: a dataset's source -> its rows before any split or sample (from the interpreter)
function resolveData(X, options, fullRows) {
  const o = options.data || {};
  if (o.force && isNum(o.rows) && isNum(o.cols)) return { rows: o.rows, cols: o.cols, source: 'entered by you', classes: o.classes || 2, known: true };
  let rows = is(X, 'frame') || is(X, 'series') ? X.rows : null;
  let cols = is(X, 'frame') ? X.cols : is(X, 'series') && isNum(X.rows) ? 1 : null;
  let source = is(X, 'frame') || is(X, 'series') ? frameDescription(X) : null;
  // Under 45% of the dataset's rows is a sample the student took (a train split keeps 70-80%), so it is
  // already a speed-up and shouldn't be suggested again
  const full = is(X, 'frame') && fullRows ? fullRows.get(X.source) : null;
  const sampleOf = isNum(full) && isNum(rows) && rows < full * 0.45 ? rows / full : null;
  if (sampleOf) source = X.shapeSource ? `${X.shapeSource}, a ${Math.round(sampleOf * 100)}% sample of ${X.source}` : `a ${Math.round(sampleOf * 100)}% sample of ${X.source}`;
  if (!isNum(rows) && isNum(o.rows)) { rows = o.rows; source = 'entered by you'; }
  if (!isNum(cols) && isNum(o.cols)) { cols = o.cols; source = 'entered by you'; }
  const binary = source === 'entered by you' ? null : binaryColumns(X);
  return { rows, cols, binary, source: source || 'unknown', classes: o.classes || 2, known: isNum(rows) && isNum(cols), sampleOf: source === 'entered by you' ? null : sampleOf, fullRows: sampleOf ? full : null };
}

function textOf(v) {
  return v && v.text ? v.text : null;
}

export function analyzeNotebook(nb, options = {}) {
  const machineId = options.machine && PROFILES[options.machine] ? options.machine : 'colab-cpu';
  const machine = { id: machineId, ...PROFILES[machineId], ...(options.machineOverride || {}) };
  const cells = normalizeNotebook(nb);
  const { speedCheck, staleSpeedCheck, cellsToSkip } = findSpeedCheck(cells);
  const run = interpretNotebook(cells);
  run.searches = run.searches.filter(s => !cellsToSkip.has(s.cell));
  run.evaluations = run.evaluations.filter(e => !cellsToSkip.has(e.cell));
  const cellNo = new Map(cells.map(c => [c.index, c.displayIndex]));
  const cellInfo = new Map(run.cells.map(c => [c.index, c]));

  // most recent training data with a known size: only used to pre-fill the data form, never as an assumption
  const fallbackFrame = (() => {
    let best = null;
    for (const s of [...run.searches, ...run.evaluations]) {
      for (const f of s.fits || []) {
        if (is(f.X, 'frame') && isNum(f.X.rows) && isNum(f.X.cols)) best = { rows: f.X.rows, cols: f.X.cols, source: frameDescription(f.X) };
      }
    }
    return best;
  })();

  const items = [];
  const unfit = [];
  for (const s of run.searches) {
    if (!s.fits.length) { unfit.push({ cls: s.cls, varName: s.varName, cell: s.cell, cellNumber: cellNo.get(s.cell) }); continue; }
    const model = resolveModel(s.estimator);
    const space = paramSpace(s.grid);
    const ev = s.fits[0];
    const data = resolveData(ev.X, options, run.fullRows);
    const kind = SEARCH_KIND[s.cls] || 'grid';
    const spec = {
      kind,
      model,
      space,
      nIter: isNum(s.opts.n_iter) ? s.opts.n_iter : 10,
      cv: s.opts.cv,
      searchJobs: isNum(s.opts.n_jobs) ? s.opts.n_jobs : null,
      returnTrainScore: s.opts.return_train_score === true,
      factor: s.opts.factor,
      refit: s.opts.refit !== false,
      minResources: s.opts.min_resources,
      aggressive: s.opts.aggressive_elimination === true,
      nCandidates: s.opts.n_candidates,
      bestParams: s.printed.bestParams || null,
    };
    items.push({
      id: s.id,
      kind: 'search',
      cls: s.cls,
      varName: s.varName,
      globalName: s.globalName || null,
      cell: s.cell,
      cellNumber: cellNo.get(s.cell),
      title: `${model ? labelFor(model, space ? space.subgrids.flatMap(sg => sg.keys) : []) : 'Unknown model'}`,
      modelText: textOf(s.estimator),
      callText: s.callText,
      args: s.args,
      gridVar: s.gridVar,
      gridKwName: s.args.some(a => a.name === 'param_distributions') ? 'param_distributions' : 'param_grid',
      space,
      spec,
      data,
      fitEvents: s.fits,
      fitCount: s.fits.length,
      fitXText: ev.xText || null,
      fitYText: ev.yText || null,
      printed: s.printed,
      verbose: s.verbose || null,
      executed: s.fits.some(f => f.executed),
      interrupted: s.fits.some(f => f.interrupted),
    });
  }
  for (const e of run.evaluations) {
    const model = resolveModel(e.model);
    if (!model) continue;
    const ev = e.fits[0];
    const data = resolveData(ev.X, options, run.fullRows);
    const kind = e.kind === 'fit' ? 'fit' : e.kind === 'validation_curve' ? 'validation_curve' : e.kind === 'learning_curve' ? 'learning_curve' : 'cv';
    const spec = { kind, model, cv: e.cv, searchJobs: isNum(e.nJobs) ? e.nJobs : null, returnTrainScore: e.returnTrainScore, paramName: e.paramName, paramRange: e.paramRange, trainSizes: e.trainSizes };
    items.push({
      id: e.id,
      kind: e.kind === 'fit' ? 'fit' : 'cv',
      cls: e.kind === 'fit' ? `${labelFor(model)}.fit` : e.kind,
      varName: e.varName,
      cell: e.cell,
      cellNumber: cellNo.get(e.cell),
      title: labelFor(model, e.paramName ? [e.paramName] : []),
      modelText: textOf(e.model),
      callText: e.nodeText,
      args: [],
      space: null,
      spec,
      data,
      fitEvents: e.fits,
      fitCount: 1,
      printed: {},
      executed: e.fits.some(f => f.executed),
      interrupted: e.fits.some(f => f.interrupted),
    });
  }

  // estimates at reference speed (with this machine's parallelism)
  for (const item of items) {
    item.est = item.data.known ? estimate(item.spec, item.data, machine) : { ok: false, reason: 'The size of the training data is unknown. Enter it under "Data" below.', needsData: true };
    if (item.est.ok) item.est.refSeconds *= item.fitCount;
  }

  // link printed timings to the fits they cover
  const owner = new Map();
  items.forEach(it => it.fitEvents.forEach(ev => owner.set(ev, it)));
  const allEvents = items.flatMap(it => it.fitEvents);
  const groupTimings = [];
  for (const t of run.timings) {
    const inside = allEvents.filter(ev => ev.stmt > t.from && ev.stmt < t.to);
    if (!inside.length) continue;
    const owners = [...new Set(inside.map(ev => owner.get(ev)))];
    const span = t.to - t.from;
    if (owners.length === 1) {
      const it = owners[0];
      if (!it.measured || span < it.measured.span) it.measured = { seconds: t.seconds, source: t.source, text: t.text || null, span };
    } else {
      groupTimings.push({ items: owners.map(o => o.id), seconds: t.seconds, source: t.source });
    }
  }

  // calibration: machine speed learned from measured runs (leave-one-out for each prediction)
  // A random or halving search's estimate is an average over which combinations it happens to try, so its
  // measured time says as much about the draw as about the machine: it doesn't calibrate other searches.
  const drawDependent = it => it.est.kind === 'halving' || it.est.kind === 'halving-random'
    || (it.est.kind === 'random' && !(it.space && isNum(it.space.size) && it.est.nCandidates >= it.space.size));
  const usable = items.filter(it => it.measured && it.est.ok && !it.interrupted && it.measured.seconds >= 0.3 && it.est.refSeconds > 0 && !drawDependent(it));
  const ratio = it => it.measured.seconds / it.est.refSeconds;
  const combine = list => {
    let wsum = 0;
    let acc = 0;
    for (const m of list) {
      const w = Math.sqrt(m.measured.seconds);
      acc += w * Math.log(ratio(m));
      wsum += w;
    }
    return wsum ? Math.exp(acc / wsum) : null;
  };
  // preference: a measured search of the same kind > the speed-check cell > other measured searches > the profile's guess
  const calibrationFor = (item, excludeSelf = true) => {
    const pool = usable.filter(m => !(excludeSelf && m === item));
    const same = pool.filter(m => m.est.group === item.est.group);
    if (same.length) return { factor: combine(same), how: 'same', from: same.map(m => m.id) };
    if (speedCheck) return { factor: speedCheck.factor, how: 'check', from: [] };
    if (pool.length) return { factor: combine(pool), how: 'other', from: pool.map(m => m.id) };
    return { factor: machine.speed, how: 'profile', from: [] };
  };

  const evidence = deepTreeEvidence(items, cellNo);
  for (const item of items) {
    if (!item.est.ok) {
      item.factor = machine.speed;
      continue;
    }
    const cal = calibrationFor(item, true);
    item.calibration = cal;
    item.factor = cal.factor;
    item.seconds = item.est.refSeconds * cal.factor;
    if (cal.how === 'same') { item.low = item.seconds * 0.78; item.high = item.seconds * 1.28; }
    else if (cal.how === 'check') { item.low = item.seconds * (item.est.group === 'trees' ? 0.75 : 0.6); item.high = item.seconds * (item.est.group === 'trees' ? 1.33 : 1.6); }
    else if (cal.how === 'other') { item.low = item.seconds * 0.6; item.high = item.seconds * 1.6; }
    else { item.low = item.est.refSeconds * machine.range[0]; item.high = item.est.refSeconds * machine.range[1]; }
    if (item.est.rough) { item.low *= 0.5; item.high *= 2; }
    if (item.est.sparseOneHot) item.high = Math.max(item.high, item.seconds * 9); // see makesSparseOneHot in cost.js
    if (item.measured && !item.interrupted) {
      item.check = { predicted: item.seconds, measured: item.measured.seconds, error: item.seconds / item.measured.seconds - 1 };
    }
    const ev = evidence && evidence.cell < item.cell ? evidence : null;
    // Only the predicted-vs-measured check leaves a search's own time out. Suggestions use every measurement,
    // so a pasted suggestion's card predicts the same time the suggestion promised.
    const leverFactor = item.measured && !item.interrupted ? calibrationFor(item, false).factor : cal.factor;
    item.levers = item.kind === 'search' ? buildLevers(item, { machine, factor: leverFactor, data: item.data, evidence: { deepTreesWon: ev } }) : [];
    item.explain = { formula: fitsFormula(item), why: whyLines(item), breakdown: breakdownView(item) };
  }

  // before vs. after: a later search of the same model is compared with the earlier one, on time and
  // best CV score (how to check that a speed-up didn't cost accuracy)
  const searchItems = items.filter(i => i.kind === 'search' && i.est.ok);
  const ran = it => !!(it.measured && !it.interrupted);
  for (const it of searchItems) {
    const earlier = searchItems.filter(b => b !== it && b.cell < it.cell && b.title === it.title && b.est.family === it.est.family);
    if (!earlier.length) continue;
    const base = earlier.find(ran) || earlier[0];
    const caveats = [];
    if (base.est.folds !== it.est.folds) caveats.push(`This search uses ${it.est.folds}-fold cross-validation and the original ${base.est.folds}-fold, so its models train on ${it.est.folds < base.est.folds ? 'fewer' : 'more'} rows and the scores aren't exactly like for like.`);
    if (isNum(it.data.rows) && isNum(base.data.rows) && it.data.rows < base.data.rows * 0.9) caveats.push(`Its best score comes from a ${fmtInt(it.data.rows)}-row sample. Refit the winning settings on all ${fmtInt(base.data.rows)} rows before trusting the comparison.`);
    const scoreOf = x => (x.printed && isNum(x.printed.bestScore) ? x.printed.bestScore : null);
    it.compare = {
      base: { id: base.id, varName: base.varName, globalName: base.globalName, cellNumber: base.cellNumber, seconds: ran(base) ? base.measured.seconds : base.seconds, measured: ran(base), score: scoreOf(base) },
      now: { seconds: ran(it) ? it.measured.seconds : it.seconds, measured: ran(it), score: scoreOf(it), globalName: it.globalName },
      scoring: (it.args.find(a => a.name === 'scoring') || {}).cellText ?? (it.args.find(a => a.name === 'scoring') || {}).text ?? null,
      caveats,
    };
    (base.comparedIn = base.comparedIn || []).push({ id: it.id, varName: it.varName, cellNumber: it.cellNumber });
  }

  // totals
  const ok = items.filter(i => i.est.ok);
  const total = ok.reduce((a, i) => a + i.seconds, 0);
  const low = ok.reduce((a, i) => a + i.low, 0);
  const high = ok.reduce((a, i) => a + i.high, 0);
  const fits = ok.reduce((a, i) => a + i.est.totalFits * (i.fitCount || 1), 0);
  const bottleneck = ok.reduce((a, i) => (!a || i.seconds > a.seconds ? i : a), null);
  const remaining = ok.filter(i => !i.measured).reduce((a, i) => a + i.seconds, 0);
  const measuredTotal = ok.filter(i => i.measured).reduce((a, i) => a + i.measured.seconds, 0);

  const globalFactor = usable.length ? combine(usable) : null;

  return {
    machine,
    reference: REFERENCE_MACHINE,
    calibration: {
      calibrated: usable.length > 0 || !!speedCheck,
      factor: globalFactor ?? (speedCheck ? speedCheck.factor : null),
      sources: usable.map(m => ({ id: m.id, label: m.varName || m.title, seconds: m.measured.seconds, cellNumber: m.cellNumber, group: m.est.group })),
      speedCheck,
      staleSpeedCheck,
    },
    items,
    unfit,
    groupTimings,
    totals: {
      seconds: total,
      low,
      high,
      fits,
      count: ok.length,
      remaining,
      measured: measuredTotal,
      bottleneck: bottleneck ? { id: bottleneck.id, share: total ? bottleneck.seconds / total : 0 } : null,
    },
    issues: run.issues,
    cells: run.cells.map(c => ({ ...c, cellNumber: cellNo.get(c.index) })),
    needsData: items.some(i => i.est.needsData),
    dataGuess: fallbackFrame,
  };
}

// variedKeys: parameters a search or curve changes, so the label doesn't claim one fixed value
function labelFor(model, variedKeys = []) {
  const fe = finalEstimator(model);
  if (!fe) return 'Unknown model';
  const spec = ESTIMATORS[fe.cls];
  const base = spec ? spec.label : fe.cls;
  if (model.kind === 'pipeline') {
    const poly = model.steps.find(s => s.cls === 'PolynomialFeatures');
    if (poly) {
      const varied = variedKeys.some(k => k === `${poly.name}__degree`);
      return varied ? `${base} with polynomial features` : `${base} with degree-${poly.params.degree ?? 2} polynomial features`;
    }
  }
  return base;
}

// An earlier tree search that printed best_params_ with deep trees is evidence for pruning shallow depths later
function deepTreeEvidence(items, cellNo) {
  for (const it of items) {
    if (it.kind !== 'search' || !it.est || !it.est.ok) continue;
    if (!['tree', 'forest', 'extratrees'].includes(it.est.family)) continue;
    const bp = it.printed && it.printed.bestParams;
    if (!bp || typeof bp !== 'object') continue;
    const key = Object.keys(bp).find(k => k === 'max_depth' || k.endsWith('__max_depth'));
    if (!key) continue;
    const d = bp[key];
    if (d === null || (isNum(d) && d >= 10)) {
      return { cell: it.cell, cellNumber: cellNo.get(it.cell), label: it.varName ? `\`${it.varName}\` (${it.title.toLowerCase()})` : it.title.toLowerCase(), depth: d };
    }
  }
  return null;
}

export { fmtInt as formatInt };
