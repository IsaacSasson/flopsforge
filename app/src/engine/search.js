// Turns a search (or cross-validation call) into fits and seconds.

import { modelCost, parallelSpeedup, resolveJobs, calibrationGroup } from './cost.js';
import { ESTIMATORS } from './sklearn.js';
import { toJS, iterItems } from './interpreter.js';

const is = (v, t) => v !== null && typeof v === 'object' && v.t === t;
const isNum = v => typeof v === 'number' && Number.isFinite(v);
const MAX_ENUM = 5000;

// ---------- models ----------
export function resolveModel(value) {
  if (is(value, 'estimator')) return { kind: 'estimator', cls: value.cls, params: { ...value.params } };
  if (is(value, 'pipeline')) {
    const steps = value.steps.map(s => {
      if (is(s.model, 'estimator')) return { name: s.name, cls: s.model.cls, params: { ...s.model.params } };
      if (s.model === 'passthrough' || s.model === null) return { name: s.name, cls: 'passthrough', params: {} };
      return { name: s.name, cls: null, params: {} };
    });
    return { kind: 'pipeline', steps, cached: !!value.cached };
  }
  return null;
}

export function modelLabel(model) {
  if (!model) return 'Unknown model';
  if (model.kind === 'estimator') return model.cls;
  const named = model.steps.filter(s => s.cls && s.cls !== 'passthrough').map(s => s.cls);
  return named.join(' → ');
}

export function finalEstimator(model) {
  if (!model) return null;
  if (model.kind === 'estimator') return model;
  for (let i = model.steps.length - 1; i >= 0; i--) {
    const s = model.steps[i];
    if (s.cls && s.cls !== 'passthrough') return s;
  }
  return null;
}

function applyParams(model, params) {
  if (model.kind === 'estimator') {
    const p = { ...model.params };
    for (const [k, v] of Object.entries(params)) if (!k.includes('__')) p[k] = v;
    return { kind: 'estimator', cls: model.cls, params: p };
  }
  const steps = model.steps.map(s => ({ ...s, params: { ...s.params } }));
  for (const [k, v] of Object.entries(params)) {
    if (k.includes('__')) {
      const [step, ...rest] = k.split('__');
      const st = steps.find(s => s.name === step);
      if (st) st.params[rest.join('__')] = v;
    } else {
      const st = steps.find(s => s.name === k);
      if (st && is(v, 'estimator')) { st.cls = v.cls; st.params = { ...v.params }; }
      else if (st && (v === 'passthrough' || v === null)) { st.cls = 'passthrough'; st.params = {}; }
    }
  }
  return { kind: 'pipeline', steps };
}

// ---------- parameter spaces ----------
function valuesOf(v) {
  if (is(v, 'dist')) return { dist: v };
  const items = iterItems(v);
  if (items) return items.map(x => (is(x, 'estimator') ? x : toJS(x)));
  if (v === null || typeof v !== 'object') return [v];
  return null;
}

// Returns { subgrids: [{ keys, values: [array | {dist}] }], size, hasDist, unknown }
export function paramSpace(gridValue) {
  const dicts = is(gridValue, 'dict') ? [gridValue] : (iterItems(gridValue) || []).filter(d => is(d, 'dict'));
  if (!dicts.length) return { subgrids: [], size: 0, hasDist: false, unknown: true };
  let size = 0;
  let hasDist = false;
  let unknown = false;
  const subgrids = dicts.map(d => {
    const keys = d.keys.map(String);
    const values = d.values.map(valuesOf);
    let s = 1;
    values.forEach((v, i) => {
      if (v === null) { unknown = true; values[i] = [undefined]; }
      else if (!Array.isArray(v)) { hasDist = true; s = Infinity; }
      else s *= Math.max(1, v.length);
    });
    size += s;
    return { keys, values };
  });
  return { subgrids, size, hasDist, unknown };
}

function* enumerate(space) {
  for (const sg of space.subgrids) {
    const idx = sg.values.map(() => 0);
    const lens = sg.values.map(v => (Array.isArray(v) ? v.length : 1));
    if (lens.some(l => l === 0)) continue;
    for (;;) {
      const params = {};
      sg.keys.forEach((k, i) => { const v = sg.values[i]; params[k] = Array.isArray(v) ? v[idx[i]] : undefined; });
      yield params;
      let j = idx.length - 1;
      while (j >= 0) {
        idx[j]++;
        if (idx[j] < lens[j]) break;
        idx[j] = 0;
        j--;
      }
      if (j < 0) break;
    }
  }
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleDist(d, rnd) {
  const a = d.args || [];
  const kw = d.kwargs || {};
  const loc = kw.loc ?? (d.name === 'randint' ? undefined : a[0]) ?? 0;
  const scale = kw.scale ?? a[1] ?? 1;
  switch (d.name) {
    case 'randint': {
      const lo = kw.low ?? a[0] ?? 0;
      const hi = kw.high ?? a[1] ?? lo + 1;
      return Math.floor(lo + rnd() * Math.max(1, hi - lo));
    }
    case 'uniform': return loc + rnd() * scale;
    case 'loguniform': case 'reciprocal': {
      const lo = Math.max(1e-12, a[0] ?? kw.a ?? 1e-3);
      const hi = Math.max(lo, a[1] ?? kw.b ?? 1);
      return Math.exp(Math.log(lo) + rnd() * (Math.log(hi) - Math.log(lo)));
    }
    case 'expon': return loc + scale * -Math.log(1 - rnd());
    case 'norm': {
      const u = Math.max(1e-12, rnd());
      return loc + scale * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd());
    }
    case 'poisson': return Math.round(a[0] ?? kw.mu ?? 1);
    case 'geom': return Math.round(1 / (a[0] ?? kw.p ?? 0.5));
    default: return undefined;
  }
}

function sampleCandidate(space, rnd) {
  const sg = space.subgrids[Math.floor(rnd() * space.subgrids.length)];
  const params = {};
  sg.keys.forEach((k, i) => {
    const v = sg.values[i];
    if (Array.isArray(v)) params[k] = v[Math.floor(rnd() * v.length)];
    else {
      const x = sampleDist(v.dist, rnd);
      if (x !== undefined) params[k] = x;
    }
  });
  return params;
}

// ---------- folds ----------
export function foldPlan(cv, n) {
  const kfold = (k, label) => {
    const nVal = Math.ceil(n / k);
    return { splits: Array.from({ length: k }, () => ({ nFit: n - nVal, nVal })), folds: k, label };
  };
  if (cv === null || cv === undefined) return kfold(5, '5-fold (default)');
  if (isNum(cv)) return kfold(Math.max(2, Math.round(cv)), `${Math.round(cv)}-fold`);
  if (is(cv, 'cv')) {
    const p = cv.params || {};
    switch (cv.kind) {
      case 'kfold': return kfold(p.n_splits ?? 5, `${cv.cls}(n_splits=${p.n_splits ?? 5})`);
      case 'repeated': {
        const k = p.n_splits ?? 5;
        const r = p.n_repeats ?? 10;
        const base = kfold(k, '');
        return { splits: Array.from({ length: r }, () => base.splits).flat(), folds: k * r, label: `${cv.cls}: ${k} folds × ${r} repeats` };
      }
      case 'shuffle': {
        const k = p.n_splits ?? 10;
        let test = p.test_size;
        const train = p.train_size;
        if (test == null && train == null) test = 0.1;
        const nVal = test != null ? (test < 1 ? Math.ceil(test * n) : test) : n - (train < 1 ? Math.floor(train * n) : train);
        const nFit = train != null ? (train < 1 ? Math.floor(train * n) : train) : n - nVal;
        return { splits: Array.from({ length: k }, () => ({ nFit, nVal })), folds: k, label: `${cv.cls}(n_splits=${k})` };
      }
      case 'timeseries': {
        const k = p.n_splits ?? 5;
        const testSize = Math.floor(n / (k + 1));
        const splits = Array.from({ length: k }, (_, i) => ({ nFit: n - (k - i) * testSize, nVal: testSize }));
        return { splits, folds: k, label: `TimeSeriesSplit(n_splits=${k})` };
      }
      case 'loo':
        return { splits: [{ nFit: n - 1, nVal: 1, count: n }], folds: n, label: 'LeaveOneOut', loo: true };
      default: break;
    }
  }
  return { ...kfold(5, '5-fold (assumed)'), assumed: true };
}

// ---------- estimates ----------
function costFor(model, nFit, nVal, data) {
  return modelCost(model, { n: Math.max(2, nFit), nVal: Math.max(1, nVal), d: data.cols, binary: data.binary, classes: data.classes });
}

function candidateCost(model, params, plan, data, trainScore) {
  const m = applyParams(model, params);
  let fit = 0;
  let score = 0;
  let last = null;
  for (const sp of plan.splits) {
    const c = costFor(m, sp.nFit, sp.nVal, data);
    const mult = sp.count || 1;
    fit += c.fit * mult;
    score += c.score * mult;
    // return_train_score=True also scores every model on its own training rows
    if (trainScore) score += costFor(m, sp.nFit, sp.nFit, data).score * mult;
    last = c;
  }
  return { model: m, params, fit, score, total: fit + score, unit: last };
}

function speedups(machine, searchJobs, innerJobs, usesAllCores) {
  const outer = parallelSpeedup(searchJobs, machine);
  const inner = innerJobs != null ? parallelSpeedup(innerJobs, machine) : 1;
  const allCores = parallelSpeedup(-1, machine);
  let cv = Math.max(outer, inner);
  let refit = inner;
  if (usesAllCores) { cv = allCores; refit = allCores; }
  return { cv: Math.min(cv, allCores), refit: Math.min(refit, allCores), outer, inner };
}

// spec: { kind: 'grid'|'random'|'halving'|'halving-random'|'cv'|'fit'|'validation_curve'|'learning_curve', model, space?, nIter?, cv, searchJobs, returnTrainScore, factor?, refit?, bestParams? }
// data: { rows, cols, classes }
export function estimate(spec, data, machine) {
  const notes = [];
  const model = spec.model;
  if (!model) return { ok: false, reason: 'The model passed to this search could not be identified.' };
  if (!isNum(data.rows) || !isNum(data.cols)) return { ok: false, reason: 'The size of the training data is unknown.' };
  const n = data.rows;
  const plan = foldPlan(spec.cv, n);
  if (plan.assumed) notes.push('The cross-validation setting could not be read; assuming 5 folds.');
  const trainScore = !!spec.returnTrainScore;
  const unitProbe = costFor(model, n, Math.ceil(n / 5), data);
  if (unitProbe.sparseOneHot) {
    notes.push('Your OneHotEncoder hands the trees a sparse matrix, which they train on much more slowly: 6-9x slower for deep trees and about 2x for shallow ones, in a test on a coursework-sized table (14,000 rows). This estimate doesn\'t include that, so expect longer. To avoid it, add `sparse_threshold=0` to the ColumnTransformer (or use `OneHotEncoder(sparse_output=False)`).');
  }
  const fe = finalEstimator(model);
  const innerJobs = unitProbe.innerJobs;
  const sp = speedups(machine, spec.searchJobs, innerJobs, unitProbe.usesAllCores);

  let candidates = [];
  let nCandidates = 1;
  let expectation = null;
  let schedule = null;
  let cvSeconds = 0;
  let fitsCV = 0;
  let fitSeconds = 0;
  let scoreSeconds = 0;

  const space = spec.space;
  if (spec.kind === 'fit') {
    const c = costFor(model, n, 1, data);
    return finish({ nCandidates: 1, fitsCV: 0, refitFits: 1, cvSeconds: 0, refitSeconds: c.fit, candidates: [], fitSeconds: 0, scoreSeconds: 0 });
  }

  if (spec.kind === 'cv' || spec.kind === 'validation_curve' || spec.kind === 'learning_curve') {
    let paramList = [{}];
    if (spec.kind === 'validation_curve' && spec.paramName && Array.isArray(spec.paramRange)) {
      paramList = spec.paramRange.map(v => ({ [spec.paramName]: v }));
    }
    if (spec.kind === 'learning_curve') {
      const sizes = Array.isArray(spec.trainSizes) ? spec.trainSizes : [0.1, 0.325, 0.55, 0.775, 1.0];
      for (const s of sizes) {
        const frac = s <= 1 ? s : s / plan.splits[0].nFit;
        const subPlan = { splits: plan.splits.map(x => ({ nFit: Math.max(2, Math.round(x.nFit * frac)), nVal: x.nVal })) };
        const c = candidateCost(model, {}, subPlan, data, true);
        candidates.push({ ...c, label: `train size ${Math.round(frac * 100)}%` });
      }
    } else {
      candidates = paramList.map(p => candidateCost(model, p, plan, data, trainScore || spec.kind === 'validation_curve'));
    }
    nCandidates = candidates.length;
    candidates.forEach(c => { cvSeconds += c.total; fitSeconds += c.fit; scoreSeconds += c.score; });
    fitsCV = nCandidates * plan.folds;
    return finish({ nCandidates, fitsCV, refitFits: 0, cvSeconds, refitSeconds: 0, candidates, fitSeconds, scoreSeconds });
  }

  // searches
  if (!space || space.unknown || (!space.size && space.subgrids.length === 0)) {
    return { ok: false, reason: 'The parameter grid could not be read.' };
  }

  if (spec.kind === 'grid' || (spec.kind === 'random' && !space.hasDist && spec.nIter >= space.size)) {
    if (space.hasDist) return { ok: false, reason: 'This grid contains distributions, which only RandomizedSearchCV can sample.' };
    nCandidates = space.size;
    const all = space.size <= MAX_ENUM ? [...enumerate(space)] : null;
    if (all) {
      candidates = all.map(p => candidateCost(model, p, plan, data, trainScore));
    } else {
      const rnd = mulberry32(7);
      const sample = Array.from({ length: 2000 }, () => sampleCandidate(space, rnd));
      candidates = sample.map(p => candidateCost(model, p, plan, data, trainScore));
      expectation = { sampled: 2000, of: space.size };
      notes.push(`This grid has ${space.size.toLocaleString()} combinations; the estimate uses a random sample of 2,000.`);
    }
    const scale = expectation ? space.size / candidates.length : 1;
    candidates.forEach(c => { cvSeconds += c.total * scale; fitSeconds += c.fit * scale; scoreSeconds += c.score * scale; });
    fitsCV = nCandidates * plan.folds;
    if (spec.kind === 'random') notes.push(`n_iter=${spec.nIter} covers the whole grid of ${space.size}, so every combination is tried.`);
  } else if (spec.kind === 'random') {
    nCandidates = spec.nIter;
    let pool;
    if (!space.hasDist && space.size <= MAX_ENUM) pool = [...enumerate(space)];
    else {
      const rnd = mulberry32(11);
      pool = Array.from({ length: 600 }, () => sampleCandidate(space, rnd));
    }
    const costs = pool.map(p => candidateCost(model, p, plan, data, trainScore));
    const mean = k => costs.reduce((a, c) => a + c[k], 0) / costs.length;
    cvSeconds = mean('total') * nCandidates;
    fitSeconds = mean('fit') * nCandidates;
    scoreSeconds = mean('score') * nCandidates;
    candidates = costs;
    expectation = { randomIter: nCandidates, poolSize: costs.length };
    fitsCV = nCandidates * plan.folds;
    notes.push(`RandomizedSearchCV tries ${nCandidates} random combinations, so this is the expected time over all possible draws.`);
  } else if (spec.kind === 'halving' || spec.kind === 'halving-random') {
    const factor = isNum(spec.factor) && spec.factor > 1 ? spec.factor : 3;
    let pool;
    if (spec.kind === 'halving') {
      if (space.hasDist) return { ok: false, reason: 'HalvingGridSearchCV needs lists of values, not distributions.' };
      pool = space.size <= MAX_ENUM ? [...enumerate(space)] : null;
      if (!pool) return { ok: false, reason: 'This grid is too large to estimate a halving schedule for.' };
    } else {
      const rnd = mulberry32(13);
      const smallest = plan.folds * 2 * (fe && ESTIMATORS[fe.cls] && ESTIMATORS[fe.cls].task === 'classification' ? Math.max(2, data.classes || 2) : 1);
      const nc = spec.nCandidates === 'exhaust' || spec.nCandidates == null ? Math.max(1, Math.floor(n / smallest)) : spec.nCandidates;
      pool = Array.from({ length: Math.min(nc, 3000) }, () => sampleCandidate(space, rnd));
    }
    const minRes0 = plan.folds * 2 * (fe && ESTIMATORS[fe.cls] && ESTIMATORS[fe.cls].task === 'classification' ? Math.max(2, data.classes || 2) : 1);
    const nCand0 = pool.length;
    const required = 1 + Math.floor(Math.log(nCand0) / Math.log(factor) + 1e-9);
    let minRes = minRes0;
    if ((spec.minResources ?? (spec.kind === 'halving' ? 'exhaust' : 'smallest')) === 'exhaust') {
      minRes = Math.max(minRes0, Math.floor(n / factor ** (required - 1)));
    } else if (isNum(spec.minResources)) minRes = spec.minResources;
    const possible = 1 + Math.floor(Math.log(Math.floor(n / minRes)) / Math.log(factor) + 1e-9);
    const iterations = spec.aggressive ? required : Math.min(possible, required);
    // rank candidates by full-data cost; assume the larger (usually stronger) models survive
    const fullCost = pool.map(p => ({ p, c: candidateCost(model, p, plan, data, false).total }));
    fullCost.sort((a, b) => b.c - a.c);
    schedule = [];
    let alive = nCand0;
    for (let it = 0; it < iterations; it++) {
      const power = spec.aggressive ? Math.max(0, it - required + possible) : it;
      const nRes = Math.min(Math.floor(factor ** power * minRes), n);
      const subPlan = foldPlan(spec.cv, nRes);
      const survivors = fullCost.slice(0, alive).map(x => x.p);
      let secs = 0;
      for (const p of survivors) {
        const c = candidateCost(model, p, subPlan, data, trainScore);
        secs += c.total;
        fitSeconds += c.fit;
        scoreSeconds += c.score;
        if (it === 0) candidates.push(c);
      }
      schedule.push({ iteration: it, candidates: alive, rows: nRes, seconds: secs });
      cvSeconds += secs;
      fitsCV += alive * subPlan.folds;
      alive = Math.max(1, Math.ceil(alive / factor));
    }
    nCandidates = nCand0;
    notes.push('Halving keeps the best third of candidates each round on more rows. The estimate assumes the bigger models are the ones that survive.');
  }

  // refit on all training rows
  let refitSeconds = 0;
  let refitFits = 0;
  if (spec.refit !== false) {
    refitFits = 1;
    let refitParams = null;
    if (spec.bestParams && typeof spec.bestParams === 'object') refitParams = spec.bestParams;
    let refitModel;
    if (refitParams) refitModel = applyParams(model, refitParams);
    else {
      const most = candidates.reduce((a, c) => (!a || c.fit > a.fit ? c : a), null);
      refitModel = most ? most.model : model;
    }
    refitSeconds = costFor(refitModel, n, 1, data).fit;
  }
  return finish({ nCandidates, fitsCV, refitFits, cvSeconds, refitSeconds, candidates, fitSeconds, scoreSeconds });

  function finish(r) {
    const overhead = 0.001 * (r.fitsCV + r.refitFits) + (resolveJobs(spec.searchJobs, machine) > 1 ? 0.6 : 0);
    const refSeconds = r.cvSeconds / sp.cv + r.refitSeconds / sp.refit + overhead;
    const breakdown = paramBreakdown(r.candidates, spec);
    const facts = searchFacts(r, plan, unitProbe, model, data, spec, expectation);
    return {
      ok: true,
      kind: spec.kind,
      model,
      label: modelLabel(model),
      family: unitProbe.family,
      group: calibrationGroup(unitProbe.family),
      rough: !!unitProbe.rough,
      nCandidates: r.nCandidates,
      plan,
      folds: plan.folds,
      fitsCV: r.fitsCV,
      refitFits: r.refitFits,
      totalFits: r.fitsCV + r.refitFits,
      cvSecondsSequential: r.cvSeconds,
      refitSeconds: r.refitSeconds,
      fitSecondsSequential: r.fitSeconds,
      scoreSecondsSequential: r.scoreSeconds,
      overhead,
      speedup: sp,
      refSeconds,
      columnsToModel: unitProbe.columnsToModel,
      unknownWidth: unitProbe.unknownWidth,
      sparseOneHot: !!unitProbe.sparseOneHot,
      transformNotes: unitProbe.notes,
      slowCriterion: unitProbe.slowCriterion,
      notes,
      breakdown,
      facts,
      schedule,
      expectation,
      candidates: r.candidates.length <= 400 ? r.candidates.map(c => ({ params: c.params, fit: c.fit, score: c.score, total: c.total })) : [],
    };
  }
}

function paramBreakdown(candidates, spec) {
  if (!candidates || candidates.length < 2 || spec.kind === 'random') return [];
  const keys = new Set();
  candidates.forEach(c => Object.keys(c.params || {}).forEach(k => keys.add(k)));
  const total = candidates.reduce((a, c) => a + c.total, 0);
  const out = [];
  for (const k of keys) {
    const groups = new Map();
    for (const c of candidates) {
      const raw = c.params[k];
      const key = is(raw, 'estimator') ? raw.cls : JSON.stringify(raw === undefined ? null : raw);
      const g = groups.get(key) || { value: is(raw, 'estimator') ? raw.cls : raw, seconds: 0, count: 0 };
      g.seconds += c.total;
      g.count += 1;
      groups.set(key, g);
    }
    if (groups.size < 2) continue;
    const rows = [...groups.values()].map(g => ({ value: g.value, seconds: g.seconds, share: total ? g.seconds / total : 0, count: g.count }));
    const shares = rows.map(r => r.share);
    out.push({ param: k, rows, spread: Math.max(...shares) / Math.max(1e-9, Math.min(...shares)) });
  }
  out.sort((a, b) => b.spread - a.spread);
  return out;
}

function searchFacts(r, plan, unit, model, data, spec, expectation) {
  const facts = {};
  const fe = finalEstimator(model);
  const fam = unit.family;
  if (['forest', 'extratrees', 'gboost', 'adaboost', 'bagging', 'hgb', 'xgb'].includes(fam) && r.candidates.length) {
    let trees = 0;
    if (spec.kind === 'grid' || spec.kind === 'cv' || spec.kind === 'validation_curve') {
      for (const c of r.candidates) {
        const t = modelCost(c.model, { n: data.rows, nVal: 1, d: data.cols, binary: data.binary, classes: data.classes }).facts.trees || 0;
        trees += t * plan.folds;
      }
      if (expectation && expectation.sampled) trees *= expectation.of / r.candidates.length;
      facts.treesInCV = Math.round(trees);
    }
  }
  if (r.candidates.length) {
    const fits = r.candidates.map(c => c.fit / Math.max(1, plan.splits.reduce((a, s) => a + (s.count || 1), 0)));
    facts.cheapestFit = Math.min(...fits);
    facts.costliestFit = Math.max(...fits);
    const cheap = r.candidates[fits.indexOf(facts.cheapestFit)];
    const dear = r.candidates[fits.indexOf(facts.costliestFit)];
    facts.cheapestParams = cheap ? cheap.params : null;
    facts.costliestParams = dear ? dear.params : null;
  }
  const seq = r.fitSeconds + r.scoreSeconds;
  facts.scoringShare = seq > 0 ? r.scoreSeconds / seq : 0;
  facts.finalEstimator = fe ? fe.cls : null;
  facts.rowsPerFit = plan.splits[0] ? plan.splits[0].nFit : null;
  facts.rowsPerScore = plan.splits[0] ? plan.splits[0].nVal : null;
  if (unit.facts && unit.facts.featuresPerSplit) facts.featuresPerSplit = unit.facts.featuresPerSplit;
  if (unit.facts && unit.facts.algorithm) facts.knnAlgorithm = unit.facts.algorithm;
  return facts;
}
