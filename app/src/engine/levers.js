// "What could you change?" Alternatives to a search, each re-estimated with the same model
// and calibration so the predicted savings are comparable.

import { estimate, finalEstimator } from './search.js';
import { pyValue, fmtPct } from './format.js';
import { PROFILES } from './cost.js';

const isNum = v => typeof v === 'number' && Number.isFinite(v);

const GENERIC_NAMES = /^(gs|grid|grids|search|grid_search|gridsearch|gscv|grid_cv|cv|clf|model|reg|est|searcher|tuner|g|s)$/i;
const SHORT_NAMES = [
  [/^RandomForest/, 'rf'], [/^ExtraTrees/, 'et'], [/^DecisionTree/, 'dt'], [/^HistGradientBoosting/, 'hgb'],
  [/^GradientBoosting/, 'gb'], [/^KNeighbors/, 'knn'], [/^(SVR|SVC|LinearSVR|LinearSVC)$/, 'svm'],
  [/^LogisticRegression/, 'logreg'], [/^XGB/, 'xgb'], [/^LGBM/, 'lgbm'],
];

// A name for the new search that says what it is, so the original search stays for comparison
function newSearchName(item, suffix) {
  let base = null;
  if (item.varName && !GENERIC_NAMES.test(item.varName)) base = item.varName.replace(/_(gs|grid|search|gscv|cv|grid_search|model)$/i, '') || item.varName;
  if (!base) {
    const fin = finalEstimator(item.spec && item.spec.model);
    const cls = fin && fin.cls ? fin.cls : '';
    const hit = SHORT_NAMES.find(([re]) => re.test(cls));
    base = hit ? hit[1] : cls ? cls.toLowerCase() : 'model';
  }
  return `${base}_${suffix}`;
}

// Each suggestion is a complete cell to paste at the end of the notebook. The model and grid are written
// out because the original call often names loop variables or helper-function parameters (estimator,
// param_grid) that a new cell can't see. The printed time lets the panel compare predicted with measured.
function searchCell(item, { suffix, cls, set = {}, remove = [], filter = null, imports = [], setup = [], fitX, fitY } = {}) {
  const name = newSearchName(item, suffix);
  const searchCls = cls || item.cls;
  const SKIP = new Set(['estimator', 'param_grid', 'param_distributions']);
  const estArg = item.args.find(a => a.name === 'estimator');
  const gridArg = item.args.find(a => a.name === 'param_grid' || a.name === 'param_distributions');
  const estText = item.modelText || (estArg ? estArg.text : 'estimator');
  const literal = item.space ? gridLiteral(item.space, filter) : null;
  let gridLines;
  if (literal && !literal.includes('...') && item.space.subgrids.length === 1) {
    // one setting per line reads better in the narrow panel than a wrapped one-line dict
    const sg = item.space.subgrids[0];
    gridLines = ['    {', ...sg.keys.map((k, i) => `        '${k}': ${pyValue(sg.values[i].filter(v => !filter || filter(k, v)))},`), '    },'];
  } else {
    gridLines = [`    ${literal && !literal.includes('...') ? literal : gridArg ? gridArg.text : 'param_grid'},`];
  }
  const opts = [];
  const seen = new Set();
  for (const a of item.args) {
    if (!a.name || SKIP.has(a.name) || remove.includes(a.name)) continue;
    const text = Object.prototype.hasOwnProperty.call(set, a.name) ? set[a.name] : a.cellText !== undefined ? a.cellText : a.text;
    if (text == null) continue; // a helper-function parameter with no value a new cell can name
    opts.push(`${a.name}=${text}`);
    seen.add(a.name);
  }
  for (const [k, v] of Object.entries(set)) if (!seen.has(k) && !remove.includes(k)) opts.push(`${k}=${v}`);
  const x = fitX || item.fitXText || 'X_train';
  const y = fitY || item.fitYText || 'y_train';
  return [
    ...imports,
    'import time',
    `from sklearn.model_selection import ${searchCls}`,
    '',
    ...setup,
    `${name} = ${searchCls}(`,
    `    ${estText},`,
    ...gridLines,
    ...(opts.length ? [`    ${opts.join(', ')},`] : []),
    ')',
    'start = time.time()',
    `${name}.fit(${x}, ${y})`,
    'elapsed = time.time() - start',
    `print(f"${name}: {elapsed:.1f} s, best CV score {${name}.best_score_:.4f}")`,
  ].join('\n');
}

function gridLiteral(space, filter) {
  const dicts = space.subgrids.map(sg => {
    const entries = sg.keys.map((k, i) => {
      const vals = Array.isArray(sg.values[i]) ? sg.values[i].filter(v => !filter || filter(k, v)) : null;
      return `'${k}': ${vals ? pyValue(vals) : '...'}`;
    });
    return `{${entries.join(', ')}}`;
  });
  return dicts.length === 1 ? dicts[0] : `[${dicts.join(', ')}]`;
}

function filteredSpace(space, filter) {
  let size = 0;
  const subgrids = space.subgrids.map(sg => {
    const values = sg.values.map((v, i) => (Array.isArray(v) ? v.filter(x => filter(sg.keys[i], x)) : v));
    size += values.reduce((acc, v) => acc * (Array.isArray(v) ? v.length : Infinity), 1);
    return { keys: sg.keys, values };
  });
  return { ...space, subgrids, size };
}

const ACC = {
  parallel: 'Same results. Only the speed changes.',
  randomized: 'Tries a random subset, so it can miss the single best combination. Compare its best CV score with the full grid\'s to see what you gave up.',
  halving: 'Early rounds judge models on small samples, so a model that only shines with lots of data can be dropped too soon.',
  folds: 'Tries the same combinations, but each model trains on two-thirds of the rows instead of four-fifths, so CV scores come out a little lower and noisier.',
  sample: 'Settings that depend on data size (like min_samples_leaf or n_neighbors) can shift. Confirm the winner with a final fit on all rows.',
};

// item: analyzed search item; ctx: { machine, factor (time multiplier), data, evidence }
export function buildLevers(item, ctx) {
  const out = [];
  if (!item.est || !item.est.ok || item.kind !== 'search') return out;
  const base = item.spec;
  const current = item.est.refSeconds * ctx.factor; // same calibration as the alternatives below
  const run = spec => {
    const e = estimate(spec, ctx.data, ctx.machine);
    return e.ok ? e.refSeconds * ctx.factor : null;
  };
  const push = (lever) => {
    if (!isNum(lever.seconds)) return;
    lever.saved = current - lever.seconds;
    lever.savedPct = current > 0 ? lever.saved / current : 0;
    if (lever.saved <= current * 0.03 && !lever.keepEvenIfSmall) return;
    out.push(lever);
  };
  const est = item.est;
  const nCand = est.nCandidates;
  const machine = ctx.machine;

  // 1. use every core
  const jobsNow = base.searchJobs;
  if ((jobsNow == null || jobsNow === 1) && machine.logical > 1) {
    const secs = run({ ...base, searchJobs: -1 });
    const small = machine.physical <= 1;
    push({
      id: 'parallel',
      title: 'Run fits in parallel with n_jobs=-1',
      how: `Lets scikit-learn train several fits at once on this machine's ${machine.logical} ${machine.logical === 1 ? 'core' : 'logical cores'}.${small ? ' This runtime has only one physical core, so the gain is small.' : ''}`,
      accuracy: ACC.parallel,
      code: searchCell(item, { suffix: 'parallel', set: { n_jobs: '-1' } }),
      seconds: secs,
      risk: 'none',
      keepEvenIfSmall: true,
    });
  }

  if (base.kind === 'grid') {
    // 2. RandomizedSearchCV
    if (nCand >= 12) {
      const nIter = Math.max(10, Math.round(nCand / 5));
      if (nIter < nCand) {
        const secs = run({ ...base, kind: 'random', nIter });
        push({
          id: 'randomized',
          title: `Try ${nIter} random combinations with RandomizedSearchCV`,
          how: `Samples ${nIter} of the ${nCand} combinations instead of trying all of them.`,
          accuracy: ACC.randomized,
          code: searchCell(item, { suffix: 'random', cls: 'RandomizedSearchCV', set: { n_iter: String(nIter), random_state: '42' } }),
          seconds: secs,
          risk: 'medium',
        });
      }
    }
    // 3. HalvingGridSearchCV
    if (nCand >= 9 && ctx.data.rows >= 1000) {
      const secs = run({ ...base, kind: 'halving', factor: 3, returnTrainScore: false });
      push({
        id: 'halving',
        title: 'Weed out weak combinations early with HalvingGridSearchCV',
        how: 'Tries every combination on a small sample, keeps the best third, and repeats on more rows.',
        accuracy: ACC.halving,
        code: searchCell(item, { suffix: 'halving', cls: 'HalvingGridSearchCV', set: { factor: '3', random_state: '42' }, remove: ['n_iter'], imports: ['from sklearn.experimental import enable_halving_search_cv  # noqa: F401'] }),
        seconds: secs,
        risk: 'medium',
      });
    }
  }

  // 4. fewer folds
  if (est.plan && est.folds >= 4 && !est.plan.loo && (base.cv == null || isNum(base.cv) || (base.cv && base.cv.kind === 'kfold'))) {
    const secs = run({ ...base, cv: 3 });
    push({
      id: 'folds',
      title: 'Use 3-fold instead of ' + est.folds + '-fold cross-validation',
      how: `Each combination is fit 3 times instead of ${est.folds}, on smaller training sets.`,
      accuracy: ACC.folds,
      code: searchCell(item, { suffix: 'cv3', set: { cv: '3' } }),
      seconds: secs,
      risk: 'low',
    });
  }

  // 5. evidence from an earlier search: deep trees already won
  if (base.kind === 'grid' && ['forest', 'extratrees', 'gboost'].includes(est.family) && ctx.evidence && ctx.evidence.deepTreesWon) {
    const depthKey = item.space.subgrids[0].keys.find(k => k === 'max_depth' || k.endsWith('__max_depth'));
    if (depthKey) {
      const shallow = v => isNum(v) && v <= 5;
      const vals = item.space.subgrids[0].values[item.space.subgrids[0].keys.indexOf(depthKey)];
      if (Array.isArray(vals) && vals.some(shallow) && vals.some(v => !shallow(v))) {
        const filter = (k, v) => !(k === depthKey && shallow(v));
        const space = filteredSpace(item.space, filter);
        const secs = run({ ...base, space });
        const ev = ctx.evidence.deepTreesWon;
        const shallowVals = vals.filter(shallow);
        push({
          id: 'prune-depth',
          title: `Skip shallow trees (max_depth ${shallowVals.length > 1 ? `${Math.min(...shallowVals)}–${Math.max(...shallowVals)}` : shallowVals[0]})`,
          how: `Your ${ev.label} search${ev.cellNumber ? ` in cell ${ev.cellNumber}` : ''} picked max_depth=${pyValue(ev.depth)}, so shallow trees are unlikely to win here.`,
          accuracy: 'Low risk, given that evidence from your own notebook.',
          code: searchCell(item, { suffix: 'deep', filter }),
          seconds: secs,
          risk: 'low',
          evidence: true,
        });
      }
    }
  }

  // 6. drop the largest ensemble size. Only for size-like parameters, where the costliest value buys
  // diminishing returns; dropping the costliest depth or leaf size would often drop the best setting.
  if (base.kind === 'grid' && est.breakdown && est.breakdown.length) {
    const top = est.breakdown.find(b => b.rows.length >= 3 && /(^|__)(n_estimators|max_iter)$/.test(b.param));
    if (top) {
      const costliest = top.rows.reduce((a, r) => (r.share > a.share ? r : a), top.rows[0]);
      const filter = (k, v) => !(k === top.param && JSON.stringify(v) === JSON.stringify(costliest.value));
      const space = filteredSpace(item.space, filter);
      if (space.size > 0) {
        const secs = run({ ...base, space });
        const shortName = top.param.replace(/^[^_]+__/, '');
        const accuracy = /n_estimators$/.test(top.param)
          ? 'More trees rarely make a forest worse, but the gains level off. Compare the CV scores for the two largest values before deciding.'
          : 'More boosting iterations usually help up to a point; compare the CV scores for the two largest values before deciding.';
        push({
          id: 'drop-costliest',
          title: `Drop ${shortName}=${pyValue(costliest.value)}`,
          how: `That value alone takes ${fmtPct(costliest.share)} of the search time.`,
          accuracy,
          code: searchCell(item, { suffix: 'trimmed', filter }),
          seconds: secs,
          risk: 'medium',
        });
      }
    }
  }

  // 7. a coarse first pass on a sample (only for long searches, and not when the data already is one)
  if (current > 300 && ctx.data.rows >= 2000 && !ctx.data.sampleOf) {
    const frac = 0.3;
    const e = estimate(base, { ...ctx.data, rows: Math.round(ctx.data.rows * frac) }, machine);
    if (e.ok) {
      const x = item.fitXText || 'X_train';
      const y = item.fitYText || 'y_train';
      push({
        id: 'sample',
        title: 'Tune on a 30% sample first',
        how: `Run the same search on ${Math.round(ctx.data.rows * frac).toLocaleString('en-US')} rows to narrow the grid, then refit the winner on all rows.`,
        accuracy: ACC.sample,
        code: searchCell(item, {
          suffix: 'sample',
          imports: ['from sklearn.model_selection import train_test_split'],
          setup: [`X_small, _, y_small, _ = train_test_split(${x}, ${y}, train_size=0.3, random_state=42)`],
          fitX: 'X_small',
          fitY: 'y_small',
        }),
        seconds: e.refSeconds * ctx.factor,
        risk: 'medium',
      });
    }
  }

  out.sort((a, b) => b.saved - a.saved);
  return out;
}

export function profileFor(id) {
  return PROFILES[id] || PROFILES['colab-cpu'];
}
