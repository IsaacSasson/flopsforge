// Cost model: seconds for one fit and one scoring pass of a model, on the reference machine
// (one core of an AMD Ryzen 5 3600, scikit-learn 1.3), plus machine profiles and parallel speed-up.
//
// Tree, forest, KNN and Ridge constants were fit to 100+ timed configurations of the
// Bike Sharing lab (13,903 x 12). Per-configuration median error 6%; search totals within 1%.
// Other families use rough, physically motivated formulas and are flagged `rough`.

import { ESTIMATORS } from './sklearn.js';

export const REFERENCE_MACHINE = 'one core of an AMD Ryzen 5 3600 running scikit-learn 1.3';

const TREE = {
  cLevel: 2.76e-8,   // s per (row x feature x level): sorting/partitioning at each depth level
  cNode: 3.563e-7,   // s per (feature x node): per-node work
  slack: 1.298,      // extra levels beyond log2(rows/leaf) for unbalanced trees
  dtFixed: 0.001011, // per DecisionTree fit
  forestFixed: 1.9e-7,
  perTree: 0.001374, // per tree inside a forest
  cPred: 1.58e-8,    // s per (tree x row x path level) when predicting
  dtScoreFixed: 0.00217,
  forestScoreFixed: 0.002134,
};
const BOOTSTRAP_UNIQUE = 1 - Math.exp(-1); // ~63.2% of rows appear in a bootstrap sample

const KNN = { fitAt: 0.041, refN: 11122, refD: 12, perRow: 5.914e-5, perRowK: 4.577e-6, brute: 2.5e-10 };
const LINEAR = { a: 0.004001, b: 4.274e-8, c: 1.138e-11, s0: 0.00252, s1: 1.454e-8 };

// ---------- machine profiles ----------
// speed: time multiplier vs. the reference core (higher = slower). range: plausible spread.
export const PROFILES = {
  'colab-cpu': { label: 'Colab standard runtime', short: 'Colab standard · 2 vCPU', phrase: "Colab's standard runtime", detail: '2 vCPUs (1 physical core)', speed: 1.6, range: [1.25, 2.1], physical: 1, logical: 2 },
  'colab-highram': { label: 'Colab high-RAM runtime', short: 'Colab high-RAM · 8 vCPU', phrase: "Colab's high-RAM runtime", detail: '8 vCPUs (4 physical cores)', speed: 1.5, range: [1.2, 2.0], physical: 4, logical: 8 },
  'laptop': { label: 'Laptop', short: 'Laptop · 4 cores', phrase: 'a typical laptop', detail: '4 cores, 8 threads', speed: 1.3, range: [0.9, 2.0], physical: 4, logical: 8 },
  'apple': { label: 'Mac with Apple silicon', short: 'Mac, Apple silicon', phrase: 'a Mac with Apple silicon', detail: '8 cores', speed: 0.8, range: [0.6, 1.1], physical: 8, logical: 8 },
  'desktop': { label: 'Desktop', short: 'Desktop · 6 cores', phrase: 'a 6-core desktop', detail: '6 cores, 12 threads (the reference machine)', speed: 1.0, range: [0.8, 1.25], physical: 6, logical: 12 },
};

// Speed-up from running `jobs` workers. Fit to a measured 4.8x for n_jobs=-1 on 6 cores / 12 threads.
// Extra hardware threads beyond physical cores add little for this kind of work.
export function parallelSpeedup(jobs, machine) {
  const logical = machine.logical || 1;
  const physical = machine.physical || 1;
  let j = jobs == null ? 1 : jobs;
  if (j < 0) j = Math.max(1, logical + 1 + j); // -1 => all, -2 => all but one
  j = Math.max(1, Math.min(j, logical));
  return 1 + (Math.min(j, physical) - 1) * 0.63 + Math.max(0, j - physical) * 0.12;
}

export function resolveJobs(jobs, machine) {
  if (jobs == null) return 1;
  if (jobs < 0) return Math.max(1, (machine.logical || 1) + 1 + jobs);
  return Math.max(1, Math.min(jobs, machine.logical || 1));
}

// ---------- helpers ----------
// Yes/no columns (one-hot dummies, 0/1 flags) are cheap for trees: two values sort fast and a column is
// constant below the split that used it. On Lab 2-shaped synthetic data (13,903 rows, the same columns and
// value counts), one-hot encoding the five categorical columns with pd.get_dummies (12 -> 53 columns, 49 of
// them yes/no) made forests and single trees 1.4-1.9x slower (about 1.7x typical), where counting columns
// predicts 4.4x. So a yes/no column costs about a quarter of another column. The tree constants were fit on
// Lab 2's raw columns (3 of the 12 are yes/no), so the weighted count is normalized to exactly 12 there.
const BINARY_WEIGHT = 0.25;
const LAB2_COLUMN_MIX = 12 / (9 + 3 * BINARY_WEIGHT);
export function treeColumnWeight(d, binary) {
  if (typeof binary !== 'number' || !Number.isFinite(binary) || binary < 0 || binary > d || d <= 0) return 1;
  return ((d - binary + BINARY_WEIGHT * binary) * LAB2_COLUMN_MIX) / d;
}

function treeCore(n, d, depth, leaf, maxLeafNodes, levelFactor = 1) {
  n = Math.max(2, n);
  d = Math.max(1, d);
  leaf = Math.max(1, leaf);
  const fullLevels = Math.log2(Math.max(2, n / leaf)) + TREE.slack;
  const levels = depth == null ? fullLevels : Math.min(depth, fullLevels);
  let nodes = depth == null ? (2 * n) / leaf : Math.min(2 ** (depth + 1) - 1, (2 * n) / leaf);
  if (maxLeafNodes) nodes = Math.min(nodes, 2 * maxLeafNodes - 1);
  return TREE.cLevel * levelFactor * n * d * levels + TREE.cNode * d * nodes;
}

function pathLength(n, depth, leaf) {
  const full = Math.log2(Math.max(2, n / Math.max(1, leaf))) + 1;
  return depth == null ? full : Math.min(depth, full);
}

function num(v, fallback) {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function depthOf(v) {
  if (v == null) return null;
  const x = num(v, null);
  if (x == null || x < 0) return null; // LightGBM uses -1 for "no limit"
  return x;
}

export function featuresPerSplit(maxFeatures, d) {
  if (maxFeatures == null) return d;
  // Python's 1.0 (all features, the RandomForestRegressor default) and 1 (one feature) are the same
  // number in JavaScript. One feature per split is almost never intended, so 1 means "all".
  if (maxFeatures === 1) return d;
  if (typeof maxFeatures === 'string') {
    if (maxFeatures === 'sqrt' || maxFeatures === 'auto') return Math.max(1, Math.floor(Math.sqrt(d)));
    if (maxFeatures === 'log2') return Math.max(1, Math.floor(Math.log2(d)));
    return d;
  }
  if (Number.isInteger(maxFeatures) && maxFeatures >= 1) return Math.min(maxFeatures, d);
  if (maxFeatures > 0 && maxFeatures <= 1) return Math.max(1, Math.floor(maxFeatures * d));
  return d;
}

function effectiveLeaf(params, n) {
  let leaf = params.min_samples_leaf;
  if (typeof leaf === 'number' && leaf > 0 && leaf < 1) leaf = Math.ceil(leaf * n);
  leaf = num(leaf, 1);
  let split = params.min_samples_split;
  if (typeof split === 'number' && split > 0 && split < 1) split = Math.ceil(split * n);
  split = num(split, 2);
  return Math.max(1, leaf, split / 2);
}

function combos(n, k) {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}

// ---------- column transforms in pipelines ----------
// returns { p: columns out, fit: s, score: s, note? }
export function transformCost(spec, params, n, nVal, p) {
  const fam = spec.family;
  if (fam === 'scaler') return { p, fit: 1e-9 * n * p, score: 1e-9 * nVal * p };
  if (fam === 'poly') {
    const deg = Math.max(1, Math.round(num(params.degree, 2)));
    let out = params.interaction_only
      ? Array.from({ length: deg + 1 }, (_, k) => combos(p, k)).reduce((a, b) => a + b, 0)
      : combos(p + deg, deg);
    if (params.include_bias === false) out -= 1;
    return { p: out, fit: 2e-9 * n * out, score: 2e-9 * nVal * out, note: `PolynomialFeatures(degree=${deg}) turns ${p} columns into ${out}` };
  }
  if (fam === 'spline') {
    const out = p * (num(params.n_knots, 5) + num(params.degree, 3) - 1);
    return { p: out, fit: 3e-9 * n * out, score: 3e-9 * nVal * out, note: `SplineTransformer turns ${p} columns into ${out}` };
  }
  if (fam === 'reduce') {
    let k = params.n_components;
    k = Number.isInteger(k) && k > 0 ? Math.min(k, p) : Math.max(1, Math.ceil(p / 2));
    return { p: k, fit: 2e-9 * n * p * p + 1e-9 * p ** 3, score: 1e-9 * nVal * p * k };
  }
  if (fam === 'select') {
    const k = params.k === 'all' ? p : Math.min(num(params.k, 10), p);
    return { p: k, fit: 2e-9 * n * p, score: 1e-9 * nVal * p };
  }
  if (fam === 'bins') {
    const out = params.encode === 'ordinal' ? p : p * num(params.n_bins, 5);
    return { p: out, fit: 2e-9 * n * p, score: 1e-9 * nVal * p };
  }
  if (fam === 'unknownWidth') {
    return { p, fit: 5e-9 * n * p, score: 2e-9 * nVal * p, unknownWidth: true, note: `${spec.label} changes the column count in a way the estimate can't see` };
  }
  return { p, fit: 0, score: 0 };
}

// ---------- estimators ----------
// model: { cls, params } where params already include defaults and grid values
// ctx: { n (rows fit on), nVal (rows scored), d (columns in), classes }
// returns { fit, score, rough, family, innerJobs, usesAllCores, facts: {...} }
export function estimatorCost(model, ctx) {
  const spec = ESTIMATORS[model.cls];
  const params = model.params || {};
  const { n, nVal } = ctx;
  const d = Math.max(1, ctx.d);
  const classes = Math.max(2, ctx.classes || 2);
  const K = spec && spec.task === 'classification' && classes > 2 ? classes : 1;
  if (!spec) {
    return { fit: 0.01 + 1e-7 * n * d, score: 0.002 + 1e-8 * nVal * d, rough: true, family: 'unknown', facts: {} };
  }
  const fam = spec.family;
  const leaf = effectiveLeaf(params, n);
  const depth = depthOf(params.max_depth);
  const crit = params.criterion === 'absolute_error' || params.criterion === 'mae' ? 12 : 1;
  const maxLeaf = num(params.max_leaf_nodes, null);
  const colWeight = treeColumnWeight(d, ctx.binary);

  switch (fam) {
    case 'tree': {
      const dEval = featuresPerSplit(params.max_features, d);
      return {
        fit: TREE.dtFixed + treeCore(n, dEval * colWeight, depth, leaf, maxLeaf, model.cls.startsWith('ExtraTree') ? 0.35 : 1) * crit,
        score: TREE.dtScoreFixed + TREE.cPred * nVal * pathLength(n, depth, leaf),
        family: fam,
        facts: { trees: 1, featuresPerSplit: dEval },
        slowCriterion: crit > 1,
      };
    }
    case 'forest':
    case 'extratrees': {
      const nEst = Math.max(1, Math.round(num(params.n_estimators, 100)));
      const dEval = featuresPerSplit(params.max_features, d);
      let frac = 1;
      if (typeof params.max_samples === 'number') frac = params.max_samples <= 1 ? params.max_samples : Math.min(1, params.max_samples / n);
      const boot = params.bootstrap !== false;
      const nUnique = boot ? n * frac * BOOTSTRAP_UNIQUE : n;
      const levelFactor = fam === 'extratrees' ? 0.35 : 1;
      return {
        fit: TREE.forestFixed + nEst * (TREE.perTree + treeCore(nUnique, dEval * colWeight, depth, leaf, maxLeaf, levelFactor) * crit),
        score: TREE.forestScoreFixed + TREE.cPred * nEst * nVal * pathLength(nUnique, depth, leaf),
        family: fam,
        innerJobs: params.n_jobs ?? null,
        facts: { trees: nEst, featuresPerSplit: dEval, rowsPerTree: Math.round(nUnique) },
        slowCriterion: crit > 1,
      };
    }
    case 'gboost': {
      const nEst = Math.max(1, Math.round(num(params.n_estimators, 100)));
      const dEval = featuresPerSplit(params.max_features, d);
      const sub = num(params.subsample, 1);
      const gDepth = depth == null ? 3 : depth;
      return {
        fit: 0.002 + nEst * K * (0.0006 + treeCore(n * sub, dEval * colWeight, gDepth, leaf, maxLeaf) * crit),
        score: 0.002 + TREE.cPred * nEst * K * nVal * Math.min(gDepth, pathLength(n, gDepth, leaf)),
        family: fam,
        facts: { trees: nEst * K, sequential: true },
      };
    }
    case 'adaboost': {
      const nEst = Math.max(1, Math.round(num(params.n_estimators, 50)));
      const bd = num(params.base_depth, 1);
      return {
        fit: 0.003 + nEst * (TREE.perTree + treeCore(n, d, bd, 1, null) + 2e-8 * n),
        score: 0.002 + TREE.cPred * nEst * nVal * bd,
        family: fam,
        rough: true,
        facts: { trees: nEst, sequential: true },
      };
    }
    case 'bagging': {
      const nEst = Math.max(1, Math.round(num(params.n_estimators, 10)));
      const frac = typeof params.max_samples === 'number' && params.max_samples <= 1 ? params.max_samples : 1;
      const nb = n * frac * BOOTSTRAP_UNIQUE;
      return {
        fit: 0.003 + nEst * (TREE.perTree + treeCore(nb, d, null, 1, null)),
        score: 0.002 + TREE.cPred * nEst * nVal * pathLength(nb, null, 1),
        family: fam,
        innerJobs: params.n_jobs ?? null,
        rough: true,
        facts: { trees: nEst },
      };
    }
    case 'hgb': {
      const iters = Math.max(1, Math.round(num(params.max_iter, 100)));
      const leaves = num(params.max_leaf_nodes, 31);
      return {
        fit: 0.05 + iters * K * (3e-9 * n * d + 4e-9 * leaves * d * 256 + 1e-4) + 4e-8 * n * d,
        score: 0.002 + 2e-8 * iters * K * nVal * Math.log2(leaves + 1),
        family: fam,
        rough: true,
        usesAllCores: true,
        facts: { trees: iters * K },
      };
    }
    case 'xgb': {
      const nEst = Math.max(1, Math.round(num(params.n_estimators, 100)));
      const dd = depthOf(params.max_depth);
      const depthFactor = dd == null ? 8 : Math.max(1, dd);
      return {
        fit: 0.05 + nEst * K * (2.5e-9 * n * d * depthFactor / 6 + 3e-4),
        score: 0.002 + 1e-8 * nEst * K * nVal * depthFactor,
        family: fam,
        rough: true,
        usesAllCores: params.n_jobs == null || params.n_jobs === -1,
        innerJobs: params.n_jobs ?? -1,
        facts: { trees: nEst * K },
      };
    }
    case 'knn': {
      const k = Math.max(1, Math.round(num(params.n_neighbors, 5)));
      const algo = params.algorithm || 'auto';
      const brute = algo === 'brute' || (algo === 'auto' && (d > 15 || k >= n / 2));
      const fit = brute
        ? 0.003 + 1e-9 * n * d
        : 0.004 + KNN.fitAt * (n * Math.log2(Math.max(2, n)) * d) / (KNN.refN * Math.log2(KNN.refN) * KNN.refD);
      const score = brute
        ? 0.002 + KNN.brute * nVal * n * (d + 8) + 1.2e-7 * nVal * k
        : nVal * (KNN.perRow + KNN.perRowK * k) * Math.sqrt(n / KNN.refN) * (d / KNN.refD);
      return {
        fit,
        score,
        family: fam,
        innerJobs: params.n_jobs ?? null,
        rough: !!spec.rough,
        facts: { neighbors: k, algorithm: brute ? 'brute force' : 'k-d tree' },
      };
    }
    case 'linear': {
      const sf = spec.solveFactor || 1;
      const extra = model.cls === 'RidgeCV' ? 3 : 1;
      return {
        fit: (LINEAR.a + LINEAR.b * n * d + LINEAR.c * sf * n * d * d + 2e-10 * d ** 3) * extra,
        score: LINEAR.s0 + LINEAR.s1 * nVal * d,
        family: fam,
        facts: { columns: d },
      };
    }
    case 'cd': {
      const cvMult = spec.internalFits === 'cv' ? num(params.n_alphas, 100) * num(params.cv, 5) * 0.15 : 1;
      return {
        fit: (0.004 + LINEAR.b * n * d * 30) * cvMult,
        score: LINEAR.s0 + LINEAR.s1 * nVal * d,
        family: fam,
        rough: true,
        facts: { columns: d },
      };
    }
    case 'logistic': {
      const iters = Math.min(num(params.max_iter, 100), 100) * 0.3;
      const cvMult = model.cls === 'LogisticRegressionCV' ? num(params.Cs, 10) * num(params.cv, 5) * 0.4 : 1;
      return {
        fit: (0.006 + LINEAR.b * n * d * iters * K) * cvMult,
        score: LINEAR.s0 + LINEAR.s1 * nVal * d * K,
        family: fam,
        rough: true,
        facts: { columns: d },
      };
    }
    case 'liblinear':
      return { fit: 0.004 + LINEAR.b * n * d * 15 * K, score: LINEAR.s0 + LINEAR.s1 * nVal * d * K, family: fam, rough: true, facts: {} };
    case 'sgd':
      return { fit: 0.003 + 6e-9 * n * d * 15 * K, score: LINEAR.s0 + LINEAR.s1 * nVal * d * K, family: fam, rough: true, facts: {} };
    case 'svm':
      // rough: per-fit times printed by a 16,512 x 16 SVR grid search (verbose=2) were ~4-10 s
      return {
        fit: 0.01 + 1.5e-9 * n * n * (d + 10) * (K > 2 ? K / 2 : 1),
        score: 0.002 + 2e-9 * nVal * 0.5 * n * (d + 10),
        family: fam,
        rough: true,
        facts: { quadratic: true },
      };
    case 'kernel':
      return { fit: 0.01 + 1e-11 * n ** 3 + 1e-9 * n * n * d, score: 0.002 + 1e-9 * nVal * n * d, family: fam, rough: true, facts: {} };
    case 'nb':
      return { fit: 0.002 + 2e-9 * n * d * K, score: 0.001 + 2e-9 * nVal * d * K, family: fam, rough: true, facts: {} };
    case 'mlp': {
      const hidden = Array.isArray(params.hidden_layer_sizes) ? params.hidden_layer_sizes : [num(params.hidden_layer_sizes, 100)];
      const sizes = [d, ...hidden.map(h => num(h, 100)), K > 2 ? K : 1];
      let weights = 0;
      for (let i = 0; i + 1 < sizes.length; i++) weights += sizes[i] * sizes[i + 1];
      const epochs = num(params.max_iter, 200) * 0.6;
      return {
        fit: 0.02 + 4e-9 * epochs * n * weights * 3,
        score: 0.002 + 4e-9 * nVal * weights,
        family: fam,
        rough: true,
        facts: { weights },
      };
    }
    case 'dummy':
      return { fit: 0.0005, score: 0.0005 + 1e-9 * nVal, family: fam, facts: {} };
    default:
      return { fit: 0.01 + 1e-7 * n * d, score: 0.002 + 1e-8 * nVal * d, rough: true, family: fam, facts: {} };
  }
}

// OneHotEncoder returns a sparse matrix by default, and a ColumnTransformer passes it on when the result is
// mostly zeros (sparse_threshold=0.3), which one-hot columns usually are. scikit-learn's trees are much slower
// on sparse input. On Lab 2-shaped synthetic data (58 columns after encoding), deep forests and trees trained
// 6.5-9x slower than on the raw 12 columns, and depth-5 trees about 2x. The same columns stored dense: 1.8-1.9x.
// The estimate doesn't model this; it warns and widens the range.
function makesSparseOneHot(st) {
  const p = st.params || {};
  const dense = q => q && (q.sparse_output === false || q.sparse === false);
  if (st.cls === 'OneHotEncoder') return !dense(p);
  if (st.cls === 'ColumnTransformer' && p.sparse_threshold !== 0 && Array.isArray(p.transformers)) {
    return p.transformers.some(t => Array.isArray(t) && t[1] && t[1].cls === 'OneHotEncoder' && !dense(t[1].params));
  }
  return false;
}
const SPARSE_SLOW_FAMILIES = new Set(['tree', 'forest', 'extratrees', 'gboost']);

// Cost of a whole model (estimator or pipeline) for one train/score split.
// model: { kind: 'estimator', cls, params } | { kind: 'pipeline', steps: [{ name, cls, params }] }
export function modelCost(model, ctx) {
  const steps = model.kind === 'pipeline' ? model.steps : [{ name: null, cls: model.cls, params: model.params }];
  let p = ctx.d;
  let binary = ctx.binary ?? null; // yes/no columns among p, when the column names are known
  let fit = 0;
  let score = 0;
  let rough = false;
  let finalCost = null;
  const notes = [];
  let unknownWidth = false;
  let sparseInput = false;
  for (let i = 0; i < steps.length; i++) {
    const st = steps[i];
    const spec = ESTIMATORS[st.cls];
    const isLast = i === steps.length - 1;
    if (spec && spec.task === 'transform' && !isLast) {
      if (makesSparseOneHot(st)) sparseInput = true;
      const t = transformCost(spec, st.params || {}, ctx.n, ctx.nVal, p);
      fit += t.fit;
      score += t.score;
      if (t.note) notes.push(t.note);
      if (t.unknownWidth) unknownWidth = true;
      if (spec.family !== 'scaler') binary = null; // scaling keeps a yes/no column two-valued; other transforms don't
      p = t.p;
      continue;
    }
    if (st.cls === 'passthrough' || st.cls == null) continue;
    const c = estimatorCost({ cls: st.cls, params: st.params || {} }, { ...ctx, d: p, binary });
    fit += c.fit;
    score += c.score;
    rough = rough || !!c.rough || !spec;
    finalCost = c;
  }
  return {
    fit,
    score,
    rough,
    columnsIn: ctx.d,
    columnsToModel: p,
    notes,
    unknownWidth,
    sparseOneHot: sparseInput && !!finalCost && SPARSE_SLOW_FAMILIES.has(finalCost.family),
    family: finalCost ? finalCost.family : 'unknown',
    innerJobs: finalCost ? finalCost.innerJobs ?? null : null,
    usesAllCores: finalCost ? !!finalCost.usesAllCores : false,
    facts: finalCost ? finalCost.facts || {} : {},
    slowCriterion: finalCost ? !!finalCost.slowCriterion : false,
  };
}

// A ~3 s cell students can run first so estimates fit their runtime before the long searches.
// It trains small forests on coursework-like data (integer-coded categoricals, two-decimal measurements),
// after an untimed warm-up, and prints the median of three runs. An earlier design (single trees on
// uniform random data, no warm-up) said Colab was 1.5x slower than the reference machine when the
// lab's forest search actually ran slightly faster there (612 s vs 630-701 s), so it overpredicted by ~60%.
// Measurements: reference machine median 0.877 s (7 runs, 0.846-0.905); Colab standard runtime 0.58-1.0 s
// (its shared vCPU drifts between runs). Reference set to 0.92 s = 0.877 x (700/665) to match the
// conditions the cost model was fit under (the model's 700 s vs the two measured runs' 665 s average).
export const SPEED_CHECK_MARKER = 'FlopsForge speed check';
// Bump the version whenever the snippet or its reference time changes: readings from another version
// are ignored, because dividing them by this reference would miscalibrate (the v1 snippet read ~2x high).
export const SPEED_CHECK_VERSION = 'v2';
export const SPEED_CHECK_REF_SECONDS = 0.92;
export const SPEED_CHECK_SNIPPET = `# FlopsForge speed check (about 3 seconds)
import time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
rng = np.random.RandomState(0)
n = 11000
X = np.column_stack([rng.randint(1, 5, n), rng.randint(0, 2, n), rng.randint(1, 13, n), rng.randint(0, 24, n),
                     rng.randint(0, 2, n), rng.randint(0, 7, n), rng.randint(0, 2, n), rng.randint(1, 5, n),
                     np.round(rng.rand(n), 2), np.round(rng.rand(n), 2), np.round(rng.rand(n), 2),
                     np.round(rng.rand(n) * 0.8, 2)]).astype(float)
y = 200 * np.sin(X[:, 3] * np.pi / 24) ** 2 * (1 + X[:, 1]) + 150 * X[:, 8] + 60 * rng.rand(n)
RandomForestRegressor(n_estimators=2, random_state=0).fit(X, y)  # warm-up, not timed
times = []
for _ in range(3):
    t0 = time.perf_counter()
    RandomForestRegressor(n_estimators=8, random_state=0).fit(X, y)
    times.append(time.perf_counter() - t0)
print(f"FlopsForge speed check v2: {sorted(times)[1]:.3f} s")`;

// Groups used for calibrating machine speed from measured runs
export function calibrationGroup(family) {
  if (['tree', 'forest', 'extratrees', 'gboost', 'adaboost', 'bagging'].includes(family)) return 'trees';
  if (family === 'knn') return 'neighbors';
  if (['linear', 'cd', 'logistic', 'liblinear', 'sgd'].includes(family)) return 'linear';
  return 'other';
}
