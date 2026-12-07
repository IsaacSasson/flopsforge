// Plain-language explanations of where a search's time goes. Text uses **bold** and `code` markers
// that the panel renders.

import { fmtSeconds, fmtInt, fmtPct, pyValue, paramsText } from './format.js';

function gridFactors(space) {
  return space.subgrids.map(sg => sg.values.map(v => (Array.isArray(v) ? v.length : '∞')));
}

export function fitsFormula(item) {
  const est = item.est;
  const lines = [];
  if (!est || !est.ok) return lines;
  const rows = fmtInt(item.data.rows);
  if (item.spec.kind === 'grid' || (item.spec.kind === 'random' && est.nCandidates === item.space.size)) {
    const f = gridFactors(item.space);
    const product = f.map(g => (g.length > 1 ? g.join(' × ') : String(g[0]))).join(' + ');
    const showProduct = f.some(g => g.length > 1) || f.length > 1;
    lines.push(`${showProduct ? `${product} = ` : ''}**${fmtInt(est.nCandidates)}** combination${est.nCandidates === 1 ? '' : 's'}`);
    lines.push(`× ${est.folds} folds = **${fmtInt(est.fitsCV)}** fits`);
  } else if (item.spec.kind === 'random') {
    lines.push(`n_iter = **${est.nCandidates}** random combinations`);
    lines.push(`× ${est.folds} folds = **${fmtInt(est.fitsCV)}** fits`);
  } else if (item.spec.kind === 'halving' || item.spec.kind === 'halving-random') {
    lines.push(`**${fmtInt(est.nCandidates)}** combinations, halved each round`);
    for (const r of est.schedule || []) lines.push(`round ${r.iteration + 1}: ${fmtInt(r.candidates)} × ${est.folds} folds on ${fmtInt(r.rows)} rows`);
    lines.push(`= **${fmtInt(est.fitsCV)}** fits`);
  } else if (item.spec.kind === 'cv') {
    lines.push(`**${est.folds}** folds = **${fmtInt(est.fitsCV)}** fits`);
  } else if (item.spec.kind === 'validation_curve' || item.spec.kind === 'learning_curve') {
    lines.push(`**${est.nCandidates}** settings × ${est.folds} folds = **${fmtInt(est.fitsCV)}** fits`);
  } else if (item.spec.kind === 'fit') {
    lines.push(`**1** fit on ${rows} rows`);
    return lines;
  }
  if (est.refitFits) lines.push(`+ 1 refit on all ${rows} rows`);
  return lines;
}

export function whyLines(item) {
  const est = item.est;
  if (!est || !est.ok) return [];
  const f = est.facts || {};
  const out = [];
  const fam = est.family;
  const rowsPerFit = fmtInt(f.rowsPerFit);
  const perFitRange = f.costliestFit && f.cheapestFit && f.costliestFit > f.cheapestFit * 1.5;

  if (fam === 'forest' || fam === 'extratrees') {
    if (f.treesInCV) out.push(`Every fit trains a whole forest: **${fmtInt(f.treesInCV)} trees** across all the cross-validation fits.`);
    out.push(`Each tree is grown on a ${fam === 'forest' ? 'bootstrap sample of the' : ''} ${rowsPerFit} training rows and checks ${f.featuresPerSplit ? `${f.featuresPerSplit} column${f.featuresPerSplit === 1 ? '' : 's'}` : 'the columns'} at every split.`);
    if (perFitRange) out.push(`Bigger settings cost more: one fit with ${paramsText(f.costliestParams)} takes about **${fmtSeconds(f.costliestFit * item.factor)}**, versus **${fmtSeconds(f.cheapestFit * item.factor)}** with ${paramsText(f.cheapestParams)}.`);
  } else if (fam === 'tree') {
    out.push('A decision tree sorts the training rows at every split, so deeper trees with smaller leaves mean more work.');
    if (perFitRange) out.push(`One fit ranges from about ${fmtSeconds(f.cheapestFit * item.factor)} (${paramsText(f.cheapestParams)}) to ${fmtSeconds(f.costliestFit * item.factor)} (${paramsText(f.costliestParams)}).`);
  } else if (fam === 'gboost') {
    out.push('Gradient boosting adds trees one after another, so a single fit can\'t be spread across cores.');
    if (perFitRange) out.push(`One fit ranges from ${fmtSeconds(f.cheapestFit * item.factor)} to ${fmtSeconds(f.costliestFit * item.factor)} depending on the settings.`);
  } else if (fam === 'knn') {
    out.push(`Fitting KNN only stores the ${rowsPerFit} rows. The work happens when scoring: every validation row searches those rows for its nearest neighbors.`);
    if (f.scoringShare) out.push(`That is why **${fmtPct(f.scoringShare)}** of this search is spent predicting, not fitting.`);
    if (f.knnAlgorithm) out.push(`With ${fmtInt(est.columnsToModel)} columns scikit-learn uses a ${f.knnAlgorithm} search.`);
  } else if (fam === 'linear') {
    for (const n of est.transformNotes || []) out.push(`${n}.`);
    out.push(`Ridge solves one linear system per fit, so its cost grows with the number of columns (${fmtInt(est.columnsToModel)} here).`);
  } else if (fam === 'svm') {
    out.push('Kernel SVMs compare pairs of training rows, so their time grows roughly with the square of the row count.');
  } else if (fam === 'mlp') {
    out.push('A neural network\'s time grows with epochs × rows × weights.');
  } else if (fam === 'hgb' || fam === 'xgb') {
    out.push('Histogram-based boosting bins the data once and already uses every core inside each fit.');
  } else if (est.transformNotes && est.transformNotes.length) {
    for (const n of est.transformNotes) out.push(`${n}.`);
  }
  if (est.slowCriterion) out.push('`criterion="absolute_error"` is much slower than the default for trees.');
  if (item.spec.returnTrainScore && item.spec.kind !== 'halving') out.push('`return_train_score=True` also scores every model on its own training rows, which adds prediction time.');
  if (item.spec.kind === 'halving' && item.spec.returnTrainScore) out.push('Halving searches also score each model on its training rows by default (`return_train_score=True`).');
  if (est.speedup && est.speedup.cv > 1.05) out.push(`Parallel fits (n_jobs) speed this up about ${est.speedup.cv.toFixed(1)}× on this machine.`);
  if (est.rough) out.push('This model family has a rough estimate; trust the order of magnitude more than the exact number.');
  return out;
}

export function breakdownView(item, maxParams = 2) {
  const est = item.est;
  if (!est || !est.ok || !est.breakdown) return [];
  return est.breakdown.slice(0, maxParams).map(b => ({
    param: b.param.replace(/^[^_]+__/, ''),
    fullParam: b.param,
    rows: b.rows.map(r => ({ label: pyValue(r.value), share: r.share, seconds: r.seconds * item.factor / (est.speedup ? est.speedup.cv : 1) })),
  }));
}
