// What the engine knows about scikit-learn (and a few common companions): estimator classes,
// the defaults that drive cost, positional-argument names, search/CV classes, and dataset loaders.

const forestReg = { n_estimators: 100, max_depth: null, min_samples_leaf: 1, min_samples_split: 2, max_features: 1.0, bootstrap: true, max_samples: null, max_leaf_nodes: null, criterion: 'squared_error', n_jobs: null };
const forestClf = { ...forestReg, max_features: 'sqrt', criterion: 'gini' };
const treeReg = { max_depth: null, min_samples_leaf: 1, min_samples_split: 2, max_features: null, max_leaf_nodes: null, criterion: 'squared_error' };
const treeClf = { ...treeReg, criterion: 'gini' };
const gbReg = { n_estimators: 100, max_depth: 3, min_samples_leaf: 1, min_samples_split: 2, max_features: null, subsample: 1.0, learning_rate: 0.1, max_leaf_nodes: null, criterion: 'friedman_mse' };
const knn = { n_neighbors: 5, algorithm: 'auto', leaf_size: 30, n_jobs: null, metric: 'minkowski', p: 2 };

// family drives the cost model; task: 'regression' | 'classification' | 'transform' | 'any'
export const ESTIMATORS = {
  RandomForestRegressor: { family: 'forest', task: 'regression', positional: ['n_estimators'], defaults: forestReg, label: 'Random forest' },
  RandomForestClassifier: { family: 'forest', task: 'classification', positional: ['n_estimators'], defaults: forestClf, label: 'Random forest' },
  ExtraTreesRegressor: { family: 'extratrees', task: 'regression', positional: ['n_estimators'], defaults: { ...forestReg, bootstrap: false }, label: 'Extra trees' },
  ExtraTreesClassifier: { family: 'extratrees', task: 'classification', positional: ['n_estimators'], defaults: { ...forestClf, bootstrap: false }, label: 'Extra trees' },
  DecisionTreeRegressor: { family: 'tree', task: 'regression', positional: [], defaults: treeReg, label: 'Decision tree' },
  DecisionTreeClassifier: { family: 'tree', task: 'classification', positional: [], defaults: treeClf, label: 'Decision tree' },
  ExtraTreeRegressor: { family: 'tree', task: 'regression', positional: [], defaults: { ...treeReg, max_features: 1.0 }, label: 'Extra tree' },
  ExtraTreeClassifier: { family: 'tree', task: 'classification', positional: [], defaults: { ...treeClf, max_features: 'sqrt' }, label: 'Extra tree' },
  GradientBoostingRegressor: { family: 'gboost', task: 'regression', positional: [], defaults: gbReg, label: 'Gradient boosting' },
  GradientBoostingClassifier: { family: 'gboost', task: 'classification', positional: [], defaults: { ...gbReg }, label: 'Gradient boosting' },
  HistGradientBoostingRegressor: { family: 'hgb', task: 'regression', positional: [], defaults: { max_iter: 100, max_leaf_nodes: 31, max_depth: null, learning_rate: 0.1, early_stopping: 'auto' }, label: 'Histogram gradient boosting' },
  HistGradientBoostingClassifier: { family: 'hgb', task: 'classification', positional: [], defaults: { max_iter: 100, max_leaf_nodes: 31, max_depth: null, learning_rate: 0.1, early_stopping: 'auto' }, label: 'Histogram gradient boosting' },
  AdaBoostRegressor: { family: 'adaboost', task: 'regression', positional: [], defaults: { n_estimators: 50, base_depth: 3 }, label: 'AdaBoost' },
  AdaBoostClassifier: { family: 'adaboost', task: 'classification', positional: [], defaults: { n_estimators: 50, base_depth: 1 }, label: 'AdaBoost' },
  BaggingRegressor: { family: 'bagging', task: 'regression', positional: [], defaults: { n_estimators: 10, max_samples: 1.0, n_jobs: null }, label: 'Bagging' },
  BaggingClassifier: { family: 'bagging', task: 'classification', positional: [], defaults: { n_estimators: 10, max_samples: 1.0, n_jobs: null }, label: 'Bagging' },
  KNeighborsRegressor: { family: 'knn', task: 'regression', positional: ['n_neighbors'], defaults: knn, label: 'K-nearest neighbors' },
  KNeighborsClassifier: { family: 'knn', task: 'classification', positional: ['n_neighbors'], defaults: knn, label: 'K-nearest neighbors' },
  RadiusNeighborsRegressor: { family: 'knn', task: 'regression', positional: [], defaults: { ...knn, n_neighbors: 10 }, label: 'Radius neighbors', rough: true },
  RadiusNeighborsClassifier: { family: 'knn', task: 'classification', positional: [], defaults: { ...knn, n_neighbors: 10 }, label: 'Radius neighbors', rough: true },
  Ridge: { family: 'linear', task: 'regression', positional: ['alpha'], defaults: { alpha: 1.0, solver: 'auto' }, label: 'Ridge regression' },
  RidgeClassifier: { family: 'linear', task: 'classification', positional: ['alpha'], defaults: { alpha: 1.0 }, label: 'Ridge classifier' },
  RidgeCV: { family: 'linear', task: 'regression', positional: ['alphas'], defaults: { alphas: [0.1, 1.0, 10.0] }, label: 'RidgeCV' },
  LinearRegression: { family: 'linear', task: 'regression', positional: [], defaults: {}, label: 'Linear regression', solveFactor: 3 },
  Lasso: { family: 'cd', task: 'regression', positional: ['alpha'], defaults: { alpha: 1.0, max_iter: 1000 }, label: 'Lasso', rough: true },
  ElasticNet: { family: 'cd', task: 'regression', positional: ['alpha'], defaults: { alpha: 1.0, max_iter: 1000 }, label: 'Elastic net', rough: true },
  LassoCV: { family: 'cd', task: 'regression', positional: [], defaults: { n_alphas: 100, cv: 5 }, label: 'LassoCV', rough: true, internalFits: 'cv' },
  ElasticNetCV: { family: 'cd', task: 'regression', positional: [], defaults: { n_alphas: 100, cv: 5 }, label: 'ElasticNetCV', rough: true, internalFits: 'cv' },
  SGDRegressor: { family: 'sgd', task: 'regression', positional: [], defaults: { max_iter: 1000 }, label: 'SGD regressor', rough: true },
  SGDClassifier: { family: 'sgd', task: 'classification', positional: [], defaults: { max_iter: 1000 }, label: 'SGD classifier', rough: true },
  LogisticRegression: { family: 'logistic', task: 'classification', positional: [], defaults: { C: 1.0, max_iter: 100, solver: 'lbfgs' }, label: 'Logistic regression', rough: true },
  LogisticRegressionCV: { family: 'logistic', task: 'classification', positional: [], defaults: { Cs: 10, cv: 5, max_iter: 100 }, label: 'LogisticRegressionCV', rough: true },
  LinearSVR: { family: 'liblinear', task: 'regression', positional: [], defaults: { C: 1.0, max_iter: 1000 }, label: 'Linear SVR', rough: true },
  LinearSVC: { family: 'liblinear', task: 'classification', positional: [], defaults: { C: 1.0, max_iter: 1000 }, label: 'Linear SVC', rough: true },
  SVR: { family: 'svm', task: 'regression', positional: [], defaults: { kernel: 'rbf', C: 1.0 }, label: 'Support vector regression', rough: true },
  SVC: { family: 'svm', task: 'classification', positional: [], defaults: { kernel: 'rbf', C: 1.0 }, label: 'Support vector classifier', rough: true },
  NuSVR: { family: 'svm', task: 'regression', positional: [], defaults: { kernel: 'rbf' }, label: 'Nu-SVR', rough: true },
  NuSVC: { family: 'svm', task: 'classification', positional: [], defaults: { kernel: 'rbf' }, label: 'Nu-SVC', rough: true },
  KernelRidge: { family: 'kernel', task: 'regression', positional: [], defaults: { alpha: 1.0, kernel: 'linear' }, label: 'Kernel ridge', rough: true },
  GaussianNB: { family: 'nb', task: 'classification', positional: [], defaults: {}, label: 'Gaussian naive Bayes', rough: true },
  MultinomialNB: { family: 'nb', task: 'classification', positional: [], defaults: {}, label: 'Multinomial naive Bayes', rough: true },
  BernoulliNB: { family: 'nb', task: 'classification', positional: [], defaults: {}, label: 'Bernoulli naive Bayes', rough: true },
  MLPRegressor: { family: 'mlp', task: 'regression', positional: [], defaults: { hidden_layer_sizes: [100], max_iter: 200 }, label: 'Neural network (MLP)', rough: true },
  MLPClassifier: { family: 'mlp', task: 'classification', positional: [], defaults: { hidden_layer_sizes: [100], max_iter: 200 }, label: 'Neural network (MLP)', rough: true },
  XGBRegressor: { family: 'xgb', task: 'regression', positional: [], defaults: { n_estimators: 100, max_depth: 6, n_jobs: -1 }, label: 'XGBoost', rough: true },
  XGBClassifier: { family: 'xgb', task: 'classification', positional: [], defaults: { n_estimators: 100, max_depth: 6, n_jobs: -1 }, label: 'XGBoost', rough: true },
  LGBMRegressor: { family: 'xgb', task: 'regression', positional: [], defaults: { n_estimators: 100, max_depth: -1, n_jobs: -1 }, label: 'LightGBM', rough: true },
  LGBMClassifier: { family: 'xgb', task: 'classification', positional: [], defaults: { n_estimators: 100, max_depth: -1, n_jobs: -1 }, label: 'LightGBM', rough: true },
  CatBoostRegressor: { family: 'xgb', task: 'regression', positional: [], defaults: { n_estimators: 1000, max_depth: 6, n_jobs: -1 }, label: 'CatBoost', rough: true },
  CatBoostClassifier: { family: 'xgb', task: 'classification', positional: [], defaults: { n_estimators: 1000, max_depth: 6, n_jobs: -1 }, label: 'CatBoost', rough: true },
  DummyRegressor: { family: 'dummy', task: 'regression', positional: [], defaults: {}, label: 'Dummy regressor' },
  DummyClassifier: { family: 'dummy', task: 'classification', positional: [], defaults: {}, label: 'Dummy classifier' },

  // transformers (pipeline steps); `out` describes the column count they produce
  StandardScaler: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'StandardScaler' },
  MinMaxScaler: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'MinMaxScaler' },
  RobustScaler: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'RobustScaler' },
  MaxAbsScaler: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'MaxAbsScaler' },
  Normalizer: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'Normalizer' },
  SimpleImputer: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'SimpleImputer' },
  VarianceThreshold: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'VarianceThreshold' },
  FunctionTransformer: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'FunctionTransformer' },
  QuantileTransformer: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'QuantileTransformer' },
  PowerTransformer: { family: 'scaler', task: 'transform', positional: [], defaults: {}, label: 'PowerTransformer' },
  PolynomialFeatures: { family: 'poly', task: 'transform', positional: ['degree'], defaults: { degree: 2, include_bias: true, interaction_only: false }, label: 'PolynomialFeatures' },
  SplineTransformer: { family: 'spline', task: 'transform', positional: [], defaults: { n_knots: 5, degree: 3 }, label: 'SplineTransformer' },
  PCA: { family: 'reduce', task: 'transform', positional: ['n_components'], defaults: { n_components: null }, label: 'PCA' },
  TruncatedSVD: { family: 'reduce', task: 'transform', positional: ['n_components'], defaults: { n_components: 2 }, label: 'TruncatedSVD' },
  SelectKBest: { family: 'select', task: 'transform', positional: ['score_func', 'k'], defaults: { k: 10 }, label: 'SelectKBest' },
  OneHotEncoder: { family: 'unknownWidth', task: 'transform', positional: [], defaults: {}, label: 'OneHotEncoder' },
  ColumnTransformer: { family: 'unknownWidth', task: 'transform', positional: ['transformers'], defaults: {}, label: 'ColumnTransformer' },
  KBinsDiscretizer: { family: 'bins', task: 'transform', positional: ['n_bins'], defaults: { n_bins: 5, encode: 'onehot' }, label: 'KBinsDiscretizer' },
};

export const SEARCHES = {
  GridSearchCV: { positional: ['estimator', 'param_grid'], gridKey: 'param_grid', defaults: { cv: null, n_jobs: null, refit: true, return_train_score: false, verbose: 0 } },
  RandomizedSearchCV: { positional: ['estimator', 'param_distributions'], gridKey: 'param_distributions', defaults: { n_iter: 10, cv: null, n_jobs: null, refit: true, return_train_score: false, random_state: null, verbose: 0 } },
  HalvingGridSearchCV: { positional: ['estimator', 'param_grid'], gridKey: 'param_grid', defaults: { factor: 3, resource: 'n_samples', max_resources: 'auto', min_resources: 'exhaust', aggressive_elimination: false, cv: 5, n_jobs: null, refit: true, return_train_score: true, verbose: 0 } },
  HalvingRandomSearchCV: { positional: ['estimator', 'param_distributions'], gridKey: 'param_distributions', defaults: { n_candidates: 'exhaust', factor: 3, resource: 'n_samples', max_resources: 'auto', min_resources: 'smallest', aggressive_elimination: false, cv: 5, n_jobs: null, refit: true, return_train_score: true, verbose: 0 } },
  BayesSearchCV: { positional: ['estimator', 'search_spaces'], gridKey: 'search_spaces', defaults: { n_iter: 50, cv: null, n_jobs: 1, refit: true, verbose: 0 } },
};

// cross-validation helpers that fit an estimator k times
export const CV_FUNCS = {
  cross_val_score: { positional: ['estimator', 'X', 'y'], defaults: { cv: null, n_jobs: null } },
  cross_validate: { positional: ['estimator', 'X', 'y'], defaults: { cv: null, n_jobs: null, return_train_score: false } },
  cross_val_predict: { positional: ['estimator', 'X', 'y'], defaults: { cv: null, n_jobs: null } },
  validation_curve: { positional: ['estimator', 'X', 'y'], defaults: { cv: null, n_jobs: null, param_name: null, param_range: null } },
  learning_curve: { positional: ['estimator', 'X', 'y'], defaults: { cv: null, n_jobs: null, train_sizes: null } },
};

export const SPLITTERS = {
  KFold: { positional: ['n_splits'], defaults: { n_splits: 5 }, kind: 'kfold' },
  StratifiedKFold: { positional: ['n_splits'], defaults: { n_splits: 5 }, kind: 'kfold' },
  GroupKFold: { positional: ['n_splits'], defaults: { n_splits: 5 }, kind: 'kfold' },
  StratifiedGroupKFold: { positional: ['n_splits'], defaults: { n_splits: 5 }, kind: 'kfold' },
  RepeatedKFold: { positional: [], defaults: { n_splits: 5, n_repeats: 10 }, kind: 'repeated' },
  RepeatedStratifiedKFold: { positional: [], defaults: { n_splits: 5, n_repeats: 10 }, kind: 'repeated' },
  ShuffleSplit: { positional: ['n_splits'], defaults: { n_splits: 10, test_size: null, train_size: null }, kind: 'shuffle' },
  StratifiedShuffleSplit: { positional: ['n_splits'], defaults: { n_splits: 10, test_size: null, train_size: null }, kind: 'shuffle' },
  TimeSeriesSplit: { positional: ['n_splits'], defaults: { n_splits: 5 }, kind: 'timeseries' },
  LeaveOneOut: { positional: [], defaults: {}, kind: 'loo' },
};

// sklearn.datasets loaders: rows, columns, task
export const DATASET_LOADERS = {
  load_iris: { rows: 150, cols: 4, task: 'classification', classes: 3 },
  load_wine: { rows: 178, cols: 13, task: 'classification', classes: 3 },
  load_breast_cancer: { rows: 569, cols: 30, task: 'classification', classes: 2 },
  load_digits: { rows: 1797, cols: 64, task: 'classification', classes: 10 },
  load_diabetes: { rows: 442, cols: 10, task: 'regression' },
  fetch_california_housing: { rows: 20640, cols: 8, task: 'regression' },
  load_linnerud: { rows: 20, cols: 3, task: 'regression' },
};

// CSV files the engine recognizes by file name (matched on the basename)
export const KNOWN_FILES = {
  'hour.csv': {
    title: 'the UCI Bike Sharing hourly data',
    rows: 17379,
    columns: ['instant', 'dteday', 'season', 'yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'casual', 'registered', 'cnt'],
    cardinality: { season: 4, yr: 2, mnth: 12, hr: 24, holiday: 2, weekday: 7, workingday: 2, weathersit: 4 },
  },
  'day.csv': {
    title: 'the UCI Bike Sharing daily data',
    rows: 731,
    columns: ['instant', 'dteday', 'season', 'yr', 'mnth', 'holiday', 'weekday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'casual', 'registered', 'cnt'],
    cardinality: { season: 4, yr: 2, mnth: 12, holiday: 2, weekday: 7, workingday: 2, weathersit: 3 },
  },
};

export const LIB_ALIASES = {
  np: 'numpy', pd: 'pandas', plt: 'matplotlib.pyplot', sns: 'seaborn',
};

export function lookupEstimator(name) {
  return Object.prototype.hasOwnProperty.call(ESTIMATORS, name) ? ESTIMATORS[name] : null;
}

// Names scikit-learn's make_pipeline would give the steps
export function makePipelineNames(classNames) {
  const base = classNames.map(c => c.toLowerCase());
  const counts = {};
  base.forEach(b => { counts[b] = (counts[b] || 0) + 1; });
  const seen = {};
  return base.map(b => {
    if (counts[b] === 1) return b;
    seen[b] = (seen[b] || 0) + 1;
    return `${b}-${seen[b]}`;
  });
}
