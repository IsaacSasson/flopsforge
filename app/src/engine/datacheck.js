// The data cell: when the code doesn't show how big the training data is, the panel gives the student a cell
// to paste and run. It prints the size of each training variable, and how many of its columns hold only two
// values (0/1 flags, one-hot dummies), which trees treat as cheap (see treeColumnWeight in cost.js).
// Nothing about any dataset is built in: the notebook measures its own data.

export const DATA_CHECK_MARKER = 'FlopsForge data check';
// one line per variable; the two-value count is left out for sparse matrices
export const DATA_LINE = /FlopsForge data: ([A-Za-z_]\w*) (\d+) x (\d+)(?:, (\d+) two-value columns?)?/g;

// Everything runs inside a function, so the cell leaves the student's variables (X, name, ...) alone.
export function dataCheckSnippet(names) {
  return `# ${DATA_CHECK_MARKER}: the size of the data your searches train on
def _flopsforge_data(names):
    import numpy as np
    for name in names:
        X = globals().get(name)
        if X is None:
            print(f"FlopsForge data: {name} not found. Run the cell that makes it first.")
            continue
        rows, cols = (list(np.shape(X)) + [1])[:2]
        try:  # columns with only two values (0/1 flags, one-hot dummies)
            two = int(np.sum(np.asarray(X.nunique()) <= 2)) if hasattr(X, 'nunique') else sum(len(np.unique(c)) <= 2 for c in np.asarray(X).reshape(rows, -1).T)
        except Exception:
            two = None  # sparse or mixed data: the size is enough
        print(f"FlopsForge data: {name} {rows} x {cols}" + ("" if two is None else f", {two} two-value columns"))
_flopsforge_data([${names.map(n => `'${n}'`).join(', ')}])
del _flopsforge_data`;
}
