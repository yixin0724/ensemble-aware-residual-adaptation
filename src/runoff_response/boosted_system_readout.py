"""Small, explicit histogram boosting of a complete forecast's residual."""
import hashlib
import inspect
from pathlib import Path
import pickle

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble._hist_gradient_boosting import binning, gradient_boosting

from .system_response import groups

DEPTHS = (2, 4)
STAGES = (32, 128, 512)


def environment():
    paths = [Path(inspect.getfile(module)) for module in (binning, gradient_boosting)]
    return dict(sklearn=sklearn.__version__, implementation=[dict(path=str(p),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])


def build(depth, iterations):
    if depth not in DEPTHS or not 1 <= iterations <= max(STAGES):
        raise ValueError("Use a declared depth and finite iteration count")
    return HistGradientBoostingRegressor(loss="squared_error", learning_rate=.05,
        max_iter=int(iterations), max_leaf_nodes=2**depth, max_depth=depth,
        min_samples_leaf=128, l2_regularization=10., max_bins=63,
        max_features=1., categorical_features=None, early_stopping=False, warm_start=False,
        random_state=20261111)


def capacity(model):
    # Read-only, version-bound accounting; predictions use the public API.
    trees = [tree for stage in model._predictors for tree in stage]
    return dict(trees=len(trees), total_nodes=sum(len(t.nodes) for t in trees),
        total_leaves=sum(int(np.count_nonzero(t.nodes["is_leaf"])) for t in trees),
        largest_depth=max(int(t.nodes["depth"].max()) for t in trees),
        scope="Read-only installed sklearn predictor-node accounting")


def view(features, ds, anchor, j, fit_mask):
    rows = np.flatnonzero(fit_mask)
    basin_rows = groups(ds["site_index"], fit_mask)
    if any(len(ix) < 20 for ix in basin_rows):
        raise ValueError("All fitted basins must retain mature support")
    counts = np.asarray([len(ix) for ix in basin_rows])
    weight = len(rows)/(len(basin_rows)*counts[ds["site_index"][rows]])
    target = (ds["y"][rows, j]-anchor[rows])/ds["scale"][rows, j]
    x = np.asarray(features[rows], np.float64)
    if not (np.isfinite(x).all() and np.isfinite(target).all() and np.isfinite(weight).all()):
        raise ValueError("Only finite mature data can fit the residual tree")
    np.testing.assert_allclose(weight.mean(), 1., rtol=0, atol=1e-12)
    by_basin = np.bincount(ds["site_index"][rows], weights=weight)
    np.testing.assert_allclose(by_basin, len(rows)/len(counts), rtol=1e-12, atol=1e-9)
    return dict(x=x, target=target, weight=weight, rows=rows, basin_counts=counts,
                constant=float(np.average(target, weights=weight)))


def staged(model, x, wanted):
    wanted = set(int(v) for v in wanted)
    if not wanted or min(wanted) < 1 or max(wanted) > model.n_iter_:
        raise ValueError("The requested stages are outside this fitted trajectory")
    result = {}
    for iteration, value in enumerate(model.staged_predict(x), 1):
        if iteration in wanted:
            result[iteration] = np.asarray(value, np.float64).copy()
        if iteration == max(wanted):
            break
    if set(result) != wanted or not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("An expected tree prefix is absent or nonfinite")
    return result


def complete(anchor, scale, residual, support):
    q = np.full(len(anchor), np.nan)
    if np.isscalar(residual):
        q[support] = np.maximum(anchor[support]+scale[support]*residual, 0.)
    else:
        if len(residual) != np.count_nonzero(support):
            raise ValueError("Prediction must match the declared publication support")
        q[support] = np.maximum(anchor[support]+scale[support]*residual, 0.)
    return q


def save(model, path):
    """Store only our own fitted estimator; do not load untrusted pickle files."""
    data = pickle.dumps(model, protocol=5)
    Path(path).write_bytes(data)
    restored = pickle.loads(data)
    return restored, dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
