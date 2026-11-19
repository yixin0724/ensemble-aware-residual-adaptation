"""Convex combination of two already issued nonnegative point forecasts."""
import numpy as np


def blend(neural, tree, coefficient, *, issued_mask):
    """Apply frozen per-horizon weights, keeping unavailable rows as NaN.

    Both inputs must exist at each published position. This function performs
    no model selection, target-dependent routing or feedback update.
    """
    neural, tree = np.asarray(neural), np.asarray(tree)
    mask = np.asarray(issued_mask)
    weight = np.asarray(coefficient, dtype=np.float64)
    if neural.ndim != 2 or tree.shape != neural.shape or mask.shape != neural.shape:
        raise ValueError("Use aligned rows-by-horizons forecasts and publication mask")
    if mask.dtype != np.bool_ or weight.shape != (neural.shape[1],):
        raise ValueError("Use a boolean publication mask and one weight per horizon")
    if not np.isfinite(weight).all() or (weight < 0).any() or (weight > 1).any():
        raise ValueError("Weights must be finite and between zero and one")
    if any(not np.isfinite(p[mask]).all() or (p[mask] < 0).any() for p in (neural, tree)):
        raise ValueError("Both published endpoints must be finite and nonnegative")
    result = np.full(neural.shape, np.nan, dtype=np.float64)
    for j, value in enumerate(weight):
        take = mask[:, j]
        if value == 0:
            result[take, j] = neural[take, j]
        elif value == 1:
            result[take, j] = tree[take, j]
        else:
            result[take, j] = (1-value)*neural[take, j]+value*tree[take, j]
    if not np.isfinite(result[mask]).all():
        raise FloatingPointError("Nonfinite convex forecast")
    return result
