"""Select a shared configuration from independent members' issued point means.

This changes neither member training nor point decoding. Predictions supplied
here are already decoded, nonnegative Q values, not component parameters.
"""
import math
from pathlib import Path

import numpy as np
import torch

from .metrics import selection_scores

CHECKPOINTS = tuple(range(17)) + tuple(range(20, 65, 4))


def point_mean(predictions):
    values = np.asarray(predictions)
    if (values.ndim != 3 or values.shape[0] < 1 or values.shape[1] < 1
            or values.shape[2] != 2 or not np.isfinite(values).all()
            or np.any(values < 0)):
        raise ValueError("Finite nonnegative member-by-row-by-two-lead Q required")
    return np.mean(values.astype(np.float64, copy=False), axis=0)


def ensemble_scores(target, predictions, site):
    prediction = point_mean(predictions)
    target, site = np.asarray(target), np.asarray(site)
    if (target.shape != prediction.shape or not np.isfinite(target).all()
            or site.shape != (len(target),) or not np.issubdtype(site.dtype, np.integer)):
        raise ValueError("Aligned finite targets and integer basin identities required")
    return selection_scores(target, prediction, site)


def choose(rows, learning_rates=(0.001, 0.003)):
    candidates = list(rows)
    if not candidates:
        raise ValueError("No candidate selection scores")
    for row in candidates:
        if (not math.isfinite(row["selection_joint"])
                or row["learning_rate"] not in learning_rates
                or row["epoch"] not in CHECKPOINTS):
            raise ValueError("Undeclared or nonfinite selection candidate")
    return min(candidates, key=lambda r: (r["selection_joint"], r["epoch"],
        learning_rates.index(r["learning_rate"])))


def save_checkpoint(path, model):
    """Serialize immediately without constructing a model or advancing RNGs."""
    with Path(path).open("xb") as file:
        torch.save(dict(model=model.specification(), state=model.state_dict()), file)


def sse_scores(target, prediction, site):
    """Separate SSE/count reduction for the reported equal-basin log RMSE."""
    target, prediction, site = np.asarray(target), np.asarray(prediction), np.asarray(site)
    unique, inverse = np.unique(site, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(unique))
    squared = (prediction.astype(float) - target.astype(float)) ** 2
    return np.array([np.mean(0.5 * np.log(np.maximum(
        np.bincount(inverse, weights=squared[:, j], minlength=len(unique)) / counts, 1e-20)))
        for j in (0, 1)])
