"""Select a fixed budget of mature cases using dates or query covariates.

This module does not accept response labels, fit prediction models, or update
them. Each index refers to the same caller-supplied phase and basin. It is an
experimental support selector, not a complete forecasting method.
"""
import math

import numpy as np

from .mature_context_data import _calendar


def fit_coordinate_scale(features, site_index):
    """Fit equal-basin marginal mean/std on explicitly supplied fitting rows.

    features has shape [rows, two leads, coordinates]. These statistics must
    be fit before the evaluation phase; this function has no date-selection
    authority. Constant coordinates retain a scale of one.
    """
    x = np.asarray(features)
    site = np.asarray(site_index)
    if (x.ndim != 3 or x.shape[1] != 2 or not len(x) or x.shape[2] < 1
            or site.shape != (len(x),) or site.dtype.kind not in "iu"
            or not np.isfinite(x).all() or (site < 0).any()):
        raise ValueError("Supply finite fitting coordinates and basin identities")
    means, variances = [], []
    for basin in np.unique(site):
        values = x[site == basin].astype(np.float64)
        means.append(values.mean(axis=0))
        variances.append(values.var(axis=0))
    mean = np.mean(means, axis=0)
    # Total variance includes between-basin mean variation, with each basin
    # receiving equal weight irrespective of its number of valid records.
    variance = np.mean(variances, axis=0) + np.mean((np.asarray(means)-mean)**2, axis=0)
    scale = np.sqrt(np.maximum(variance, 0.))
    constant = scale <= 1e-8
    scale[constant] = 1.
    return dict(mean=mean, scale=scale, constant=constant)


def standardize_coordinates(features, fitted):
    """Apply already fitted coordinates without evaluation-data statistics."""
    x = np.asarray(features)
    mean, scale = np.asarray(fitted["mean"]), np.asarray(fitted["scale"])
    if (x.ndim != 3 or x.shape[1:] != mean.shape or scale.shape != mean.shape
            or not np.isfinite(x).all() or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Coordinate shape or fixed scaling is invalid")
    return (x.astype(np.float64)-mean)/scale


def select_support(calendar, *, policy, features=None, window_days=365,
                   max_points=16, check=None):
    """Return chronological support indices, full counts and distance metadata.

    policy is grid, recent, or nearest. nearest receives only covariates in
    fixed coordinates; it never reads labels or changes the distance scale.
    The mature-date interval [issue-window_days, issue] is closed. Tied
    nearest distances prefer the earlier mature case. Output is re-sorted by
    mature date to retain the existing raw-support contract.
    """
    if policy not in ("grid", "recent", "nearest"):
        raise ValueError("Unknown mature support selection policy")
    for value in (window_days, max_points):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Positive integer window and support budget required")
    if max_points < 2:
        raise ValueError("At least two slots are required for the grid control")
    issue, mature, site = _calendar(calendar)
    x = None
    if policy == "nearest":
        x = np.asarray(features)
        if (x.ndim != 3 or x.shape[:2] != (len(issue), 2) or x.shape[2] < 1
                or not np.isfinite(x).all()):
            raise ValueError("Nearest selection requires finite fixed coordinates")
        x = x.astype(np.float64, copy=False)
    elif features is not None:
        raise ValueError("Date-only selectors must not silently use coordinates")
    if len(issue) > np.iinfo(np.int32).max:
        raise ValueError("Index table exceeds its compact storage contract")
    indices = np.full((len(issue), 2, max_points), -1, dtype=np.int32)
    available = np.zeros((len(issue), 2), dtype=np.int32)
    mean_squared_distance = np.full((len(issue), 2), np.nan, dtype=np.float64)
    for basin in np.unique(site):
        rows = np.flatnonzero(site == basin)
        rows = rows[np.argsort(issue[rows], kind="stable")]
        if np.any(np.diff(issue[rows]) <= 0):
            raise ValueError("A basin cannot have duplicate issue dates")
        for j in (0, 1):
            arrivals = mature[rows, j]
            lo = np.searchsorted(arrivals, issue[rows]-window_days, side="left")
            hi = np.searchsorted(arrivals, issue[rows], side="right")
            for number, row in enumerate(rows):
                eligible = rows[lo[number]:hi[number]]
                n, count = len(eligible), min(len(eligible), max_points)
                available[row, j] = n
                if n:
                    distance = None
                    if policy == "nearest":
                        delta = x[eligible, j]-x[row, j]
                        distance = np.einsum("ij,ij->i", delta, delta)
                        if not np.isfinite(distance).all():
                            raise FloatingPointError("Nonfinite squared support distance")
                    if n <= max_points:
                        ranks = np.arange(n)
                    elif policy == "grid":
                        ranks = np.arange(max_points, dtype=np.int64)*(n-1)//(max_points-1)
                    elif policy == "recent":
                        ranks = np.arange(n-max_points, n)
                    else:
                        # eligible is chronological, so a stable sort supplies
                        # the declared deterministic tie-break without labels.
                        ranks = np.sort(np.argsort(distance, kind="stable")[:count])
                    indices[row, j, :count] = eligible[ranks]
                    if distance is not None:
                        mean_squared_distance[row, j] = math.fsum(float(v) for v in distance[ranks])/count
                if check is not None and number % 256 == 0:
                    check()
    return dict(indices=indices, available=available,
                mean_squared_distance=mean_squared_distance)
