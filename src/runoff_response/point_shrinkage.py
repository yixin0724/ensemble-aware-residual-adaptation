"""A two-parameter calibration control, fitted only on permitted past labels."""
import numpy as np


def _pair(point, anchor):
    point, anchor = np.asarray(point, dtype=np.float64), np.asarray(anchor, dtype=np.float64)
    if point.ndim != 2 or anchor.shape != point.shape:
        raise ValueError("Use matching rows-by-horizons point and anchor arrays")
    if not np.isfinite(point).all() or not np.isfinite(anchor).all():
        raise ValueError("Point values and anchors must be finite")
    return point, anchor


def fit_anchor_shrinkage(point, anchor, target, unit, site_index):
    """Equal-basin weighted least squares before projection, constrained to [0,1].

This does not optimize the final log-RMSE criterion or the projected objective.
Each horizon gets one coefficient; no station-specific parameter is fitted.
"""
    point, anchor = _pair(point, anchor)
    target, unit = np.asarray(target, dtype=np.float64), np.asarray(unit, dtype=np.float64)
    site = np.asarray(site_index)
    if target.shape != point.shape or unit.shape != point.shape or site.shape != (len(point),):
        raise ValueError("Fit data must align with the point forecasts")
    if not len(point) or not np.isfinite(target).all() or not np.isfinite(unit).all() or (unit <= 0).any():
        raise ValueError("Use finite past targets and positive units")
    if not np.issubdtype(site.dtype, np.integer) or (site < 0).any():
        raise ValueError("Site indices must be nonnegative integers")
    _, inverse, counts = np.unique(site, return_inverse=True, return_counts=True)
    weights = 1. / counts[inverse]
    direction = (point - anchor) / unit
    response = (target - anchor) / unit
    denominator = np.sum(weights[:, None] * direction**2, axis=0)
    numerator = np.sum(weights[:, None] * direction * response, axis=0)
    coefficient = np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator > 0)
    coefficient = np.clip(coefficient, 0., 1.)
    if not np.isfinite(coefficient).all():
        raise FloatingPointError("Nonfinite shrinkage coefficient")
    return dict(coefficient=coefficient, numerator=numerator, denominator=denominator,
                stations=len(counts), rows=len(point))


def apply_anchor_shrinkage(point, anchor, coefficient):
    """Apply frozen horizon coefficients without any target or scoring field."""
    point, anchor = _pair(point, anchor)
    coefficient = np.asarray(coefficient, dtype=np.float64)
    if coefficient.shape != (point.shape[1],) or not np.isfinite(coefficient).all():
        raise ValueError("One finite coefficient is required per horizon")
    if (coefficient < 0).any() or (coefficient > 1).any():
        raise ValueError("Shrinkage coefficients must lie in [0,1]")
    result = anchor + coefficient * (point - anchor)
    result = np.where(coefficient == 0, anchor, result)
    result = np.where(coefficient == 1, point, result)
    return np.maximum(result, 0.)
