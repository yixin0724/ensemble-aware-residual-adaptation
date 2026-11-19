"""Matched information ablations for conditional point pooling.

This is an ordinary ridge estimator, with the issued native head state studied
as additional information. It does not claim a new optimizer or calibrated
event probabilities for point-only supervised heads.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

RULES = ("scalar", "basin", "context", "native", "additive_context", "additive_native")
RIDGES = (.001, .01, .1, 1., 10., 100.)
LEADS = (1, 7)
NATIVE_NAMES = ("center_R", "positive_probability", "negative_probability",
                "log1p_positive_amplitude_R", "log1p_negative_amplitude_R",
                "positive_expectation_R", "negative_expectation_R", "log_threshold")


def matured_mask(ds, cutoff, lead):
    if lead not in (0, 1):
        raise ValueError("Expected the D+1 or D+7 column")
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    target = np.asarray(ds["target_date"], dtype="datetime64[D]")
    maturity = np.asarray(ds["maturity"], dtype="datetime64[D]")
    boundary = np.datetime64(cutoff, "D")
    if (np.isnat(boundary) or target.shape != (len(issue), 2)
            or not np.array_equal(target, issue[:, None] + np.array(LEADS).astype("timedelta64[D]"))
            or not np.array_equal(maturity, target + np.timedelta64(2, "D"))):
        raise ValueError("Dates must respect the explicit lead and maturity contract")
    return ((issue >= np.datetime64("2009-01-01")) & (issue < boundary)
            & (maturity[:, lead] <= boundary)
            & ds["input_available"][:, lead] & ds["observation_valid"][:, lead])


def features(ds, point_members, native, lead, rule, sites):
    """No labels or evaluation thresholds are inspected here.

    point_members[:, 0] is the target, followed by the three other families.
    Native data belongs to the same lead and the same target model family.
    """
    if rule not in RULES or lead not in (0, 1):
        raise ValueError("Undeclared rule or lead")
    n = len(ds["issue"])
    p = np.asarray(point_members, dtype=float)
    if p.shape != (n, 4):
        raise ValueError("Exactly four same-lead family means are required")
    parts = [np.ones((n, 1))]
    names = ["intercept"]
    if rule == "scalar":
        return parts[0], names
    si = np.asarray(ds["site_index"])
    if np.any(si < 0) or np.any(si >= sites):
        raise ValueError("Known basin indices are required")
    parts.append(np.eye(sites)[si])
    names += [f"basin_{i}" for i in range(sites)]
    if rule != "basin":
        s = np.asarray(ds["scale"][:, lead], dtype=float)
        if not np.isfinite(s).all() or np.any(s <= 0):
            raise ValueError("The declared training scale must be finite and positive")
        blocks = (("state", ds["state"]), ("season", ds["season"][:, lead]),
                  ("weather", ds["path1" if lead == 0 else "path7"]),
                  ("base_state", ds["base_state"][:, lead]),
                  ("base_R", ds["base"][:, lead, None] / s[:, None]),
                  ("points_R", p / s[:, None]),
                  ("log_scales", np.log(ds["scale_info"][:, lead])))
        for label, values in blocks:
            values = np.asarray(values, dtype=float)
            if values.ndim != 2 or len(values) != n:
                raise ValueError("Feature blocks must align with issued rows")
            parts.append(values)
            names += [f"{label}_{i}" for i in range(values.shape[1])]
    if rule.endswith("native"):
        z = np.asarray(native, dtype=float)
        if z.shape != (n, len(NATIVE_NAMES)):
            raise ValueError("Use the eight declared same-lead native head quantities")
        parts.append(z)
        names += list(NATIVE_NAMES)
    return np.column_stack(parts), names


def basin_weights(site_index, sites):
    si = np.asarray(site_index, dtype=int)
    counts = np.bincount(si, minlength=sites)
    if np.any(counts < 20):
        raise ValueError("Every basin requires at least 20 mature fitting rows")
    return 1. / (sites * counts[si])


@dataclass
class RidgePool:
    rule: str
    ridge: float | None
    mean: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray

    def normalized(self, x):
        return (np.asarray(x, dtype=float) - self.mean) / self.scale

    def apply(self, x, base, target, background, scale):
        x = np.asarray(x, dtype=float)
        arrays = [np.asarray(a, dtype=float) for a in (base, target, background, scale)]
        if (x.ndim != 2 or x.shape[1] != len(self.coefficient)
                or any(a.shape != (len(x),) for a in arrays)
                or not all(np.isfinite(a).all() for a in [x, *arrays])
                or np.any(arrays[3] <= 0) or any(np.any(a < 0) for a in arrays[:3])):
            raise ValueError("Prediction requires aligned, finite issued inputs")
        base, target, background, scale = arrays
        shift = self.normalized(x) @ self.coefficient
        if self.rule.startswith("additive_"):
            output = np.maximum(base + scale * shift, 0.)
            weight = np.full(len(x), np.nan)
            raw_weight = weight.copy()
        else:
            raw_weight = .25 + shift
            weight = np.clip(raw_weight, 0., 1.)
            output = np.maximum(base + (weight - .25) * (target - background), 0.)
        if self.ridge is None:
            # Preserve the exact original mean, including its averaging order.
            if not np.array_equal(output, base):
                raise AssertionError("Identity must recover the original pooled point")
        return dict(prediction=output, weight=weight, raw_weight=raw_weight, normalized_shift=shift)


def fit_path(x, residual, difference, weight, rule, ridges=RIDGES):
    """Fit all fixed positive ridges from the same sufficient statistics."""
    x, y, d, w = (np.asarray(a, dtype=float) for a in (x, residual, difference, weight))
    if (rule not in RULES or x.ndim != 2 or len(x) < 20
            or any(a.shape != (len(x),) for a in (y, d, w))
            or not all(np.isfinite(a).all() for a in (x, y, d, w))
            or np.any(w <= 0) or not np.isclose(w.sum(), 1., rtol=1e-12, atol=1e-12)
            or not np.array_equal(x[:, 0], np.ones(len(x)))
            or any(not np.isfinite(v) or v <= 0 for v in ridges)):
        raise ValueError("Invalid mature fitting data or declared regularization")
    mean = w @ x
    centered = x - mean
    scale = np.sqrt(w @ np.square(centered))
    scale[scale < 1e-8] = 1.
    mean[0], scale[0] = 0., 1.
    h = (x - mean) / scale
    phi = h if rule.startswith("additive_") else h * d[:, None]
    gram = phi.T @ (w[:, None] * phi)
    rhs = phi.T @ (w * y)
    gram = (gram + gram.T) / 2
    vals, vec = np.linalg.eigh(gram)
    if vals.min() < -1e-9 * max(1., abs(vals).max()):
        raise FloatingPointError("The weighted Gram matrix is not positive semidefinite")
    vals = np.maximum(vals, 0.)
    projected = vec.T @ rhs
    result = [RidgePool(rule, None, mean.copy(), scale.copy(), np.zeros(x.shape[1]))]
    for ridge in ridges:
        coefficient = vec @ (projected / (vals + ridge))
        if not np.isfinite(coefficient).all():
            raise FloatingPointError("Nonfinite ridge solution")
        result.append(RidgePool(rule, float(ridge), mean.copy(), scale.copy(), coefficient))
    return result
