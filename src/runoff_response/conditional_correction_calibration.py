"""Small delayed ridge calibrators for the strength of an issued correction.

Only the issued point, historical base and declared training scale form the
features. Normal equations fit an unconstrained adjustment; a declared [0, 1]
projection of the resulting multiplier bounds the published prediction.
This is a regularized calibration construction, not a new ridge estimator.
"""
from dataclasses import dataclass
import hashlib

import numpy as np

from .independent_feedback import validate_calendar


@dataclass(frozen=True)
class CorrectionCalibrationSpec:
    kind: str = "identity"
    half_life_days: float | None = None
    ridge: float = 1.

    def __post_init__(self):
        if self.kind not in ("identity", "scalar", "signed", "context"):
            raise ValueError("Choose identity, scalar, signed, or context calibration")
        if self.half_life_days is not None and (not np.isfinite(self.half_life_days)
                                               or self.half_life_days <= 0):
            raise ValueError("Half-life must be positive, or None")
        if not np.isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError("A finite positive ridge penalty is required")


def visible_basis(point, base, scale, kind):
    """Return correction z and multiplier basis h, using no target labels."""
    z = (point - base) / scale
    if kind in ("identity", "scalar"):
        h = np.ones(z.shape + (1,))
    elif kind == "signed":
        h = np.stack((z >= 0, z < 0), axis=-1).astype(float)
    elif kind == "context":
        size = np.abs(z)
        level = base / scale
        h = np.stack((np.ones_like(z), z / (1 + size),
                      size / (1 + size), level / (1 + level)), axis=-1)
    else:
        raise ValueError("Unknown visible basis")
    return z, h


def calibrate(ds, point, base, spec, *, issued_mask, event_days, guard=None):
    """Online, station/lead separate calibration of already-issued points.

Let phi=z*h and e=(Q-point)/scale. At a publication date, only mature past
rows contribute decay-weighted phi*phi' and phi*e. Beta minimizes their
squared risk plus ridge*||beta||^2, hence has an identity (beta=0) prior.
The published multiplier is clip(1+h*beta, 0, 1). Projection means this is
not an optimizer of the projected empirical risk. No pooled station data,
new neural training, or recomputation of the original issued point occurs.
"""
    if not isinstance(spec, CorrectionCalibrationSpec):
        raise TypeError("CorrectionCalibrationSpec required")
    mask, days, maturity, releases, order = validate_calendar(ds, issued_mask, event_days)
    point, base = np.asarray(point, float), np.asarray(base, float)
    scale = np.asarray(ds["scale"], float)
    site = np.asarray(ds["site_index"])
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    if any(x.shape != mask.shape for x in (point, base, scale)):
        raise ValueError("Point, base, scale and publication masks must align")
    if (not np.isfinite(point[mask]).all() or (point[mask] < 0).any()
            or not np.isnan(point[~mask]).all() or not np.isfinite(base[mask]).all()
            or (base[mask] < 0).any() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Nonnegative published forecasts and positive finite scales required")
    if site.shape != (len(mask),) or not np.issubdtype(site.dtype, np.integer) or (site < 0).any():
        raise ValueError("Nonnegative aligned integer station indices required")
    z, h = visible_basis(point, base, scale, spec.kind)
    phi = z[..., None] * h
    k, basins = h.shape[-1], int(site.max()) + 1
    gram = np.zeros((basins, 2, k, k))
    cross = np.zeros((basins, 2, k))
    count = np.zeros((basins, 2))
    prediction = np.full(mask.shape, np.nan)
    multiplier = np.full(mask.shape, np.nan)
    raw_multiplier = np.full(mask.shape, np.nan)
    if spec.kind == "identity":
        prediction[mask] = point[mask]
        multiplier[mask] = raw_multiplier[mask] = 1.
        return dict(prediction=prediction, multiplier=multiplier, raw_multiplier=raw_multiplier,
                    final_state=dict(gram=gram, cross=cross, effective_count=count), trace=[],
                    contract=dict(updates=False, cold_start=True, feature_dimension=k,
                                  independent_leads=True, no_point_recomputation=True))
    pointers, trace = [0, 0], []
    hashes = [hashlib.sha256(), hashlib.sha256()]
    starts = np.searchsorted(issue[order], days, side="left")
    stops = np.searchsorted(issue[order], days, side="right")
    previous = days[0]
    for day, first, last in zip(days, starts, stops):
        elapsed = int((day - previous).astype(int))
        decay = 1. if spec.half_life_days is None else np.exp2(-elapsed / spec.half_life_days)
        gram *= decay
        cross *= decay
        count *= decay
        for j, lead in enumerate((1, 7)):
            release = releases[j]
            end = int(np.searchsorted(maturity[release, j], day, side="right"))
            ready = release[pointers[j]:end]
            if len(ready):
                if (np.any(issue[ready] >= day) or np.any(maturity[ready, j] > day)
                        or not mask[ready, j].all() or not ds["observation_valid"][ready, j].all()):
                    raise AssertionError("Only previously published, mature valid targets may update")
                error = (np.asarray(ds["y"])[ready, j] - point[ready, j]) / scale[ready, j]
                x = phi[ready, j]
                age = (day - maturity[ready, j]).astype(int)
                w = np.ones(len(ready)) if spec.half_life_days is None else np.exp2(-age / spec.half_life_days)
                np.add.at(gram[:, j], site[ready], w[:, None, None] * x[:, :, None] * x[:, None, :])
                np.add.at(cross[:, j], site[ready], w[:, None] * x * error[:, None])
                np.add.at(count[:, j], site[ready], w)
                hashes[j].update(np.asarray([int(day.astype(int)), len(ready)], dtype="<i8").tobytes())
                hashes[j].update(np.asarray(ready, dtype="<i8").tobytes())
                trace.append(dict(day=str(day), lead=lead, new_rows=len(ready),
                                  latest_target=str(ds["target_date"][ready, j].max())))
            pointers[j] = end
            rows = order[first:last]
            rows = rows[mask[rows, j]]
            if len(np.unique(site[rows])) != len(rows):
                raise ValueError("At most one prediction per station, date and lead")
            if not len(rows):
                continue
            which = site[rows]
            beta = np.linalg.solve(gram[which, j] + spec.ridge * np.eye(k)[None],
                                   cross[which, j, :, None])[..., 0]
            raw = 1 + np.einsum("ni,ni->n", h[rows, j], beta)
            gamma = np.clip(raw, 0., 1.)
            q = base[rows, j] + gamma * (point[rows, j] - base[rows, j])
            # Preserve declared endpoints bit for bit.
            q[gamma == 1.] = point[rows[gamma == 1.], j]
            q[gamma == 0.] = base[rows[gamma == 0.], j]
            prediction[rows, j], multiplier[rows, j], raw_multiplier[rows, j] = q, gamma, raw
        previous = day
        if guard is not None:
            guard.check()
    if (not np.isfinite(prediction[mask]).all() or (prediction[mask] < 0).any()
            or not np.isnan(prediction[~mask]).all() or not np.isfinite(gram).all()
            or not np.isfinite(cross).all()):
        raise FloatingPointError("Calibration violated numerical or publication support")
    tolerance = 1e-12 * np.maximum(1, np.maximum(point[mask], base[mask]))
    if (np.any(prediction[mask] < np.minimum(point[mask], base[mask]) - tolerance)
            or np.any(prediction[mask] > np.maximum(point[mask], base[mask]) + tolerance)):
        raise AssertionError("Bounded correction must lie between base and original point")
    return dict(prediction=prediction, multiplier=multiplier, raw_multiplier=raw_multiplier,
                final_state=dict(gram=gram, cross=cross, effective_count=count), trace=trace,
                contract=dict(updates=True, cold_start=True, feature_dimension=k,
                              independent_leads=True, no_point_recomputation=True,
                              ridge_center="identity_adjustment", multiplier_bounds=[0., 1.],
                              risk_fit="unconstrained_before_multiplier_projection",
                              issued_by_lead=mask.sum(axis=0).tolist(), released_by_lead=pointers,
                              delays_days=[3, 9], release_sha256=[x.hexdigest() for x in hashes]))
