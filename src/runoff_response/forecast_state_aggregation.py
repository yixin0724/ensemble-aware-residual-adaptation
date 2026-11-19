"""Ordinary delayed-risk aggregation of already issued forecast states.

No neural state is recomputed or changed here. The alternatives must be the
points actually produced at their issue dates. Forecast publication, label
release and later scoring retain their separate contracts.
"""
from dataclasses import dataclass
import hashlib

import numpy as np

from .feedback_risk import simplex_risk
from .independent_feedback import validate_calendar


@dataclass(frozen=True)
class ForecastStateSpec:
    kind: str
    state: int | None = None
    half_life_days: float | None = None
    ridge: float = 0.1
    learning_rate: float = 0.1

    def __post_init__(self):
        if self.kind not in ("fixed", "equal", "risk", "exponential"):
            raise ValueError("Choose an explicit ordinary state rule")
        if self.kind == "fixed" and (isinstance(self.state, bool)
                or not isinstance(self.state, int) or self.state < 0):
            raise ValueError("A fixed rule needs a nonnegative integer state")
        if self.half_life_days is not None and (not np.isfinite(self.half_life_days)
                or self.half_life_days <= 0):
            raise ValueError("Use a positive half-life, or None for no decay")
        if not np.isfinite(self.ridge) or self.ridge < 0:
            raise ValueError("Nonnegative finite risk regularization required")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Positive finite exponential learning rate required")


def aggregate(ds, states, spec, *, issued_mask, event_days, guard=None):
    """Aggregate two to four stored nonnegative states, independently by lead.

The risk rule uses the existing simplex quadratic solver and a prior on the
last supplied state. For the study this is the original updated/calibrated
system. The exponential rule starts with equal weights. Both read squared
errors only after the corresponding target date plus two days.
"""
    if not isinstance(spec, ForecastStateSpec):
        raise TypeError("ForecastStateSpec required")
    mask, days, maturity, releases, order = validate_calendar(ds, issued_mask, event_days)
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    site = np.asarray(ds["site_index"])
    scale = np.asarray(ds["scale"], dtype=np.float64)
    p = np.asarray(states, dtype=np.float64)
    if (p.ndim != 3 or p.shape[:2] != mask.shape or not 2 <= p.shape[2] <= 4
            or not np.isfinite(p[mask]).all() or (p[mask] < 0).any()
            or not np.isnan(p[~mask]).all()):
        raise ValueError("Two to four finite nonnegative issued states; NaN outside the publication mask")
    if (site.shape != (len(issue),) or not np.issubdtype(site.dtype, np.integer)
            or (site < 0).any() or scale.shape != mask.shape
            or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Aligned nonnegative station indices and positive declared scales required")
    if spec.kind == "fixed" and spec.state >= p.shape[2]:
        raise ValueError("Fixed state is outside the supplied alternatives")
    basins, experts = int(site.max()) + 1, p.shape[2]
    prediction = np.full(mask.shape, np.nan)
    weights = np.full(p.shape, np.nan)
    total = np.zeros((basins, 2, experts, experts))
    count = np.zeros((basins, 2))
    pointers, trace = [0, 0], []
    digests = [hashlib.sha256(), hashlib.sha256()]

    if spec.kind in ("fixed", "equal"):
        w = np.eye(experts)[spec.state] if spec.kind == "fixed" else np.full(experts, 1. / experts)
        weights[mask] = w
        prediction[mask] = p[mask, spec.state] if spec.kind == "fixed" else p[mask].mean(axis=1)
        return dict(prediction=prediction, weights=weights,
            final_state=dict(risk_sum=total, effective_count=count), trace=trace,
            contract=dict(risk_updates_enabled=False, cold_start=True,
                issued_rows_by_lead=mask.sum(axis=0).tolist(), released_rows_by_lead=pointers,
                event_days=len(days), independent_leads=True, no_forecast_recomputation=True))

    start = np.searchsorted(issue[order], days, side="left")
    stop = np.searchsorted(issue[order], days, side="right")
    previous = days[0]
    prior = np.eye(experts)[-1]
    for day, first, last in zip(days, start, stop):
        elapsed = int((day-previous).astype(int))
        decay = 1. if spec.half_life_days is None else np.exp2(-elapsed/spec.half_life_days)
        total *= decay
        count *= decay
        for j, lead in enumerate((1, 7)):
            release = releases[j]
            end = int(np.searchsorted(maturity[release, j], day, side="right"))
            ready = release[pointers[j]:end]
            if len(ready):
                if (np.any(issue[ready] >= day) or np.any(maturity[ready, j] > day)
                        or not mask[ready, j].all() or not ds["observation_valid"][ready, j].all()):
                    raise AssertionError("Only earlier published and now mature observations may update risk")
                observed = np.asarray(ds["y"])[ready, j]
                error = (p[ready, j]-observed[:, None])/scale[ready, j, None]
                age = (day-maturity[ready, j]).astype(int)
                weight = np.ones(len(ready)) if spec.half_life_days is None else np.exp2(-age/spec.half_life_days)
                product = weight[:, None, None]*error[:, :, None]*error[:, None, :]
                if not np.isfinite(product).all():
                    raise FloatingPointError("Nonfinite released error moments")
                np.add.at(total[:, j], site[ready], product)
                np.add.at(count[:, j], site[ready], weight)
                digests[j].update(np.asarray([int(day.astype(int)), len(ready)], dtype="<i8").tobytes())
                digests[j].update(np.asarray(ready, dtype="<i8").tobytes())
                trace.append(dict(day=str(day), lead=lead, new_rows=len(ready),
                                  latest_target=str(ds["target_date"][ready, j].max())))
            pointers[j] = end
            rows = order[first:last]
            rows = rows[mask[rows, j]]
            if len(np.unique(site[rows])) != len(rows):
                raise ValueError("At most one forecast per station, date and lead")
            if not len(rows):
                continue
            current = site[rows]
            if spec.kind == "risk":
                w = np.tile(prior, (len(rows), 1))
                available = count[current, j] > 0
                if available.any():
                    indices = current[available]
                    g = total[indices, j]/count[indices, j, None, None]
                    w[available] = simplex_risk(g, np.tile(prior, (len(indices), 1)), ridge=spec.ridge)
            else:
                loss = np.diagonal(total[current, j], axis1=1, axis2=2)
                logits = -spec.learning_rate*loss
                logits -= logits.max(axis=1, keepdims=True)
                w = np.exp(logits)
                w /= w.sum(axis=1, keepdims=True)
            if (not np.isfinite(w).all() or (w < 0).any()
                    or not np.allclose(w.sum(axis=1), 1., atol=1e-10, rtol=0)):
                raise FloatingPointError("Invalid convex state weights")
            weights[rows, j] = w
            prediction[rows, j] = np.einsum("ni,ni->n", w, p[rows, j])
        previous = day
        if guard is not None:
            guard.check()
    if (not np.isfinite(prediction[mask]).all() or (prediction[mask] < 0).any()
            or not np.isnan(prediction[~mask]).all()):
        raise FloatingPointError("State aggregation violated publication support")
    return dict(prediction=prediction, weights=weights,
        final_state=dict(risk_sum=total, effective_count=count), trace=trace,
        contract=dict(risk_updates_enabled=True, cold_start=True,
            issued_rows_by_lead=mask.sum(axis=0).tolist(), released_rows_by_lead=pointers,
            event_days=len(days), independent_leads=True, delays_days=[3, 9],
            no_forecast_recomputation=True, release_sha256=[h.hexdigest() for h in digests]))
