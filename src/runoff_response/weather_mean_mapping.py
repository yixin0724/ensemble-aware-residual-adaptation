"""Causal, low-capacity mean mappings between two daily rainfall products.

The target is log1p reference precipitation, not physical rainfall's conditional
mean. Annual forward snapshots protect the inputs used to train a downstream
runoff model. Recent residuals are centered on the same snapshot's seasonal
prior before being added to the query's seasonal prior.
"""
from dataclasses import dataclass

import numpy as np

from .mature_weather import _days


@dataclass(frozen=True)
class MeanMappedWeather:
    issue: np.ndarray
    positions: np.ndarray
    predicted_log: dict
    prior_cutoff: np.ndarray
    recent_effective_weight: np.ndarray
    half_lives: np.ndarray


def map_log_precipitation(origins, forecast, reference_days, reference, issues, *,
                          positions, freeze_static_at, half_lives=(7., 30., 90.),
                          seasonal_prior_weight=64., recent_prior_weight=64.,
                          reference_delay_days=2, forecast_delivery_days=1, check=None):
    """Map one basin's current forecast using only released historical pairs.

    Position j denotes origin+j-1. Queries use the most recent origin allowed
    by the declared delivery delay. Snapshots update on January 1 through the
    specified final January 1; they stay fixed thereafter. All reference
    labels are filtered by release before they enter either state.

    Missing or negative source rain is unavailable, not replaced by dry rain.
    Current forecast availability is independent of future reference labels.
    """
    origin = _days(origins, "origins")
    refs = _days(reference_days, "reference_days")
    query = _days(issues, "issues")
    rain, obs = np.asarray(forecast), np.asarray(reference)
    pos = np.asarray(positions)
    hs = np.asarray(half_lives, dtype=np.float64)
    freeze = np.datetime64(freeze_static_at, "D")
    if np.isnat(freeze) or freeze != freeze.astype("datetime64[Y]").astype("datetime64[D]"):
        raise ValueError("The final static snapshot must be an explicit January 1")
    if (rain.ndim != 2 or rain.shape[0] != len(origin) or obs.shape != refs.shape
            or rain.dtype.kind not in "fiu" or obs.dtype.kind not in "fiu"):
        raise ValueError("Rain arrays must match their source calendars")
    if (pos.ndim != 1 or not len(pos) or pos.dtype.kind not in "iu" or (pos < 1).any()
            or (pos > rain.shape[1]).any() or len(np.unique(pos)) != len(pos)):
        raise ValueError("Use unique positive original forecast positions")
    if (hs.ndim != 1 or not len(hs) or not np.isfinite(hs).all() or (hs <= 0).any()
            or len(np.unique(hs)) != len(hs)):
        raise ValueError("Half-lives must be unique positive finite values")
    for v in (seasonal_prior_weight, recent_prior_weight):
        if not np.isfinite(v) or v <= 0:
            raise ValueError("Prior weights must be positive and finite")
    for v in (reference_delay_days, forecast_delivery_days):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
            raise ValueError("Source delays must be nonnegative whole days")
    if forecast_delivery_days > reference_delay_days + int(pos.min()) - 1:
        raise ValueError("This mapper requires each forecast to arrive by its paired reference release")
    pos = pos.astype(np.int64)
    k, nh, n = len(pos), len(hs), len(query)

    # Only labels which can have matured by the last query are inspected.
    ref_rows = np.flatnonzero(refs + reference_delay_days <= query[-1])
    pair_refs = refs[ref_rows]
    released = pair_refs + reference_delay_days
    expected = pair_refs[:, None] - pos[None, :] + 1
    oi = np.searchsorted(origin, expected)
    safe = np.minimum(oi, len(origin)-1)
    matched = (oi < len(origin)) & (origin[safe] == expected)
    ff = rain[safe, pos[None, :]-1].astype(np.float64)
    pp = obs[ref_rows].astype(np.float64)[:, None]
    good = matched & np.isfinite(ff) & (ff >= 0) & np.isfinite(pp) & (pp >= 0)
    differences = np.zeros_like(ff)
    log_f = np.log1p(np.where(good, ff, 0.))
    log_p = np.log1p(np.where(np.isfinite(pp) & (pp >= 0), pp, 0.))
    differences[good] = np.broadcast_to(log_p, ff.shape)[good] - log_f[good]
    ref_month = pair_refs.astype("datetime64[D]").astype("datetime64[M]").astype(int) % 12

    current_origins = query - forecast_delivery_days
    qi = np.searchsorted(origin, current_origins)
    qs = np.minimum(qi, len(origin)-1)
    present = (qi < len(origin)) & (origin[qs] == current_origins)
    raw = rain[qs[:, None], pos[None, :]-1].astype(np.float64)
    current_good = present[:, None] & np.isfinite(raw) & (raw >= 0)
    raw_log = np.full((n, k), np.nan)
    raw_log[current_good] = np.log1p(raw[current_good])
    valid_days = current_origins[:, None]+pos[None, :]-1
    valid_month = valid_days.astype("datetime64[D]").astype("datetime64[M]").astype(int) % 12
    outputs = {name: np.full((n, k), np.nan) for name in
               ("static", "seasonal", *(f"recent_h{h:g}" for h in hs))}
    outputs = {"raw": raw_log, **outputs}
    cutoffs = np.empty(n, dtype="datetime64[D]")
    effective = np.empty((nh, n, k), dtype=np.float64)

    totals = np.zeros((k, 12))
    counts = np.zeros((k, 12), dtype=np.int64)
    recent_sum = np.zeros((nh, k, 12))
    recent_count = np.zeros((nh, k, 12))
    decay = np.exp2(-1./hs)[:, None, None]
    global_prior = np.zeros(k)
    seasonal_prior = np.zeros((k, 12))
    first_year = np.datetime64(int(query[0]), "D").astype("datetime64[Y]").astype("datetime64[D]")
    start = min(int(origin[0]), int(pair_refs[0]) if len(pair_refs) else int(query[0]), int(first_year.astype(int)))
    start_date = np.datetime64(start, "D")
    start = int(start_date.astype("datetime64[Y]").astype("datetime64[D]").astype(int))
    active_cutoff = np.datetime64(start, "D")
    p_at, q_at = 0, 0
    columns = np.arange(k)
    for day in range(start, int(query[-1])+1):
        recent_sum *= decay
        recent_count *= decay
        while p_at < len(released) and released[p_at] <= day:
            month = ref_month[p_at]
            ok = good[p_at]
            totals[:, month] += differences[p_at]
            counts[:, month] += ok
            recent_sum[:, :, month] += differences[p_at][None, :]
            recent_count[:, :, month] += ok[None, :]
            p_at += 1
        date = np.datetime64(day, "D")
        year_start = date.astype("datetime64[Y]").astype("datetime64[D]")
        if date == year_start and date <= freeze:
            ct = counts.sum(axis=1)
            global_prior = np.divide(totals.sum(axis=1), ct, out=np.zeros(k), where=ct>0)
            seasonal_prior = ((totals + seasonal_prior_weight*global_prior[:, None])
                              / (counts + seasonal_prior_weight))
            active_cutoff = date
        if q_at < n and day == query[q_at]:
            base = raw_log[q_at]
            month_prior = seasonal_prior[columns, valid_month[q_at]]
            outputs["static"][q_at] = np.maximum(0., base+global_prior)
            outputs["seasonal"][q_at] = np.maximum(0., base+month_prior)
            weight = recent_count.sum(axis=2)
            residual = (recent_sum - recent_count*seasonal_prior[None, :, :]).sum(axis=2)
            shift = month_prior[None, :] + residual/(weight+recent_prior_weight)
            for h_index, h in enumerate(hs):
                outputs[f"recent_h{h:g}"][q_at] = np.maximum(0., base+shift[h_index])
            cutoffs[q_at] = active_cutoff
            effective[:, q_at, :] = weight
            q_at += 1
        if check is not None and (day-start) % 64 == 0:
            check()
    if q_at != n:
        raise AssertionError("Not every requested publication was emitted")
    for name, value in outputs.items():
        if (not np.isfinite(value[current_good]).all() or (value[current_good] < 0).any()
                or not np.isnan(value[~current_good]).all()):
            raise ValueError("Mapped weather changed the current forecast support: " + name)
    if (cutoffs.astype(int) > query).any() or (cutoffs > freeze).any():
        raise AssertionError("A prior used a snapshot after the forecast issue")
    return MeanMappedWeather(np.asarray(issues).astype("datetime64[D]"), pos, outputs, cutoffs, effective, hs)
