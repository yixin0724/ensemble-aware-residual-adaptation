"""Unclipped forward seasonal differences, separate from a forecast map.

These are ordinary cross-product log-mean estimates. They do not identify a
true precipitation error or use runoff labels. A January snapshot admits only
released forecast/reference pairs and stays fixed within that year.
"""
from dataclasses import dataclass

import numpy as np

from .mature_weather import _days, _nonnegative_integer
from .forecast_perturbations import path_features
from .raw_inputs import standardize


@dataclass(frozen=True)
class SeasonalWeatherPrior:
    issue: np.ndarray
    positions: np.ndarray
    cutoff: np.ndarray
    shift: np.ndarray
    month_pair_count: np.ndarray
    global_pair_count: np.ndarray


def seasonal_prior(origins, forecast, reference_days, reference, issues, *,
                   positions, freeze_at, shrinkage=30., reference_delay_days=2,
                   forecast_delivery_days=1, check=None):
    """Return d before clipping, with explicit calendar and support metadata.

    Each pair is aligned by its valid day, not by a common column date. Source
    values after the last allowed snapshot are not indexed as references.
    Support counts are audit metadata; they are not added to model features.
    """
    origin = _days(origins, "origins")
    refs = _days(reference_days, "reference_days")
    query = _days(issues, "issues")
    p, f = np.asarray(reference), np.asarray(forecast)
    pos = np.asarray(positions)
    reference_delay_days = _nonnegative_integer(reference_delay_days, "reference delay")
    forecast_delivery_days = _nonnegative_integer(forecast_delivery_days, "forecast delay")
    freeze = np.datetime64(freeze_at, "D")
    if np.isnat(freeze) or freeze != freeze.astype("datetime64[Y]").astype("datetime64[D]"):
        raise ValueError("Freeze the last prior at an explicit January 1")
    if (p.shape != refs.shape or f.ndim != 2 or f.shape[0] != len(origin)
            or p.dtype.kind not in "fiu" or f.dtype.kind not in "fiu"):
        raise ValueError("Source arrays must match their source calendars")
    if (pos.ndim != 1 or not len(pos) or pos.dtype.kind not in "iu" or (pos < 1).any()
            or (pos > f.shape[1]).any() or len(np.unique(pos)) != len(pos)):
        raise ValueError("Use unique positive original positions")
    if not np.isfinite(shrinkage) or shrinkage <= 0:
        raise ValueError("The seasonal shrinkage weight must be positive")
    pos = pos.astype(np.int64)
    dates = query.astype("datetime64[D]")
    cutoffs = np.minimum(dates.astype("datetime64[Y]").astype("datetime64[D]"), freeze)
    cutoff_int = cutoffs.astype(np.int64)
    admitted_rows = np.flatnonzero(refs + reference_delay_days <= cutoff_int.max())
    pair_dates = refs[admitted_rows]
    expected_origins = pair_dates[:, None] - pos[None, :] + 1
    oi = np.searchsorted(origin, expected_origins)
    safe = np.minimum(oi, len(origin) - 1)
    matched = (oi < len(origin)) & (origin[safe] == expected_origins)
    ff = f[safe, pos[None, :] - 1].astype(np.float64)
    pp = p[admitted_rows].astype(np.float64)[:, None]
    good = matched & np.isfinite(ff) & (ff >= 0) & np.isfinite(pp) & (pp >= 0)
    diff = np.zeros_like(ff)
    log_f = np.log1p(np.where(good, ff, 0.))
    log_p = np.log1p(np.where(np.isfinite(pp) & (pp >= 0), pp, 0.))
    diff[good] = np.broadcast_to(log_p, ff.shape)[good] - log_f[good]
    release = np.maximum(pair_dates[:, None] + reference_delay_days,
                         expected_origins + forecast_delivery_days)
    months = pair_dates.astype("datetime64[D]").astype("datetime64[M]").astype(int) % 12
    valid_dates = query[:, None] - forecast_delivery_days + pos[None, :] - 1
    valid_month = valid_dates.astype("datetime64[D]").astype("datetime64[M]").astype(int) % 12
    shift = np.empty((len(query), len(pos)), dtype=np.float64)
    month_count = np.empty_like(shift, dtype=np.int64)
    global_count = np.empty_like(shift, dtype=np.int64)
    for cut in np.unique(cutoff_int):
        rows = np.flatnonzero(cutoff_int == cut)
        for j in range(len(pos)):
            take = good[:, j] & (release[:, j] <= cut)
            count = np.bincount(months[take], minlength=12)
            total = np.bincount(months[take], weights=diff[take, j], minlength=12)
            n = int(count.sum())
            global_mean = total.sum() / n if n else 0.
            prior = (total + shrinkage * global_mean) / (count + shrinkage)
            shift[rows, j] = prior[valid_month[rows, j]]
            month_count[rows, j] = count[valid_month[rows, j]]
            global_count[rows, j] = n
        if check is not None:
            check()
    if (not np.isfinite(shift).all() or (cutoff_int > query).any()
            or (month_count < 0).any() or (global_count < month_count).any()):
        raise AssertionError("Invalid seasonal prior or publication cutoff")
    return SeasonalWeatherPrior(dates, pos, cutoffs, shift, month_count, global_count)


def represented_weather_path(native_path, shift, stats, *, target, available):
    """A deterministic map of the *same exposed* native input and prior.

    Reconstruct rain from the frozen standardized raw-position columns. Using
    a separate full-precision weather archive here would quietly change the
    actual numeric information given to the two otherwise matched learners.
    """
    if target not in (0, 1):
        raise ValueError("Choose D+1 or D+7")
    native, shift, available = np.asarray(native_path), np.asarray(shift), np.asarray(available)
    k = (4, 10)[target]
    mean, std = np.asarray(stats["mean"]), np.asarray(stats["std"])
    if (native.shape != (len(shift), 6 + 2 * k) or shift.ndim != 2 or shift.shape[1] < k
            or available.shape != (len(shift), 2) or available.dtype != bool
            or mean.shape != (6 + 2 * k,) or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("Require the original path scaler and independent publication mask")
    keep = available[:, target]
    result = native.copy()
    if keep.any():
        columns = 6 + 2 * np.arange(k)
        raw = native[keep][:, columns].astype(np.float64) * std[columns] + mean[columns]
        raw = np.maximum(raw, 0.)  # Only floating-point reconstruction can cross zero.
        mapped_log = np.maximum(0., np.log1p(raw) + shift[keep, :k])
        result[keep] = standardize(path_features(np.expm1(mapped_log)), stats)
    if not np.isfinite(result).all():
        raise ValueError("A represented path must retain finite placeholders")
    return result


def append_prior_features(x, names, shift, *, target, available, mapped_path=None):
    """Keep the native feature prefix exact; add only the declared prior view."""
    if target not in (0, 1):
        raise ValueError("Choose D+1 or D+7")
    x, shift, available = np.asarray(x), np.asarray(shift), np.asarray(available)
    k = (4, 10)[target]
    if (x.ndim != 2 or len(names) != x.shape[1] or shift.ndim != 2
            or shift.shape[0] != len(x) or shift.shape[1] < k
            or available.shape != (len(x), 2) or available.dtype != bool):
        raise ValueError("Feature, prior and publication identities must align")
    d = shift[:, :k].astype(np.float64, copy=True)
    if not np.isfinite(d).all():
        raise ValueError("A prior, including a zero-support prior, must be finite")
    d[~available[:, target]] = 0.
    parts = [x, d]
    columns = list(names) + [f"seasonal_log_difference_position{j}" for j in range(1, k + 1)]
    if mapped_path is not None:
        mapped = np.asarray(mapped_path)
        # Six summaries plus raw/log1p values at each allowed position.
        if mapped.shape != (len(x), 6 + 2 * k) or not np.isfinite(mapped).all():
            raise ValueError("Use the original standardized mapped path and summaries")
        parts.append(mapped)
        columns += [f"explicit_mapped_path_{j}" for j in range(mapped.shape[1])]
    result = np.concatenate(parts, axis=1)
    if not np.isfinite(result).all():
        raise ValueError("All non-published rows retain finite placeholders")
    return result, columns
