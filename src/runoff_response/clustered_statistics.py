"""Paired HUC and target-calendar block statistics for fixed issued forecasts.

The arithmetic preserves the R39 study's paired_bootstrap implementation.
This standalone interface has no experiment-directory imports and does not
establish data independence, choose forecasts, or rerun an online policy.
HUC labels must come from declared basin metadata, not inferred station IDs.
"""
import numbers

import numpy as np


def _positive_integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate(ds, predictions, pairs, hucs, replicates, seed, block_days, coverage, main_comparisons):
    _positive_integer(replicates, "replicates", 2)
    _positive_integer(seed, "seed", 0)
    _positive_integer(block_days, "block_days")
    _positive_integer(main_comparisons, "main_comparisons")
    if (isinstance(coverage, bool) or not isinstance(coverage, numbers.Real)
            or not np.isfinite(coverage) or not 0 < coverage < 1):
        raise ValueError("coverage must be finite and between zero and one")
    if (not pairs or any(len(pair) != 2 or pair[0] == pair[1]
                         or any(not isinstance(name, str) or not name for name in pair) for pair in pairs)
            or len(set(map(tuple, pairs))) != len(pairs)):
        raise ValueError("Declare distinct, unique, ordered prediction pairs")
    if main_comparisons < 2 * len(pairs):
        raise ValueError("The comparison family must include both leads of every declared pair")
    if (len(hucs) < 2 or any(not isinstance(huc, str) or not huc.strip() for huc in hucs)):
        raise ValueError("Supply one nonempty metadata HUC string for every basin index")
    site = np.asarray(ds["site_index"])
    dates = np.asarray(ds["target_date"])
    y = np.asarray(ds["y"], dtype=np.float64)
    if (site.ndim != 1 or not len(site) or site.dtype.kind not in "iu"
            or site.min() < 0 or site.max() >= len(hucs)):
        raise ValueError("HUC mapping does not match the declared site index")
    if (dates.shape != (len(site), 2) or dates.dtype != np.dtype("datetime64[D]")
            or np.any(np.isnat(dates))
            or not np.array_equal(dates[:, 1], dates[:, 0] + np.timedelta64(6, "D"))):
        raise ValueError("Declare valid daily D+1/D+7 target dates")
    if "issue" in ds and not np.array_equal(np.asarray(ds["issue"]) + np.timedelta64(1, "D"), dates[:, 0]):
        raise ValueError("Target dates do not match the issued D+1/D+7 forecasts")
    if y.shape != dates.shape or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("Daily runoff observations must be finite and nonnegative")
    day0 = dates.min()
    days = int((dates.max() - day0) / np.timedelta64(1, "D")) + 1
    if block_days > days:
        raise ValueError("A circular block cannot exceed this declared target calendar")
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    values = {}
    for name in names:
        value = np.asarray(predictions[name], dtype=np.float64)
        if value.shape != y.shape or not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError(f"Invalid complete runoff point forecast: {name}")
        values[name] = value
    return site, dates, y, values, names, day0, days


def block_counts(rng, days, width):
    """One synchronized circular target-calendar draw, preserving R39 RNG order."""
    starts = rng.integers(days, size=(days + width - 1) // width)
    index = ((starts[:, None] + np.arange(width)[None]) % days).ravel()[:days]
    return np.bincount(index, minlength=days)


def paired_bootstrap(ds, predictions, pairs, hucs, *, replicates=2000, seed=20261039,
                     block_days=90, coverage=.95, main_comparisons=8, guard=None):
    """Return paired G samples and intervals conditional on fixed forecasts.

    Resample whole observed HUCs, retaining all their constituent basins.
    Every model, basin and lead shares a replicate's sampled target-day counts.
    Basin weights are HUC multiplicities, not equal weights over HUC means.
    Basins with fewer than 20 original rows are inactive, as in R39. A selected
    basin without sampled time support is omitted in that draw and counted in
    the report. Active zero SSE is an explicit error; it is not epsilon-clipped.

    The caller must bind hucs to the dataset's basin order and record its source.
    The function does not refit models or reconstruct online feedback under a
    resampled calendar. It cannot turn reused development into new confirmation.
    """
    site, dates, y, values, names, day0, days = _validate(
        ds, predictions, pairs, hucs, replicates, seed, block_days, coverage, main_comparisons)
    cube = np.zeros((len(names), len(hucs), 2, days))
    counts = np.zeros((len(hucs), 2, days))
    for j in (0, 1):
        index = (dates[:, j] - day0).astype(int)
        if len(set(zip(site.tolist(), index.tolist()))) != len(site):
            raise ValueError("Bootstrap requires one target per station/lead/day")
        counts[site, j, index] = 1.
        for i, name in enumerate(names):
            cube[i, site, j, index] = (values[name][:, j] - y[:, j])**2
    active = np.bincount(site, minlength=len(hucs)) >= 20
    groups = sorted({huc for huc, keep in zip(hucs, active) if keep})
    if len(groups) < 2:
        raise ValueError("At least two observed HUC clusters are required")
    huc_index = np.array([groups.index(huc) if huc in groups else 0 for huc in hucs])
    rng = np.random.default_rng(seed)
    samples = np.empty((replicates, len(pairs), 2))
    missing_station_replicates = 0
    for start in range(0, replicates, 32):
        stop = min(start + 32, replicates)
        times, spatial = [], []
        for _ in range(start, stop):
            clusters = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
            spatial.append(clusters[huc_index] * active)
            times.append(block_counts(rng, days, block_days))
        time_weights = np.asarray(times, float)
        spatial = np.asarray(spatial, float)
        total = (cube.reshape(-1, days) @ time_weights.T).reshape(len(names), len(hucs), 2, stop-start)
        support = (counts.reshape(-1, days) @ time_weights.T).reshape(len(hucs), 2, stop-start)
        for k, (first, second) in enumerate(pairs):
            for j in (0, 1):
                a = total[names.index(first), :, j].T
                b = total[names.index(second), :, j].T
                available = support[:, j].T > 0
                weights = spatial * available
                if np.any((a <= 0) & (weights > 0)) or np.any((b <= 0) & (weights > 0)):
                    raise ValueError("Zero resampled SSE needs an explicit analysis revision")
                if np.any(weights.sum(axis=1) == 0):
                    raise ValueError("Empty resampled support")
                safe_a = np.where(weights > 0, a, 1.)
                safe_b = np.where(weights > 0, b, 1.)
                logs = .5 * (np.log(safe_a) - np.log(safe_b))
                samples[start:stop, k, j] = np.exp((logs * weights).sum(axis=1) / weights.sum(axis=1))
        missing_station_replicates += int((~(support[active] > 0).all(axis=(0, 1))).sum())
        if guard is not None:
            guard.check()
    alpha = 1. - coverage
    rows = []
    for k, (first, second) in enumerate(pairs):
        for j, lead in enumerate((1, 7)):
            value = samples[:, k, j]
            rows.append(dict(numerator=first, denominator=second, lead=lead,
                pointwise_interval=np.quantile(value, [alpha/2, 1.-alpha/2]).tolist(),
                bonferroni_interval=np.quantile(value, [alpha/(2*main_comparisons),
                                                      1.-alpha/(2*main_comparisons)]).tolist(),
                fraction_less_than_one=float(np.mean(value < 1.)),
                bootstrap_median=float(np.median(value))))
    report = dict(seed=seed, replicates=replicates, block_days=block_days, huc_count=len(groups),
        target_day_start=str(day0), target_days=days, coverage=coverage, simultaneous_comparisons=main_comparisons,
        scheme="whole HUC with replacement and common circular target-day blocks; basin-equal ratios",
        conditional_on_issued_forecasts=True, policy_retraining_or_resimulation=False,
        replicates_with_any_station_lead_without_time_support=missing_station_replicates, intervals=rows)
    return samples, report
