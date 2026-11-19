"""Paired, basin-equal evaluation on frozen, identically supported predictions."""
import math

import numpy as np


def number(value, reason=None):
    value = float(value)
    if math.isnan(value):
        return dict(kind="undefined", value=None, reason=reason or "undefined_quantity")
    if math.isinf(value):
        return dict(kind="positive_infinity" if value > 0 else "negative_infinity", value=None)
    return dict(kind="finite", value=value)


def ratio_record(log_ratio, reason=None):
    log_ratio = float(log_ratio)
    if math.isnan(log_ratio):
        ratio = improvement = float("nan")
    else:
        try:
            ratio = math.exp(log_ratio)
        except OverflowError:
            ratio = float("inf")
        improvement = 100. * (1. - ratio)
    return dict(mean_log_rmse_ratio=number(log_ratio, reason),
        geometric_rmse_ratio=number(ratio, reason), improvement_percent=number(improvement, reason),
        finite_log_ratio_outside_float_ratio_range=bool(math.isfinite(log_ratio) and
            (math.isinf(ratio) or ratio == 0.)))


def point_metrics(y, prediction):
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or prediction.shape != y.shape or len(y) == 0:
        raise ValueError("Metrics require matching, nonempty vectors")
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Missing predictions or labels must not silently change the support")
    error = prediction - y
    if not np.isfinite(error).all():
        raise FloatingPointError("Nonfinite physical residual")
    scale = float(np.max(np.abs(error)))
    if scale:
        normalized = error / scale
        rmse = scale * float(np.sqrt(np.mean(normalized**2)))
        log_rmse = math.log(scale) + .5 * math.log(float(np.mean(normalized**2)))
        mae, bias = scale * float(np.mean(np.abs(normalized))), scale * float(np.mean(normalized))
    else:
        rmse = mae = bias = 0.
        log_rmse = float("-inf")
    # A zero-variance site remains in RMSE comparisons; only its NSE is undefined.
    centered = y - np.mean(y)
    y_scale = float(np.max(np.abs(centered)))
    if np.all(y == y[0]) or y_scale == 0:
        nse, nse_reason = None, "zero_observed_variance"
    elif scale == 0:
        nse, nse_reason = 1., None
    else:
        log_std = math.log(y_scale) + .5 * math.log(float(np.mean((centered / y_scale)**2)))
        try:
            nse = 1. - math.exp(2. * (log_rmse - log_std))
        except OverflowError:
            nse = None
        nse_reason = "outside_finite_float_range" if nse is None else None
    return dict(n=int(len(y)), rmse=rmse, mae=mae, bias=bias, nse=nse,
        nse_undefined_reason=nse_reason, log_rmse=number(log_rmse), exactly_predicted=bool(scale == 0))


def pair_log_ratios(candidate_log_rmse, reference_log_rmse):
    """Return per-site ratios and their equal-site mean, including exact zeros."""
    candidate = np.asarray(candidate_log_rmse, dtype=float)
    reference = np.asarray(reference_log_rmse, dtype=float)
    if candidate.shape != reference.shape or candidate.ndim < 1 or candidate.shape[-1] == 0:
        raise ValueError("Paired logs need the same nonempty station axis")
    if np.isposinf(candidate).any() or np.isposinf(reference).any():
        raise ValueError("An infinite RMSE is not a valid finite-input metric")
    with np.errstate(invalid="ignore"):
        individual = candidate - reference
    both_zero = np.isneginf(candidate) & np.isneginf(reference)
    individual = np.where(both_zero, 0., individual)
    missing = np.isnan(individual).any(axis=-1)
    mixed = np.isneginf(individual).any(axis=-1) & np.isposinf(individual).any(axis=-1)
    with np.errstate(invalid="ignore"):
        overall = np.mean(individual, axis=-1)
    overall = np.where(missing | mixed, np.nan, overall)
    return individual, overall, missing, mixed


def station_table(y, predictions, site_index, names):
    y, predictions, site_index = np.asarray(y), np.asarray(predictions), np.asarray(site_index)
    if predictions.shape != (len(y), len(names)) or site_index.shape != y.shape:
        raise ValueError("Panel dimensions disagree")
    if len(set(names)) != len(names):
        raise ValueError("Prediction names must be unique")
    ids = np.unique(site_index)
    table = {}
    logs = np.empty((len(ids), len(names)))
    for m, name in enumerate(names):
        records = []
        for s, identity in enumerate(ids):
            keep = site_index == identity
            item = point_metrics(y[keep], predictions[keep, m])
            records.append(dict(site_index=int(identity), **item))
            logs[s, m] = -np.inf if item["exactly_predicted"] else item["log_rmse"]["value"]
        table[name] = records
    return table, logs, ids


def paired_report(logs, station_ids, candidate, reference, names):
    c, r = names.index(candidate), names.index(reference)
    each, mean, missing, mixed = pair_log_ratios(logs[:, c], logs[:, r])
    reason = "missing_station_support" if bool(missing) else "both_zero_and_infinite_station_ratios" if bool(mixed) else None
    result = dict(candidate=candidate, reference=reference, stations=len(station_ids),
        **ratio_record(mean, reason),
        station_results=[dict(site_index=int(s), **ratio_record(v, "missing_station_support"))
                         for s, v in zip(station_ids, each)],
        lower_rmse_stations=int(np.sum(each < 0)), equal_rmse_stations=int(np.sum(each == 0)),
        higher_rmse_stations=int(np.sum(each > 0)),
        jointly_exact_stations=int(np.sum(np.isneginf(logs[:, c]) & np.isneginf(logs[:, r]))))
    if len(station_ids) > 1 and not bool(missing):
        index = int(np.argmin(each))
        _, reduced, no_support, mixed_reduced = pair_log_ratios(np.delete(logs[:, c], index), np.delete(logs[:, r], index))
        result["remove_most_favourable_station"] = dict(removed_site_index=int(station_ids[index]),
            criterion="minimum paired log RMSE ratio; ties use ascending site index; descriptive only",
            **ratio_record(reduced, "both_zero_and_infinite_station_ratios" if bool(mixed_reduced) else None))
    else:
        result["remove_most_favourable_station"] = None
    return result


def moving_block_counts(calendar_size, block_days, replicates=2000, seed=1709):
    """Circular moving blocks of four/eight fixed weekly origins, common to all sites."""
    if block_days not in (28, 56) or calendar_size < block_days // 7 or replicates < 1:
        raise ValueError("Invalid weekly block design")
    width = block_days // 7
    rng = np.random.default_rng(seed)
    starts = rng.integers(calendar_size, size=(replicates, math.ceil(calendar_size / width)))
    indices = ((starts[..., None] + np.arange(width)) % calendar_size).reshape(replicates, -1)[:, :calendar_size]
    counts = np.zeros((replicates, calendar_size), dtype=np.int32)
    for i, sample in enumerate(indices):
        counts[i] = np.bincount(sample, minlength=calendar_size)
    if not np.all(counts.sum(axis=1) == calendar_size):
        raise AssertionError("The temporal bootstrap changed its sample length")
    return counts, starts


def bootstrap_station_logs(y, predictions, sites, positions, counts, check=lambda: None):
    """Recompute RMSE with one multiplicity per origin for every basin and model."""
    y = np.asarray(y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    sites, positions, counts = np.asarray(sites), np.asarray(positions), np.asarray(counts)
    if y.ndim != 1 or sites.shape != y.shape or positions.shape != y.shape or predictions.shape[0] != len(y):
        raise ValueError("Bootstrap panel shape mismatch")
    if counts.ndim != 2 or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
        raise ValueError("Temporal multiplicities must be nonnegative integers")
    if not np.issubdtype(positions.dtype, np.integer) or positions.min() < 0 or positions.max() >= counts.shape[1]:
        raise ValueError("Calendar positions are outside the frozen axis")
    if not np.isfinite(y).all() or not np.isfinite(predictions).all():
        raise ValueError("Bootstrap may not drop nonfinite rows")
    identities, local = np.unique(sites, return_inverse=True)
    n_sites, n_models, n_time = len(identities), predictions.shape[1], counts.shape[1]
    flat = positions * n_sites + local
    if np.unique(flat).size != len(flat):
        raise ValueError("Duplicate forecast origin and site rows")
    presence = np.bincount(flat, minlength=n_time*n_sites).reshape(n_time, n_sites)
    errors = predictions - y[:, None]
    if not np.isfinite(errors).all():
        raise FloatingPointError("Nonfinite bootstrap residual")
    scales = np.zeros((n_sites, n_models))
    for s in range(n_sites):
        scales[s] = np.max(np.abs(errors[local == s]), axis=0)
    normalized = np.divide(errors, scales[local], out=np.zeros_like(errors), where=scales[local] != 0)
    squared = normalized**2
    if np.any((normalized != 0) & (squared == 0)):
        raise FloatingPointError("Residual dynamic range underflow must not masquerade as an exact zero")
    ss = np.empty((n_time, n_sites, n_models))
    for m in range(n_models):
        ss[:, :, m] = np.bincount(flat, weights=squared[:, m], minlength=n_time*n_sites).reshape(n_time, n_sites)
    result = np.empty((len(counts), n_sites, n_models))
    support = np.empty((len(counts), n_sites), dtype=np.int32)
    with np.errstate(divide="ignore"):
        log_scales = np.log(scales)
    for start in range(0, len(counts), 128):
        check()
        stop = min(start+128, len(counts))
        weights = counts[start:stop].astype(float)
        n = weights @ presence
        total = (weights @ ss.reshape(n_time, -1)).reshape(stop-start, n_sites, n_models)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = log_scales + .5 * (np.log(total) - np.log(n[:, :, None]))
        value = np.where((scales == 0)[None, :, :] & (n[:, :, None] > 0), -np.inf, value)
        value = np.where(n[:, :, None] == 0, np.nan, value)
        result[start:stop] = value
        support[start:stop] = n.astype(np.int32)
    return result, support, identities


def interval_report(log_ratios):
    values = np.asarray(log_ratios, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("A bootstrap interval needs a nonempty vector")
    missing = int(np.isnan(values).sum())
    common = dict(replicates=len(values), undefined_replicates=missing,
        zero_ratio_replicates=int(np.isneginf(values).sum()),
        infinite_ratio_replicates=int(np.isposinf(values).sum()),
        quantile_rule="left inverse of empirical CDF at 0.025 and 0.975; no interpolation",
        interpretation="development description; not independent confirmation")
    if missing:
        return dict(**common, status="unavailable", reason="undefined replicates retained, not dropped or redrawn", interval=None)
    ordered = np.sort(values)
    endpoints = [ordered[max(0, math.ceil(p * len(ordered))-1)] for p in (.025, .975)]
    return dict(**common, status="available", interval=dict(
        log_ratio=[number(v) for v in endpoints],
        geometric_ratio=[ratio_record(v)["geometric_rmse_ratio"] for v in endpoints],
        improvement_percent=[ratio_record(v)["improvement_percent"] for v in endpoints[::-1]]))


def validate_publications(history, frozen, prediction_names):
    """Fail closed on identity/support changes before reading labels for scoring."""
    for key in ("issue", "target_date", "site_index", "sites", "mask_evaluation"):
        np.testing.assert_array_equal(history[key], frozen[key])
    keep = history["mask_evaluation"]
    if keep.dtype != np.bool_ or keep.shape != (len(history["issue"]), 2):
        raise ValueError("Invalid fixed evaluation mask")
    if not prediction_names or len(set(prediction_names)) != len(prediction_names):
        raise ValueError("Missing or duplicate frozen prediction names")
    required = {"issue", "target_date", "site_index", "sites", "mask_evaluation", *prediction_names}
    if set(frozen) != required:
        raise ValueError("Unexpected or missing frozen prediction columns")
    for name in prediction_names:
        value = frozen[name]
        if value.shape != keep.shape or not np.isfinite(value[keep]).all() or np.any(value[keep] < 0):
            raise ValueError("Invalid publication on the common support: " + name)
        if not np.isnan(value[~keep]).all():
            raise ValueError("Refit predictions exist outside the declared evaluation support")
