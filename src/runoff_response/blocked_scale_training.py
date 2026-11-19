"""Offline auxiliary-target exclusion by calendar block.

Only direct auxiliary fitting rows are excluded. The caller explicitly retains
its legal outer-training B, normalizers, and station statistics; this module
does not assert full statistical independence or forward-in-time training.
"""
import numpy as np


def temporal_fold(ds, year, *, context_length=128, observation_lag=2):
    issue = np.asarray(ds["issue"])
    targets = np.asarray(ds["target_date"])
    sites = np.asarray(ds["site_index"])
    if issue.ndim != 1 or targets.shape != (len(issue), 2) or sites.shape != issue.shape:
        raise ValueError("Expected aligned issue, two targets, and basin index")
    if issue.dtype.kind != "M" or targets.dtype.kind != "M" or np.isnat(issue).any() or np.isnat(targets).any():
        raise ValueError("Finite calendar dates are required")
    issue, targets = issue.astype("datetime64[D]"), targets.astype("datetime64[D]")
    if not np.array_equal(targets, issue[:, None]+np.array([1, 7]).astype("timedelta64[D]")):
        raise ValueError("Targets must retain the declared D+1 and D+7 contract")
    if context_length < 1 or observation_lag < 1 or len(issue) == 0:
        raise ValueError("Invalid observation envelope")
    years = issue.astype("datetime64[Y]").astype(int)+1970
    query = np.flatnonzero(years == year)
    if not len(query):
        raise ValueError("Calendar block has no declared observations")
    earliest = issue-np.timedelta64(context_length+observation_lag-1, "D")
    latest = targets.max(axis=1)
    lower, upper = earliest[query].min(), latest[query].max()
    fitting = np.flatnonzero((latest < lower) | (earliest > upper))
    if not len(fitting) or np.intersect1d(fitting, query).size:
        raise ValueError("No disjoint fitting rows or a query row reached fitting")
    unique = np.unique(sites)
    if not np.array_equal(unique, np.arange(len(unique))):
        raise ValueError("Consecutive declared basin indices are required")
    fit_counts = np.bincount(sites[fitting].astype(int), minlength=len(unique))
    query_counts = np.bincount(sites[query].astype(int), minlength=len(unique))
    if (fit_counts == 0).any() or (query_counts == 0).any():
        raise ValueError("Every declared basin requires fitting and query support")
    return dict(fitting_indices=fitting, query_indices=query), dict(
        year=int(year), context_length=int(context_length), observation_lag=int(observation_lag),
        query_envelope_start=str(lower), query_envelope_end=str(upper),
        fitting_rows=len(fitting), query_rows=len(query),
        unused_rows=len(issue)-len(fitting)-len(query),
        fitting_basin_counts=fit_counts.tolist(), query_basin_counts=query_counts.tolist(),
        any_fitting_after_query=bool((issue[fitting] > issue[query].max()).any()),
        earliest_fitting_issue=str(issue[fitting].min()), latest_fitting_target=str(targets[fitting].max()),
        scope="offline auxiliary direct-target exclusion; outer statistics and B remain fixed")


def scale_cache(ds, raw_amplitude, station_amplitude):
    raw = np.asarray(raw_amplitude, dtype=np.float64)
    station = np.asarray(station_amplitude, dtype=np.float64)
    sites = np.asarray(ds["site_index"])
    if raw.shape != (len(sites), 2) or station.ndim != 2 or station.shape[1] != 2:
        raise ValueError("Incorrect conditional or station amplitude shape")
    if sites.dtype.kind not in "iu" or (sites < 0).any() or (sites >= len(station)).any():
        raise ValueError("Invalid basin identity")
    if not np.isfinite(raw).all() or not np.isfinite(station).all() or (raw <= 0).any() or (station <= 0).any():
        raise ValueError("Finite positive amplitudes are required")
    per_row = station[sites]
    info = np.stack((.5*(per_row+raw), per_row), axis=-1).astype(np.float32)
    if not np.isfinite(info).all() or (info <= 0).any():
        raise ValueError("Invalid model-precision scale input")
    return dict(scale_info=info, raw_amplitude=raw, station_amplitude=station,
                issue=ds["issue"], site_index=sites, target_date=ds["target_date"])
