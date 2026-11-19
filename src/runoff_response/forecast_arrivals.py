"""Forecast inputs, observed targets, and scoring support are separate contracts.

This module reuses frozen feature arithmetic without consulting future targets
to decide whether a forecast can be issued. It fits no model or preprocessing.
"""
import numpy as np

from .raw_inputs import forecast_features, standardize


def issue_grid(panel, weather_dates, weather, *, issue_start, issue_stop,
               context_length=128):
    """Build a calendar and per-head input masks, without reading future Q."""
    dates = np.asarray(panel["dates"], dtype="datetime64[D]")
    origins = np.asarray(weather_dates, dtype="datetime64[D]")
    rain = np.asarray(weather)
    start, stop = np.datetime64(issue_start, "D"), np.datetime64(issue_stop, "D")
    if (dates.ndim != 1 or not len(dates) or np.isnat(dates).any()
            or np.any(np.diff(dates) != np.timedelta64(1, "D"))):
        raise ValueError("Consecutive finite observed calendar required")
    if (origins.ndim != 1 or not len(origins) or np.isnat(origins).any()
            or np.any(np.diff(origins) <= np.timedelta64(0, "D"))):
        raise ValueError("Unique increasing forecast origins required")
    if (np.isnat(start) or np.isnat(stop) or start >= stop
            or isinstance(context_length, bool) or context_length < 30):
        raise ValueError("Valid issue interval and history length required")
    if rain.ndim != 2 or rain.shape[0] != len(origins) or rain.shape[1] < 10:
        raise ValueError("Ten aligned weather positions required")
    selected = (origins + np.timedelta64(1, "D") >= start) & (origins + np.timedelta64(1, "D") < stop)
    origin = origins[selected]
    issue = origin + np.timedelta64(1, "D")
    if not np.array_equal(issue, np.arange(start, stop)):
        raise ValueError("Weather metadata must cover every requested issue date")
    context = np.searchsorted(dates, issue - np.timedelta64(2, "D"))
    if (context.min() < context_length - 1 or context.max() >= len(dates)
            or not np.array_equal(dates[context], issue - np.timedelta64(2, "D"))):
        raise ValueError("Requested historical context is unavailable")
    precipitation = rain[selected, :10].astype(np.float64)
    if (precipitation[np.isfinite(precipitation)] < 0).any():
        raise ValueError("Negative forecast precipitation")
    anchor = np.asarray(panel["Q"])[context]
    anchor_valid = np.isfinite(anchor) & (anchor >= 0)
    weather_valid = np.stack([np.isfinite(precipitation[:, :h]).all(axis=1) for h in (4, 10)], axis=1)
    return dict(issue=issue, forecast_origin=origin, context=context.astype(np.int32),
        anchor=anchor, anchor_valid=anchor_valid, weather_valid=weather_valid,
        input_available=anchor_valid[:, None] & weather_valid,
        precipitation=precipitation,
        target_date=issue[:, None] + np.array([1, 7], dtype="timedelta64[D]"))


def attach_observations(grid, panel, *, observation_stop):
    """Attach targets for retrospective release; never alter issuance masks."""
    dates = np.asarray(panel["dates"], dtype="datetime64[D]")
    target = grid["target_date"]
    positions = np.searchsorted(dates, target)
    stop = np.datetime64(observation_stop, "D")
    inside = (positions < len(dates)) & (target < stop)
    if np.isnat(stop):
        raise ValueError("Finite observation cutoff required")
    y = np.full(target.shape, np.nan, dtype=np.float64)
    if inside.any():
        if not np.array_equal(dates[positions[inside]], target[inside]):
            raise ValueError("Target/calendar misalignment")
        y[inside] = np.asarray(panel["Q"])[positions[inside]]
    valid = np.isfinite(y) & (y >= 0)
    y[~valid] = np.nan
    return dict(y=y, observation_valid=valid,
                maturity=target + np.timedelta64(2, "D"))


def frozen_grid_inputs(panel, grid, *, site_index, topography, original_scale,
                       q90, scalers, base_metadata, baselines):
    """Finite model storage on rows where at least one head can be issued.

An unavailable head has inert finite storage after frozen imputation, but its
output must be masked and must never contribute feedback. No target is used.
"""
    take = np.flatnonzero(grid["input_available"].any(axis=1))
    if not len(take):
        raise ValueError("No issuable forecast for this station")
    context = grid["context"][take]
    if context.max() + 9 >= len(panel["dates"]):
        raise ValueError("Extend only the target date calendar before constructing features")
    rain, anchor = grid["precipitation"][take], grid["anchor"][take]
    features = [forecast_features(panel, h, context, rain[:, :h + 1]) for h in (3, 9)]
    np.testing.assert_array_equal(features[0][:, :35], features[1][:, :35])
    n = len(take)
    original_scale = np.asarray(original_scale, dtype=np.float64)
    static = [float(topography["gauge_lat"]), float(topography["gauge_lon"]),
              *[float(np.log1p(float(topography[k]))) for k in ("elev_mean", "slope_mean", "area_gages2")],
              *np.log1p(original_scale)]
    hist = features[0][:, :35]
    state = np.column_stack((hist, np.isfinite(hist).astype(float), np.tile(static, (n, 1))))
    base = np.empty((n, 2), dtype=np.float64)
    for j, cp in enumerate(baselines):
        if cp["year"] != 2004 or np.datetime64(cp["last_target"]) + np.timedelta64(2, "D") > grid["issue"].min():
            raise ValueError("The historical checkpoint must precede issuance")
        delta = 0. if cp["model"] is None else cp["scale"] * cp["model"].predict(features[j][:, :39])
        base[:, j] = np.maximum(anchor + delta, 0.)
    scale = np.tile(np.maximum(original_scale, base_metadata["loss_scale_floor"]), (n, 1))
    base_state = np.stack((base / scale, (base - anchor[:, None]) / scale, np.log1p(base)), axis=2)
    ds = {key: grid[key][take].copy() for key in ("issue", "forecast_origin", "context", "target_date",
                                                 "anchor", "input_available", "weather_valid")}
    ds.update(site_index=np.full(n, site_index, np.int16), original_scale=np.tile(original_scale, (n, 1)),
        scale=scale, q90=np.tile(q90, (n, 1)), base=base, base_year=np.full(n, 2004, np.int16),
        base_state=standardize(base_state, dict(mean=base_metadata["base_state_mean"],
                                               std=base_metadata["base_state_std"])))
    raw = dict(state=state, season=np.stack([v[:, 35:39] for v in features], axis=1),
        summary=np.stack([v[:, 39:45] for v in features], axis=1), path1=features[0][:, 39:], path7=features[1][:, 39:])
    ds.update({key: standardize(value, scalers[key]) for key, value in raw.items()})
    return ds, take


def issuance_masks(ds, common_rows, *, old_start, old_stop):
    """Nested supports; the common mask is for legacy diagnostics only."""
    n = len(ds["issue"])
    if (common_rows.ndim != 1 or not np.issubdtype(common_rows.dtype, np.integer)
            or len(np.unique(common_rows)) != len(common_rows) or (common_rows < 0).any()
            or (common_rows >= n).any()):
        raise ValueError("Unique mapped common rows required")
    common = np.zeros((n, 2), dtype=bool)
    common[common_rows] = True
    interval = (ds["issue"] >= np.datetime64(old_start)) & (ds["issue"] < np.datetime64(old_stop))
    shared_weather = np.repeat(ds["input_available"][:, 1, None], 2, axis=1)
    masks = dict(A=common, A_daily=common.copy(), B=shared_weather & interval[:, None],
                 C=ds["input_available"] & interval[:, None], D=ds["input_available"].copy())
    if any((masks[left] & ~masks[right]).any() for left, right in (("A", "B"), ("B", "C"), ("C", "D"))):
        raise ValueError("Legacy support is not nested in independently available inputs")
    return masks
