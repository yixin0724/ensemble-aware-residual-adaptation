"""Fit the original preprocessing from declared, chronologically paired inputs.

Feature scalers use every fourth training issue. Q scales/Q90 use all paired
training targets. Sequence scalers use the union of the original 64-day
windows, even when a later response model consumes 128 days. This is a recipe
reconstruction; it does not change preprocessing of the ongoing experiment.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PreprocessingRecipe:
    issue_start: str = "2000-01-02"
    target_stop: str = "2004-01-01"
    training_stride: int = 4
    sequence_days: int = 64
    delay_days: int = 2
    horizons: tuple = (3, 9)

    def __post_init__(self):
        start, stop = np.datetime64(self.issue_start, "D"), np.datetime64(self.target_stop, "D")
        if np.isnat(start) or np.isnat(stop) or start >= stop:
            raise ValueError("Invalid preprocessing training interval")
        numbers = (self.training_stride, self.sequence_days, self.delay_days, *self.horizons)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in numbers):
            raise ValueError("Preprocessing window, stride, delay and offsets must be positive integers")
        if tuple(self.horizons) != (3, 9) or self.delay_days != 2:
            raise ValueError("This reconstruction implements the declared h=3/9 and two-day delay recipe")


def fit_stats(values):
    values = np.asarray(values)
    if not len(values):
        raise ValueError("No training rows for preprocessing")
    mean, std = np.nanmean(values, axis=0), np.nanstd(values, axis=0)
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise ValueError("A preprocessing feature has no finite training support")
    std[std < 1e-6] = 1.
    return dict(mean=mean.tolist(), std=std.tolist())


def paired_training_raw(panel, pair, topography, *, site_index, recipe=PreprocessingRecipe()):
    """Prepare only training values needed for the original scalers.

    `panel` contains dates/Q/P/T for one basin; `pair` contains the fixed-origin
    h=3 and h=9 feature cases. Site indices follow the declared basin order.
    Target calendar filtering precedes target/feature numerical indexing.
    """
    dates = np.asarray(panel["dates"], dtype="datetime64[D]")
    if dates.ndim != 1 or np.isnat(dates).any() or np.any(np.diff(dates) != np.timedelta64(1, "D")):
        raise ValueError("Expected a consecutive daily panel calendar")
    if len(pair) != 2:
        raise ValueError("Expected h=3 and h=9 cases")
    for case in pair:
        if len(np.unique(case["issue"])) != len(case["issue"]):
            raise ValueError("Duplicate issue dates in a forecast case")
    issue, first, second = np.intersect1d(pair[0]["issue"], pair[1]["issue"], return_indices=True)
    targets = np.column_stack((pair[0]["target_date"][first], pair[1]["target_date"][second]))
    keep = (issue >= np.datetime64(recipe.issue_start)) & (targets[:, 1] < np.datetime64(recipe.target_stop))
    issue, targets, first, second = issue[keep], targets[keep], first[keep], second[keep]
    if not len(issue) or not np.array_equal(targets, issue[:, None] + np.array([1, 7]).astype("timedelta64[D]")):
        raise ValueError("No valid paired training interval or invalid target dates")
    context = pair[0]["context"][first]
    if (not np.array_equal(context, pair[1]["context"][second])
            or not np.array_equal(dates[context] + np.timedelta64(2, "D"), issue)
            or context.min() < recipe.sequence_days - 1):
        raise ValueError("Inconsistent or too short historical context")
    anchor = pair[0]["anchor"][first]
    if (not np.array_equal(anchor, pair[1]["anchor"][second])
            or not np.array_equal(anchor, panel["Q"][context])):
        raise ValueError("The paired cases do not share their observed Q anchor")
    x = [case["x"][ix] for case, ix in zip(pair, (first, second))]
    rain = [case["precipitation"][ix] for case, ix in zip(pair, (first, second))]
    if (x[0].shape != (len(issue), 53) or x[1].shape != (len(issue), 65)
            or not np.array_equal(x[0][:, :35], x[1][:, :35], equal_nan=True)
            or not np.array_equal(rain[0], rain[1][:, :4])):
        raise ValueError("Forecast cases do not share the declared history and origin prefix")
    y = np.column_stack([case["target"][ix] for case, ix in zip(pair, (first, second))])
    if (not np.isfinite(y).all() or not np.array_equal(y, panel["Q"][context[:, None] + np.array([3, 9])])):
        raise ValueError("Training targets differ from the declared panel")
    scale = np.maximum(np.std(y, axis=0), 1e-6)
    q90 = np.quantile(y, .9, axis=0)
    sampled = (issue - np.datetime64(recipe.issue_start)).astype(int) % recipe.training_stride == 0
    if not sampled.any():
        raise ValueError("No issues selected by the declared training stride")
    covered = np.unique((context[sampled, None] + np.arange(1 - recipe.sequence_days, 1)).ravel())
    if dates[covered].max() >= np.datetime64(recipe.target_stop):
        raise ValueError("Sequence preprocessing crosses its training stop")
    sequence = np.column_stack((np.log1p(panel["Q"][covered]), np.log1p(panel["P"][covered]), panel["T"][covered] / 10.))
    static = [float(topography["gauge_lat"]), float(topography["gauge_lon"]),
              *[float(np.log1p(float(topography[key]))) for key in ("elev_mean", "slope_mean", "area_gages2")],
              *np.log1p(scale)]
    hist = x[0][sampled, :35]
    n = int(sampled.sum())
    raw = dict(state=np.column_stack((hist, np.isfinite(hist).astype(float), np.tile(static, (n, 1)))),
               season=np.stack([v[sampled, 35:39] for v in x], axis=1),
               summary=np.stack([v[sampled, 39:45] for v in x], axis=1),
               path1=x[0][sampled, 39:], path7=x[1][sampled, 39:])
    statistics = dict(site_index=site_index, full_training_rows=len(issue), sampled_training_rows=n,
                      q_scale=scale.tolist(), q90=q90.tolist(), covered_dates=len(covered),
                      first_covered_date=str(dates[covered].min()), last_covered_date=str(dates[covered].max()),
                      first_issue=str(issue.min()), last_target=str(targets.max()))
    return dict(raw=raw, sequence=sequence, statistics=statistics, covered_context=covered,
                sampled_issue=issue[sampled], sampled_context=context[sampled])


def fit_preprocessing(prepared_sites):
    """Fit common scalers in the caller's fixed basin order, without file I/O."""
    if not prepared_sites:
        raise ValueError("No basins supplied for preprocessing")
    indices = [site["statistics"]["site_index"] for site in prepared_sites]
    if indices != list(range(len(prepared_sites))):
        raise ValueError("Prepared basins must follow consecutive declared site indices")
    sequence = np.concatenate([site["sequence"] for site in prepared_sites], axis=0)
    stats = dict(sequence=fit_stats(sequence))
    for key in ("state", "season", "summary", "path1", "path7"):
        values = np.concatenate([site["raw"][key] for site in prepared_sites], axis=0)
        stats[key] = fit_stats(values)
    return stats


def fit_response_preprocessing(sampled_train, *, recipe=PreprocessingRecipe()):
    """Recover the response-scale floor and B-derived state scaler.

    `sampled_train` must contain the original fourth-day training rows, raw B,
    anchors and original per-basin target standard deviations. Nothing here
    refits B or uses its separately fitted residual normalization scale.
    """
    issue, targets = sampled_train["issue"], sampled_train["target_date"]
    if (not len(issue) or np.any(issue < np.datetime64(recipe.issue_start))
            or np.any(targets >= np.datetime64(recipe.target_stop))
            or np.any((issue - np.datetime64(recipe.issue_start)).astype(int) % recipe.training_stride != 0)):
        raise ValueError("Response preprocessing requires the declared sampled training interval")
    if not np.array_equal(targets, issue[:, None] + np.array([1, 7]).astype("timedelta64[D]")):
        raise ValueError("Response preprocessing target dates disagree with the declared horizons")
    site = sampled_train["site_index"]
    unique, first = np.unique(site, return_index=True)
    if not np.array_equal(unique, np.arange(len(unique))):
        raise ValueError("Incomplete or nonconsecutive site indices")
    scales = sampled_train["original_scale"]
    original = scales[first]
    if not np.array_equal(scales, original[site]) or not np.isfinite(original).all() or np.any(original <= 0):
        raise ValueError("Invalid original per-basin target scales")
    base, anchor = sampled_train["base"], sampled_train["anchor"]
    if base.shape != scales.shape or base.shape != (len(issue), 2) or not np.isfinite(base).all() or np.any(base < 0):
        raise ValueError("Invalid nonnegative historical predictions")
    if anchor.shape != (len(issue),) or not np.isfinite(anchor).all():
        raise ValueError("Invalid observed Q anchors")
    floor = float(.1 * np.median(original))
    scale = np.maximum(scales, floor)
    raw = np.stack((base / scale, (base - anchor[:, None]) / scale, np.log1p(base)), axis=2)
    stats = fit_stats(raw)
    return dict(original_scales=original.tolist(), loss_scale_floor=floor,
                base_state_mean=stats["mean"], base_state_std=stats["std"])
