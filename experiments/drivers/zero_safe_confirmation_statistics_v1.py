"""Fixed-history-scale basin means, including legitimate zero forecast errors.

The unchanged slice definitions come from the original confirmation analysis.
Primary differences and intervals use NMSE, not a log ratio or standard NSE.
"""
from collections import defaultdict

import numpy as np

from runoff_response.clustered_statistics import block_counts
from stable_confirmation_statistics_v1 import PERIODS, score_predictions as original_scores


def basin_scales(ds, basin_count):
    sites, scale = np.asarray(ds["site_index"]), np.asarray(ds["scale"])
    if (scale.shape != ds["y"].shape or scale.shape[1] != 2
            or sites.shape != (len(scale),) or sites.dtype.kind not in "iu"
            or not np.array_equal(np.unique(sites), np.arange(basin_count))
            or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Complete basin identities and positive historical scales required")
    result = np.empty((basin_count, 2))
    for b in range(basin_count):
        values = scale[sites == b]
        if not np.all(values == values[0]):
            raise ValueError("Historical scale varies within a basin/lead")
        result[b] = values[0]
    return result


def score_predictions(ds, predictions, sites, valid, guard=None):
    scales = basin_scales(ds, len(sites))
    rows, exclusions, lookup = original_scores(ds, predictions, sites, valid, guard)
    for row in rows:
        s = float(scales[row["site_index"], (1, 7).index(row["lead"])])
        row.update(historical_scale=s, mse=row["rmse"]**2,
                   nmse=(row["rmse"] / s)**2)
    return rows, exclusions, lookup


def geometric(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Geometric supplement requires finite nonnegative values")
    return 0. if (values == 0).any() else float(np.exp(np.log(values).mean()))


def improvement(first, reference):
    return 100. * (1. - first / reference) if reference > 0 else None


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["lead"], row["period"]].append(row)
    result = []
    for (model, lead, period), values in groups.items():
        mse = np.array([r["mse"] for r in values])
        nmse = np.array([r["nmse"] for r in values])
        ns = np.array([r["n"] for r in values])
        nse = np.array([r["nse"] for r in values if r["nse"] is not None])
        result.append(dict(model=model, lead=lead, period=period, basins=len(values),
            targets=int(ns.sum()), macro_nmse=float(nmse.mean()),
            mean_basin_normalized_rmse=float(np.sqrt(nmse).mean()),
            geometric_rmse=geometric(np.sqrt(mse)), zero_error_basins=int((mse == 0).sum()),
            geometric_rmse_role="supplementary; any zero basin makes this zero",
            mean_basin_rmse=float(np.sqrt(mse).mean()), macro_mse=float(mse.mean()),
            sample_weighted_mse=float(mse @ ns / ns.sum()),
            mean_basin_mae=float(np.mean([r["mae"] for r in values])),
            mean_basin_bias=float(np.mean([r["bias"] for r in values])),
            mean_nse=float(nse.mean()) if len(nse) else None,
            median_nse=float(np.median(nse)) if len(nse) else None,
            negative_nse_basins=int((nse < 0).sum()), defined_nse_basins=len(nse),
            undefined_nse_basins=len(values)-len(nse)))
    return result


def compare(first, reference, lookup, sites, period, lead):
    paired = []
    for site in sites:
        a, b = (lookup.get((site, lead, period, name)) for name in (first, reference))
        if a is None and b is None:
            continue
        if a is None or b is None or a["n"] != b["n"] or a["historical_scale"] != b["historical_scale"]:
            raise ValueError("Comparison support or historical scale differs")
        paired.append((site, a, b))
    if not paired:
        return dict(numerator=first, denominator=reference, lead=lead, period=period,
                    basins=0, macro_nmse_difference=None)
    a, b = (np.array([r[k]["nmse"] for r in paired]) for k in (1, 2))
    delta = a-b
    tied = np.isclose(a, b, rtol=1e-10, atol=1e-12)
    ga, gb = (geometric([r[k]["rmse"] for r in paired]) for k in (1, 2))
    omitted = (delta.sum()-delta) / (len(delta)-1) if len(delta)>1 else None
    return dict(numerator=first, denominator=reference, lead=lead, period=period,
        basins=len(paired), targets=sum(r[1]["n"] for r in paired),
        macro_nmse_difference=float(delta.mean()),
        macro_nmse_improvement_percent=improvement(float(a.mean()), float(b.mean())),
        wins=int(((a < b) & ~tied).sum()), ties=int(tied.sum()), losses=int(((a > b) & ~tied).sum()),
        tie_rule="NMSE np.isclose, rtol=1e-10 and atol=1e-12",
        zero_reference_error_sites=[r[0] for r, val in zip(paired, b) if val == 0],
        worst_basin_nmse_difference=float(delta.max()), worst_site=paired[int(delta.argmax())][0],
        worst_leave_one_out_nmse_difference=float(omitted.max()) if omitted is not None else None,
        leave_one_out_omitted_site=paired[int(omitted.argmax())][0] if omitted is not None else None,
        geometric_rmse_ratio=ga / gb if gb > 0 else None,
        geometric_rmse_improvement_percent=improvement(ga, gb),
        geometric_ratio_status="defined" if gb > 0 else "undefined_zero_aggregate_reference",
        all_supported_basins_retained=True)


def bootstrap(ds, predictions, pairs, hucs, valid, *, replicates=2000, seed=20261111,
              block_days=90, coverage=.95, main_comparisons=6, guard=None):
    """Shared HUC/time draws; average each sampled basin's own NMSE first."""
    if (valid.dtype != bool or valid.shape != ds["y"].shape or valid.shape[1] != 2
            or replicates < 2 or block_days < 1 or not 0 < coverage < 1
            or main_comparisons < 2*len(pairs) or not pairs
            or len(set(map(tuple, pairs))) != len(pairs)):
        raise ValueError("Invalid fixed bootstrap settings")
    scales = basin_scales(ds, len(hucs))
    sites, dates = np.asarray(ds["site_index"]), np.asarray(ds["target_date"])
    if (not valid.any() or dates.dtype != np.dtype("datetime64[D]") or np.isnat(dates).any()
            or not np.array_equal(dates, ds["issue"][:, None]+np.array([1, 7], dtype="timedelta64[D]"))
            or not np.isfinite(ds["y"][valid]).all() or (ds["y"][valid] < 0).any()):
        raise ValueError("Invalid observation calendar or target")
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    for name in names:
        p = predictions[name]
        if p.shape != valid.shape or not np.isfinite(p[valid]).all() or (p[valid] < 0).any():
            raise ValueError("Invalid complete comparison forecast")
    day0 = dates[valid].min()
    days = int((dates[valid].max()-day0) / np.timedelta64(1, "D"))+1
    if block_days > days:
        raise ValueError("Block exceeds observed calendar")
    cube = np.zeros((len(names), len(hucs), 2, days))
    counts = np.zeros((len(hucs), 2, days))
    for j in (0, 1):
        take = valid[:, j]
        b, index = sites[take], (dates[take, j]-day0).astype(int)
        if len(set(zip(b.tolist(), index.tolist()))) != int(take.sum()):
            raise ValueError("Duplicate scored target day")
        counts[b, j, index] = 1.
        for i, name in enumerate(names):
            cube[i, b, j, index] = ((predictions[name][take, j]-ds["y"][take, j]) / scales[b, j])**2
    if (counts.sum(axis=2) < 20).any():
        raise ValueError("Every declared basin/lead must meet primary support; do not drop one")
    groups = sorted(set(hucs))
    if len(groups) < 2:
        raise ValueError("At least two HUC groups required")
    hi = np.array([groups.index(h) for h in hucs])
    rng = np.random.default_rng(seed)
    samples = np.empty((replicates, len(pairs), 2))
    missing = 0
    for start in range(0, replicates, 32):
        stop = min(start+32, replicates)
        times, spatial = [], []
        for _ in range(start, stop):
            group = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
            spatial.append(group[hi])
            times.append(block_counts(rng, days, block_days))
        times, spatial = np.asarray(times, float), np.asarray(spatial, float)
        total = (cube.reshape(-1, days) @ times.T).reshape(len(names), len(hucs), 2, stop-start)
        support = (counts.reshape(-1, days) @ times.T).reshape(len(hucs), 2, stop-start)
        means = np.divide(total, support[None], out=np.zeros_like(total), where=support[None] > 0)
        for k, (first, second) in enumerate(pairs):
            for j in (0, 1):
                weights = spatial * (support[:, j].T > 0)
                if (weights.sum(axis=1) == 0).any():
                    raise ValueError("Empty resampled comparison support")
                delta = (means[names.index(first), :, j]-means[names.index(second), :, j]).T
                samples[start:stop, k, j] = (delta*weights).sum(axis=1) / weights.sum(axis=1)
        missing += int(np.any(support <= 0, axis=(0, 1)).sum())
        if guard is not None:
            guard.check()
    if not np.isfinite(samples).all():
        raise ValueError("Nonfinite NMSE difference")
    alpha, rows = 1-coverage, []
    for k, (first, second) in enumerate(pairs):
        for j, lead in enumerate((1, 7)):
            values = samples[:, k, j]
            rows.append(dict(numerator=first, denominator=second, lead=lead,
                quantity="macro_nmse_difference",
                pointwise_interval=np.quantile(values, [alpha/2, 1-alpha/2]).tolist(),
                bonferroni_interval=np.quantile(values, [alpha/(2*main_comparisons), 1-alpha/(2*main_comparisons)]).tolist(),
                fraction_less_than_zero=float((values < 0).mean()),
                bootstrap_median=float(np.median(values))))
    return samples, dict(seed=seed, replicates=replicates, block_days=block_days, coverage=coverage,
        target_day_start=str(day0), target_days=days, huc_count=len(groups),
        simultaneous_comparisons=main_comparisons, active_by_lead=[len(hucs), len(hucs)],
        quantity="macro_nmse_difference", replicates_with_missing_time_support=missing,
        conditional_on_issued_forecasts=True, retraining_or_resimulation=False,
        scheme="whole HUC multiplicities and common circular target-day blocks; per-basin sampled target counts",
        missing_sample_rule="A basin with no drawn valid target is undefined for that draw/lead; count affected draws explicitly",
        intervals=rows)
