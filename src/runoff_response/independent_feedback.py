"""Daily nonlinear feedback and issued-point calibration with per-head masks.

The regional model and all scale estimators are frozen. Compared with the
legacy paired stream, only the explicit publication/release support and event
calendar are generalized; the point loss, optimizer and replay rule are reused.
"""
import hashlib
import math

import numpy as np
import torch

from .basin_readout_v2 import IndependentAdamW
from .nonlinear_readout import NonlinearBasinDelta
from .occurrence_adaptation import AdaptationSpec, ridge_multiplier
from .online_readout import point
from .scaled_nonlinear_readout import (ScaledNonlinearSpec, decode_Q,
                                        loss_elements, validate)


def validate_calendar(ds, issued_mask, event_days):
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    target = np.asarray(ds["target_date"], dtype="datetime64[D]")
    mask = np.asarray(issued_mask)
    days = np.asarray(event_days, dtype="datetime64[D]")
    n = len(issue)
    if mask.dtype != bool or mask.shape != (n, 2):
        raise ValueError("Explicit boolean per-head publication mask required")
    if not np.array_equal(target, issue[:, None] + np.array([1, 7], dtype="timedelta64[D]")):
        raise ValueError("Expected D+1 and D+7 target dates")
    if (days.ndim != 1 or not len(days) or np.isnat(days).any()
            or np.any(np.diff(days) <= np.timedelta64(0, "D"))):
        raise ValueError("Finite unique increasing event calendar required")
    if not mask.any() or not np.isin(issue[mask.any(axis=1)], days).all():
        raise ValueError("Every published row needs its event date")
    available = np.asarray(ds["input_available"])
    valid = np.asarray(ds["observation_valid"])
    y = np.asarray(ds["y"])
    if any(a.shape != (n, 2) or a.dtype != bool for a in (available, valid)):
        raise ValueError("Explicit boolean input and observation availability required")
    if (mask & ~available).any() or not np.array_equal(valid, np.isfinite(y) & (y >= 0)):
        raise ValueError("Publication or observation availability contradicts the stored data")
    maturity = target + np.timedelta64(2, "D")
    if "maturity" in ds and not np.array_equal(ds["maturity"], maturity):
        raise ValueError("Observation maturity must be exactly target day plus two")
    release = []
    for j in range(2):
        rows = np.flatnonzero(mask[:, j] & valid[:, j])
        release.append(rows[np.argsort(maturity[rows, j], kind="stable")])
    order = np.argsort(issue, kind="stable")
    return mask, days, maturity, release, order


def stream(ds, cache, family, spec, seed, *, issued_mask, event_days, guard=None):
    """Save forecasts at issuance, and update only on separately mature labels."""
    issue, target, sites, basins, layout = validate(ds, cache, family)
    mask, days, maturity, release_orders, order = validate_calendar(ds, issued_mask, event_days)
    baseline = decode_Q(ds, cache["raw"], cache["threshold"])
    baseline[~mask] = np.nan
    if spec is None:
        return dict(prediction=baseline, identity=True, independent_head_support=True,
                    issued_rows_by_lead=mask.sum(axis=0).tolist())
    if not isinstance(spec, ScaledNonlinearSpec):
        raise TypeError("ScaledNonlinearSpec required")
    if spec.loss.startswith("component") and family not in ("C", "product"):
        raise ValueError("Component objective requires a component head")
    earlier, preactivation, features, logits, threshold = [torch.from_numpy(cache[k])
        for k in ("earlier", "preactivation", "features", "logits", "threshold")]
    models = [NonlinearBasinDelta(basins, earlier.shape[-1], features.shape[-1],
        [cache["output_weights"][f"{j}_{b}"] for b in range(len(layout))]) for j in range(2)]
    optimizers = [IndependentAdamW(m.parameters(), spec.learning_rate, spec.weight_decay) for m in models]
    rngs = [[np.random.default_rng(seed + 31 * j + 673 * s) for s in range(basins)] for j in range(2)]
    pointers, calls, replays = [0, 0], [0, 0], [0, 0]
    clipped, maximum_norm = [0, 0], [0., 0.]
    activity = np.zeros((basins, 2), dtype=int)
    hashes = [hashlib.sha256(), hashlib.sha256()]
    trace, prediction = [], np.full((len(issue), 2), np.nan, dtype=np.float64)
    starts = np.searchsorted(issue[order], days, side="left")
    stops = np.searchsorted(issue[order], days, side="right")

    def forward(j, rows):
        return models[j](earlier[rows, j], preactivation[rows, j], features[rows, j],
                         logits[rows, j], torch.from_numpy(sites[rows]))

    for day, start, stop in zip(days, starts, stops):
        for j in range(2):
            release = release_orders[j]
            end = int(np.searchsorted(maturity[release, j], day, side="right"))
            new = release[pointers[j]:end]
            if len(new):
                lower = int(np.searchsorted(maturity[release, j], day - np.timedelta64(spec.replay_days, "D"), side="left"))
                old = release[lower:pointers[j]]
                active, parts, replay_count = np.zeros(basins, bool), [], 0
                for basin in np.unique(sites[new]):
                    active[basin] = True
                    eligible = old[sites[old] == basin]
                    replay = rngs[j][basin].choice(eligible, min(len(eligible), spec.replay_rows), replace=False)
                    parts.append(np.concatenate((new[sites[new] == basin], replay)))
                    replay_count += len(replay)
                take = np.concatenate(parts)
                if (np.any(maturity[take, j] > day) or np.any(issue[take] >= day)
                        or not mask[take, j].all() or not ds["observation_valid"][take, j].all()):
                    raise AssertionError("Feedback used an unissued, missing, or immature observation")
                observed = np.asarray(ds["y"])[take, j]
                if not np.isfinite(observed).all():
                    raise ValueError("Nonfinite mature observation")
                residual = torch.tensor((observed - ds["base"][take, j]) / ds["scale"][take, j], dtype=torch.float32)
                count = np.bincount(sites[take], minlength=basins)
                weight = torch.tensor(1. / count[sites[take]], dtype=torch.float32)
                optimizer = optimizers[j]
                optimizer.zero_grad()
                loss = (loss_elements(forward(j, take), residual, threshold[take, j], family, spec.loss) * weight).sum()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite independent-feedback objective")
                loss.backward()
                norms = optimizer.step(active)[active]
                calls[j] += 1
                activity[active, j] += 1
                replays[j] += replay_count
                clipped[j] += int((norms > 1.).sum())
                maximum_norm[j] = max(maximum_norm[j], float(norms.max()))
                hashes[j].update(np.asarray([int(day.astype(int)), len(new), replay_count], dtype="<i8").tobytes())
                hashes[j].update(np.asarray(take, dtype="<i8").tobytes())
                with torch.no_grad():
                    squared = sum(float(p.square().sum()) for p in models[j].parameters())
                if not math.isfinite(squared):
                    raise FloatingPointError("Nonfinite independent-feedback displacement")
                trace.append(dict(day=str(day), lead=(1, 7)[j], active_basins=int(active.sum()),
                    new_rows=len(new), replay_rows=replay_count, latest_target=str(target[take, j].max()),
                    maximum_gradient_norm=float(norms.max()), total_displacement_l2=math.sqrt(squared)))
            pointers[j] = end
            rows = order[start:stop]
            rows = rows[mask[rows, j]]
            if len(rows):
                if calls[j] == 0:
                    value = cache["raw"][rows, j]
                else:
                    with torch.inference_mode():
                        value = point(forward(j, rows), family).numpy().astype(np.float64)
                    untouched = activity[sites[rows], j] == 0
                    value[untouched] = cache["raw"][rows[untouched], j]
                correction = cache["threshold"][rows, j].astype(np.float64) * np.asarray(value, dtype=np.float64)
                prediction[rows, j] = np.maximum(ds["base"][rows, j] + ds["scale"][rows, j] * correction, 0.)
        if guard is not None:
            guard.check()
    if not np.isfinite(prediction[mask]).all() or not np.isnan(prediction[~mask]).all():
        raise FloatingPointError("Prediction storage violates its publication mask")
    state = {f"lead{lead}_{key}": value.detach().numpy().copy()
             for lead, model in zip((1, 7), models) for key, value in model.state_dict().items()}
    for j, lead in enumerate((1, 7)):
        np.testing.assert_array_equal(optimizers[j].count, activity[:, j])
        state[f"lead{lead}_adam_step"] = optimizers[j].count.copy()
        for k, (first, second) in enumerate(zip(optimizers[j].first, optimizers[j].second)):
            state[f"lead{lead}_adam_first_{k}"] = first.numpy().copy()
            state[f"lead{lead}_adam_second_{k}"] = second.numpy().copy()
    return dict(prediction=prediction, final_state=state, trace=trace,
        raw_units="Z", threshold_frozen=True, loss=spec.loss, scope="basin",
        nonlinear_hidden_adaptation=True, cold_start=True, independent_head_support=True,
        issued_rows_by_lead=mask.sum(axis=0).tolist(), event_days=len(days),
        first_event=str(days[0]), last_event=str(days[-1]),
        released_rows_by_lead=pointers, update_days_by_lead=calls, basin_update_days=activity.tolist(),
        replay_rows_by_lead=replays, clipped_model_steps=clipped, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], delays_days=[3, 9],
        history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for model in models for p in model.parameters()))


def calibrate(ds, issued, spec, *, issued_mask, event_days, guard=None):
    """Calibrate only saved published points with the original moment rule."""
    mask, days, maturity, releases, order = validate_calendar(ds, issued_mask, event_days)
    issued = np.asarray(issued, dtype=np.float64)
    base, scale, site = np.asarray(ds["base"]), np.asarray(ds["scale"]), np.asarray(ds["site_index"])
    if (issued.shape != mask.shape or not np.isfinite(issued[mask]).all() or (issued[mask] < 0).any()
            or not np.isnan(issued[~mask]).all() or not np.isfinite(base).all()
            or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Finite published points, missing unissued points and positive scales required")
    if not isinstance(spec, AdaptationSpec) or spec.kind not in ("total_scale", "affine"):
        raise ValueError("Use an ordinary point-calibration specification")
    basins = int(site.max()) + 1
    count = np.zeros((basins, 2))
    cross, square = np.zeros((basins, 2, 2)), np.zeros((basins, 2, 2))
    x_sum, y_sum = np.zeros_like(count), np.zeros_like(count)
    x = (issued - base) / scale
    prediction = np.full_like(issued, np.nan)
    multiplier = np.full((*issued.shape, 2), np.nan)
    support = np.full_like(issued, np.nan)
    pointers = [0, 0]
    last_day = days[0]
    starts = np.searchsorted(ds["issue"][order], days, side="left")
    stops = np.searchsorted(ds["issue"][order], days, side="right")
    for day, start, stop in zip(days, starts, stops):
        elapsed = int((day - last_day).astype(int))
        discount = math.exp(-math.log(2.) * elapsed / spec.half_life_days)
        for statistic in (count, cross, square, x_sum, y_sum):
            statistic *= discount
        for j in range(2):
            release = releases[j]
            end = int(np.searchsorted(maturity[release, j], day, side="right"))
            take = release[pointers[j]:end]
            pointers[j] = end
            if len(take):
                if not mask[take, j].all() or np.any(ds["issue"][take] >= day):
                    raise AssertionError("A calibration label lacks an earlier published prediction")
                age = (day - maturity[take, j]).astype(int)
                weight = np.exp(-math.log(2.) * age / spec.half_life_days)
                residual = (ds["y"][take, j] - base[take, j]) / scale[take, j]
                if not np.isfinite(residual).all():
                    raise ValueError("Nonfinite calibration observation")
                basin = site[take]
                np.add.at(count[:, j], basin, weight)
                np.add.at(cross[:, j, 0], basin, weight * x[take, j] * residual)
                np.add.at(square[:, j, 0], basin, weight * x[take, j] ** 2)
                np.add.at(x_sum[:, j], basin, weight * x[take, j])
                np.add.at(y_sum[:, j], basin, weight * residual)
        rows = order[start:stop]
        basin = site[rows]
        if len(rows):
            if spec.kind == "total_scale":
                slope = ridge_multiplier(cross[basin, :, 0], square[basin, :, 0], count[basin], spec.prior_support)
                intercept = np.zeros_like(slope)
            else:
                n, xx, xy, sx, sy = count[basin], square[basin, :, 0], cross[basin, :, 0], x_sum[basin], y_sum[basin]
                mean_square = np.divide(xx, n, out=np.zeros_like(xx), where=n > 0)
                slope_prior = spec.prior_support * np.maximum(mean_square, 1e-12)
                a11, a22, b2 = n + spec.prior_support, xx + slope_prior, xy + slope_prior
                determinant = a11 * a22 - sx ** 2
                if (determinant <= 0).any():
                    raise FloatingPointError("Invalid regularized affine determinant")
                intercept = (a22 * sy - sx * b2) / determinant
                slope = (a11 * b2 - sx * sy) / determinant
                intercept[n == 0], slope[n == 0] = 0., 1.
            for j in range(2):
                take = rows[mask[rows, j]]
                local = mask[rows, j]
                # Same operation order as the legacy issued-point calibration.
                correction = intercept[local, j] + (slope[local, j] - 1.) * x[take, j]
                prediction[take, j] = np.maximum(issued[take, j] + scale[take, j] * correction, 0.)
                multiplier[take, j, 0], multiplier[take, j, 1] = slope[local, j], intercept[local, j]
                support[take, j] = count[site[take], j]
        last_day = day
        if guard is not None:
            guard.check()
    if not np.isfinite(prediction[mask]).all():
        raise FloatingPointError("Nonfinite independently calibrated forecast")
    return dict(prediction=prediction, final_state=dict(final_support=count, final_cross=cross, final_square=square),
        multiplier=multiplier, support_at_issue=support, uses_issued_nonnegative_points=True,
        no_historical_prediction_recomputation=True, released_rows_by_lead=pointers,
        independent_head_support=True, delays_days=[3, 9], history_only_feedback=True)
