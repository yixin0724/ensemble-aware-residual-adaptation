"""Predictable absolute residual scale from information available at issuance.

This is an auxiliary conditional-mean estimator, not an uncertainty certificate
or a runoff predictor. Evaluation labels are never part of feature construction.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

SCALE_FLOOR = 1e-6


def absolute_residual(ds, target):
    value = np.abs((ds["y"][:, target] - ds["base"][:, target]) / ds["scale"][:, target])
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite residual amplitude")
    return np.asarray(value, dtype=np.float64)


def station_scale(ds, target, stations):
    count = np.bincount(ds["site_index"], minlength=stations)
    if len(count) != stations or (count == 0).any():
        raise ValueError("Keep all declared stations with training support")
    total = np.bincount(ds["site_index"], weights=absolute_residual(ds, target), minlength=stations)
    return np.maximum(total / count, SCALE_FLOOR)


def equal_station_weights(site_index, stations):
    counts = np.bincount(site_index, minlength=stations)
    if len(counts) != stations or (counts == 0).any():
        raise ValueError("Missing declared station")
    return len(site_index) / (stations * counts[site_index])


def feature_matrix(ds, target, baseline, weather):
    if target not in (0, 1):
        raise ValueError("Only D+1 and D+7 are declared")
    parts = [ds["state"], ds["season"][:, target], ds["base_state"][:, target],
             (ds["base"][:, target] / ds["scale"][:, target])[:, None],
             np.log(baseline[ds["site_index"]])[:, None]]
    names = [f"state_{i}" for i in range(77)] + [f"season_{i}" for i in range(4)]
    names += [f"base_state_{i}" for i in range(3)] + ["base_over_scale", "log_training_station_amplitude"]
    if weather:
        key = "path1" if target == 0 else "path7"
        parts.append(ds[key])
        names += [f"{key}_{i}" for i in range(ds[key].shape[1])]
    matrix = np.concatenate(parts, axis=1).astype(np.float64, copy=False)
    if matrix.shape[1] != len(names) or not np.isfinite(matrix).all():
        raise ValueError("Invalid issue-time auxiliary inputs")
    return matrix, names


def build(iterations=200):
    return HistGradientBoostingRegressor(
        loss="poisson", learning_rate=.05, max_iter=iterations,
        max_leaf_nodes=15, min_samples_leaf=128, l2_regularization=1.,
        max_bins=127, max_features=1., early_stopping=False,
        random_state=20261030, categorical_features=None)


def poisson_deviance_elements(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Invalid amplitude score inputs")
    if (actual < 0).any() or (predicted <= 0).any():
        raise ValueError("Poisson quasi-deviance requires nonnegative targets and positive means")
    log_term = np.zeros_like(actual)
    positive = actual > 0
    log_term[positive] = actual[positive] * (np.log(actual[positive]) - np.log(predicted[positive]))
    value = 2 * (log_term - actual + predicted)
    if value.min(initial=0) < -1e-10:
        raise FloatingPointError("Negative deviance beyond roundoff")
    return np.maximum(value, 0.)


def score_amplitude(ds, target, predicted, baseline, stations):
    normalizer = baseline[ds["site_index"]]
    observed = absolute_residual(ds, target) / normalizer
    estimate = np.asarray(predicted, dtype=np.float64) / normalizer
    dev = poisson_deviance_elements(observed, estimate)
    fixed_dev = poisson_deviance_elements(observed, np.ones_like(observed))
    rows = []
    for index in range(stations):
        take = ds["site_index"] == index
        if not take.any():
            raise ValueError("Scoring requires all declared stations")
        rows.append(dict(site_index=index, n=int(take.sum()),
            poisson_deviance=float(dev[take].mean()), fixed_poisson_deviance=float(fixed_dev[take].mean()),
            normalized_mse=float(np.square(observed[take] - estimate[take]).mean()),
            fixed_normalized_mse=float(np.square(observed[take] - 1).mean()),
            observed_normalized_mean=float(observed[take].mean()), predicted_normalized_mean=float(estimate[take].mean())))
    risk = float(np.mean([r["poisson_deviance"] for r in rows]))
    fixed = float(np.mean([r["fixed_poisson_deviance"] for r in rows]))
    return dict(stations=stations, rows=len(observed), macro_poisson_deviance=risk,
                fixed_macro_poisson_deviance=fixed, ratio_to_fixed=None if fixed == 0 else risk/fixed,
                wins=sum(r["poisson_deviance"] < r["fixed_poisson_deviance"]-1e-12 for r in rows),
                ties=sum(abs(r["poisson_deviance"]-r["fixed_poisson_deviance"]) <= 1e-12 for r in rows),
                macro_normalized_mse=float(np.mean([r["normalized_mse"] for r in rows])),
                fixed_macro_normalized_mse=float(np.mean([r["fixed_normalized_mse"] for r in rows])),
                station_rows=rows)
