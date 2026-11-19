"""Reconstruct the historical-only recipe without importing legacy scripts.

This module performs no file I/O and downloads no data. Inputs are a declared
daily Q/P/T panel or prepared cases. The default recipe reproduces the early
1999 choice followed by annual fits before 2000 through 2004. Horizon denotes
the offset from the last observation, not from the forecast issue date.
"""
from dataclasses import dataclass

import numpy as np


BASE_CONFIGS = ("persistence", "ridge_0.01", "ridge_0.1", "hgb_128_15", "hgb_256_31")


@dataclass(frozen=True)
class BaselineRecipe:
    selection_year: int = 1999
    fit_years: tuple = (2000, 2001, 2002, 2003, 2004)
    configs: tuple = BASE_CONFIGS
    minimum_training_rows: int = 180
    minimum_selection_rows: int = 60
    observation_delay_days: int = 2

    def __post_init__(self):
        numbers = (self.selection_year, self.minimum_training_rows,
                   self.minimum_selection_rows, self.observation_delay_days, *self.fit_years)
        if any(isinstance(x, bool) or not isinstance(x, int) for x in numbers):
            raise ValueError("Recipe years, sample thresholds and delay must be integers")
        if min(self.minimum_training_rows, self.minimum_selection_rows, self.observation_delay_days) < 1:
            raise ValueError("Recipe sample thresholds and delay must be positive")
        if not self.fit_years or tuple(sorted(set(self.fit_years))) != tuple(self.fit_years):
            raise ValueError("Annual folds must be nonempty, unique and increasing")
        if min(self.fit_years) <= self.selection_year:
            raise ValueError("Annual fits must follow the configuration selection year")
        if not self.configs or len(set(self.configs)) != len(self.configs):
            raise ValueError("Candidate configurations must be nonempty and unique")
        if any(config not in BASE_CONFIGS for config in self.configs):
            raise ValueError("Unknown historical baseline configuration")


def historical_features(panel, horizon, context):
    """Return the original ordered 39 history/calendar features and names.

    Missing historical values remain missing. Their later treatment belongs
    to the chosen estimator. Floating point inputs retain their source dtype
    until the original final float64 conversion and eight-decimal rounding.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Horizon must be a positive integer context offset")
    dates = np.asarray(panel["dates"], dtype="datetime64[D]")
    if dates.ndim != 1 or not len(dates) or np.isnat(dates).any():
        raise ValueError("Expected a nonempty daily calendar")
    if np.any(np.diff(dates) != np.timedelta64(1, "D")):
        raise ValueError("Panel must be aligned to consecutive calendar days")
    context = np.asarray(context)
    if context.ndim != 1 or context.dtype.kind not in "iu":
        raise ValueError("Context must be an integer vector")
    if len(context) and (context.min() < 29 or context.max() + horizon >= len(dates)):
        raise ValueError("Historical window or target calendar exceeds the panel")
    q, p, t = [np.asarray(panel[key]) for key in ("Q", "P", "T")]
    if any(values.shape != dates.shape for values in (q, p, t)):
        raise ValueError("Unaligned Q/P/T panel")
    # Only the historical window enters feature values. Future Q/P/T are not read.
    columns = {}
    for lag in (0, 1, 2, 3, 6, 13, 29):
        columns[f"q_lag{lag}"] = q[context - lag]
        columns[f"logq_lag{lag}"] = np.log1p(q[context - lag])
    for width in (3, 7, 14, 30):
        values = q[context[:, None] + np.arange(1 - width, 1)]
        columns[f"q_mean{width}"] = values.mean(axis=1)
        columns[f"logq_mean{width}"] = np.log1p(values).mean(axis=1)
    for width in (1, 3, 7, 14, 30):
        values = p[context[:, None] + np.arange(1 - width, 1)]
        columns[f"p_mean{width}"] = values.mean(axis=1)
        columns[f"logp_mean{width}"] = np.log1p(values).mean(axis=1)
    for width in (1, 7, 30):
        columns[f"t_mean{width}"] = t[context[:, None] + np.arange(1 - width, 1)].mean(axis=1)
    target = dates[context + horizon]
    day_of_year = (target - target.astype("datetime64[Y]")).astype(int)
    for harmonic in (1, 2):
        columns[f"sin{harmonic}"] = np.sin(day_of_year * 2 * np.pi * harmonic / 365.25)
        columns[f"cos{harmonic}"] = np.cos(day_of_year * 2 * np.pi * harmonic / 365.25)
    result = np.round(np.column_stack(list(columns.values())).astype(float), 8)
    if np.isinf(result).any():
        raise ValueError("Infinite historical feature")
    return result, list(columns)


def prepare_history(panel, horizon, *, target_start="1984-01-01", target_stop="2004-01-01",
                    observation_delay_days=2):
    """Build cases with finite anchor/target Q on [target_start, target_stop)."""
    dates = np.asarray(panel["dates"], dtype="datetime64[D]")
    start, stop = np.datetime64(target_start, "D"), np.datetime64(target_stop, "D")
    if np.isnat(start) or np.isnat(stop) or start >= stop:
        raise ValueError("Expected a valid historical target interval")
    if isinstance(observation_delay_days, bool) or not isinstance(observation_delay_days, int) or observation_delay_days < 1:
        raise ValueError("Observation delay must be a positive integer")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= observation_delay_days:
        raise ValueError("Forecast target must follow its issue date")
    context = np.arange(29, len(dates) - horizon)
    q = np.asarray(panel["Q"])
    context = context[(dates[context + horizon] >= start) & (dates[context + horizon] < stop)]
    context = context[np.isfinite(q[context]) & np.isfinite(q[context + horizon])]
    x, names = historical_features(panel, horizon, context)
    return dict(x=x, y=q[context + horizon], anchor=q[context], context=context,
                issue=dates[context] + np.timedelta64(observation_delay_days, "D"),
                target_date=dates[context + horizon]), names


def estimator(config, training_rows):
    """Construct a fresh estimator with the original configuration semantics."""
    if config not in BASE_CONFIGS or training_rows < 1:
        raise ValueError("Invalid configuration or training sample count")
    if config == "persistence":
        return None
    if config.startswith("ridge_"):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                             StandardScaler(), Ridge(alpha=float(config.split("_")[1]) * training_rows))
    from sklearn.ensemble import HistGradientBoostingRegressor
    _, iterations, leaves = config.split("_")
    return HistGradientBoostingRegressor(max_iter=int(iterations), max_leaf_nodes=int(leaves),
        min_samples_leaf=30, learning_rate=.05, l2_regularization=1., max_bins=127,
        early_stopping=False, random_state=20261022)


def fit_baseline(config, data, mask):
    """Fit a residual around the observed anchor using only the requested rows."""
    if config not in BASE_CONFIGS:
        raise ValueError("Unknown baseline configuration")
    mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != np.shape(data["y"]):
        raise ValueError("Training mask must match the target vector")
    n = int(mask.sum())
    if not n and config != "persistence":
        raise ValueError("A learned baseline requires training targets")
    # Empty early data can only choose persistence. Its unused scale is finite.
    scale = max(float(np.std(data["y"][mask])), 1e-6) if n else 1.
    model = estimator(config, n) if n else None
    if model is not None:
        model.fit(data["x"][mask], (data["y"][mask] - data["anchor"][mask]) / scale)
    return dict(config=config, scale=scale, model=model, n=n,
                last_target=str(data["target_date"][mask].max()) if n else None)


def predict_baseline(checkpoint, x, anchor):
    """Reproduce nonnegative historical predictions; does not update the model."""
    x, anchor = np.asarray(x), np.asarray(anchor)
    if x.ndim != 2 or x.shape[1] != 39 or anchor.shape != (len(x),) or not np.isfinite(anchor).all():
        raise ValueError("Expected aligned 39-column features and finite anchors")
    if not len(x):
        return anchor.copy()
    delta = 0. if checkpoint["model"] is None else checkpoint["scale"] * checkpoint["model"].predict(x)
    return np.maximum(anchor + delta, 0.)


def select_and_refit(data, *, site, horizon, features, recipe=BaselineRecipe(), check=None):
    """Choose in the declared year, then refit that recipe before each fold.

    Returns annual checkpoint objects plus selection predictions and metadata.
    The caller manages file serialization, resource limits and hashing.
    A callback permits resource checks between estimator fits. Applying these
    objects later must also enforce the two-lead maturity rule implemented in
    training_coverage.mature_base_years.
    """
    check = check or (lambda: None)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= recipe.observation_delay_days:
        raise ValueError("Forecast target must follow the issue date")
    if len(features) != 39 or np.shape(data["x"]) != (len(data["y"]), 39):
        raise ValueError("Expected the declared 39-feature case")
    if not (np.isfinite(data["y"]).all() and np.isfinite(data["anchor"]).all()):
        raise ValueError("Historical fitting requires finite targets and anchors")
    if not np.array_equal(data["target_date"], data["issue"] + np.timedelta64(horizon - recipe.observation_delay_days, "D")):
        raise ValueError("Target dates disagree with the observation and issue convention")
    selection_start = np.datetime64(f"{recipe.selection_year}-01-01")
    selection_stop = np.datetime64(f"{recipe.selection_year + 1}-01-01")
    first_issue = selection_start + np.timedelta64(recipe.observation_delay_days - 1, "D")
    before = data["target_date"] < selection_start
    selection = (data["issue"] >= first_issue) & (data["target_date"] < selection_stop)
    limited = before.sum() < recipe.minimum_training_rows or selection.sum() < recipe.minimum_selection_rows
    choices = ("persistence",) if limited else recipe.configs
    records, predictions = [], {}
    for config in choices:
        checkpoint = fit_baseline(config, data, before)
        p = predict_baseline(checkpoint, data["x"][selection], data["anchor"][selection])
        error = float(np.mean((p - data["y"][selection]) ** 2)) if selection.any() else 0.
        records.append(dict(config=config, selection_mse=error, training_n=checkpoint["n"],
                            last_target=checkpoint["last_target"]))
        predictions[config] = p
        check()
    # min preserves the declared candidate order on exact ties, as before.
    chosen = min(records, key=lambda row: row["selection_mse"])["config"]
    annual = {}
    for year in recipe.fit_years:
        checkpoint = fit_baseline(chosen, data, data["target_date"] < np.datetime64(f"{year}-01-01"))
        if checkpoint["last_target"] is None:
            raise ValueError(f"No mature historical target for before-{year}")
        ready = np.datetime64(checkpoint["last_target"]) + np.timedelta64(recipe.observation_delay_days, "D")
        first_annual_issue = np.datetime64(f"{year}-01-01") + np.timedelta64(recipe.observation_delay_days - 1, "D")
        if ready > first_annual_issue:
            raise ValueError("Annual historical checkpoint is not mature")
        checkpoint.update(year=year, site=site, horizon=horizon, features=list(features))
        annual[year] = checkpoint
        check()
    selection_arrays = dict(predictions, y=data["y"][selection], issue=data["issue"][selection],
                            target_date=data["target_date"][selection])
    report = dict(selected=chosen, selection_candidates=records, early_training_n=int(before.sum()),
                  early_selection_n=int(selection.sum()), limited_early_data=bool(limited),
                  annual_years=list(annual), observation_delay_days=recipe.observation_delay_days)
    return annual, selection_arrays, report
