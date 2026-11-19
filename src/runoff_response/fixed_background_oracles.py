"""Label-using convex diagnostics, never forecasts or learned endpoints.

Allow each member output to vary freely at every row. The resulting ideal
training-objective minimum separates positivity from the soft change penalty;
it does not assume a neural network can learn or generalize these values.
"""
import math

import numpy as np

from .fixed_background_continuation import basin_lead_weights, mean_three
from .fixed_background_diagnostics import point_metrics


def _array(value, shape, name, *, positive=False):
    if (not isinstance(value, np.ndarray) or value.dtype != np.float64 or value.shape != shape
            or not np.isfinite(value).all() or (value <= 0 if positive else value < 0).any()):
        raise ValueError(f"Use aligned finite {'positive' if positive else 'nonnegative'} float64 {name}")


def _objective(points, initial, background, target, scale, rho):
    prediction = ((mean_three(points) + background[0]) + background[1]) / 3.
    risk = ((prediction - target) / scale) ** 2
    penalty = mean_three(((points - initial) / (3. * scale[None])) ** 2)
    return prediction, risk, penalty, risk + rho * penalty


def function_space_minimum(initial, background, target, scale, *, rho=1.):
    """Solve the strictly convex, per-coordinate three-output problem.

    KKT gives c_i = max(0, c_i^0 + t), where
    3 rho t + sum_i max(0, c_i^0 + t) = 9 y - 3 (U + V).
    One of four active-set roots is optimal. Comparing their clipped values
    avoids classifying a floating-point root exactly on an active boundary.
    """
    if (not isinstance(target, np.ndarray) or target.ndim != 2 or target.shape[1] != 2 or not len(target)
            or isinstance(rho, bool) or not math.isfinite(rho) or rho <= 0):
        raise ValueError("Declare nonempty two-lead targets and a positive diagnostic rho")
    shape = target.shape
    _array(target, shape, "targets")
    _array(initial, (3, *shape), "initial member points")
    _array(background, (2, *shape), "background family means")
    _array(scale, shape, "historical scales", positive=True)
    ordered = np.sort(initial, axis=0)[::-1]
    right = 9. * target - 3. * (background[0] + background[1])
    prefix = np.zeros_like(target)
    best = None
    best_objective = np.full_like(target, np.inf)
    for count in range(4):
        if count:
            prefix = prefix + ordered[count - 1]
        shift = (right - prefix) / (3. * rho + count)
        candidate = np.maximum(initial + shift[None], 0.)
        *_, objective = _objective(candidate, initial, background, target, scale, rho)
        if not np.isfinite(objective).all():
            raise FloatingPointError("The diagnostic objective is nonfinite")
        take = objective < best_objective
        best = candidate if best is None else np.where(take[None], candidate, best)
        best_objective = np.minimum(best_objective, objective)
    prediction, risk, penalty, objective = _objective(best, initial, background, target, scale, rho)
    # This is the objective gradient without the positive 2/(27 s^2) factor.
    gradient = 3. * (prediction - target)[None] + rho * (best - initial)
    projected = np.where(best > 0., np.abs(gradient), np.maximum(-gradient, 0.))
    magnitude = 1. + initial + np.abs(3. * (prediction - target))[None] + rho * np.abs(best - initial)
    residual = projected / magnitude
    if residual.max() > 512. * np.finfo(np.float64).eps:
        raise FloatingPointError("The free-output minimum failed its convex KKT check")
    return dict(members=best, prediction=prediction, point_risk=risk,
                anchor_penalty=penalty, penalized_objective=objective,
                maximum_relative_projected_stationarity_residual=float(residual.max()))


def function_space_diagnostic(dataset, initial, background, valid, minimum_per_basin=1):
    """Summarize a rho=1 label oracle on exactly the declared scoring support."""
    if valid.shape != dataset["y"].shape or valid.dtype != bool:
        raise ValueError("Keep the declared two-lead scoring support")
    target = np.where(valid, dataset["y"], 0.)
    result = function_space_minimum(initial, background, target, dataset["scale"], rho=1.)
    initial_prediction = ((mean_three(initial) + background[0]) + background[1]) / 3.
    initial_metrics = point_metrics(dataset, initial_prediction, valid, minimum_per_basin)
    ideal_metrics = point_metrics(dataset, result["prediction"], valid, minimum_per_basin)
    weights = basin_lead_weights(dataset["site_index"], valid)
    return dict(label_using_diagnostic_not_forecast=True, rho=1.,
        assumption="Each member output at each row may vary independently; no neural-parameter coupling",
        scope="Minimum of the penalized training objective, not a hard lower bound on point error",
        initial=initial_metrics, penalized_function_optimum=ideal_metrics,
        mean_penalized_objective=float(np.mean(result["penalized_objective"] * weights)),
        mean_anchor_penalty=float(np.mean(result["anchor_penalty"] * weights)),
        mean_fraction_zero_members=float(np.mean((result["members"] == 0.).mean(axis=0) * weights)),
        maximum_relative_projected_stationarity_residual=result["maximum_relative_projected_stationarity_residual"],
        limitations=["Uses true targets and cannot be deployed as a forecast",
            "The soft penalty changes the optimum; predictions are not constrained to half corrections",
            "Train-selection differences and distance to this oracle do not alone diagnose overfitting or optimization failure",
            "This is an algebraic consequence of the declared objective, not a new method or accuracy result"])
