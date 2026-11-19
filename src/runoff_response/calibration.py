"""Small, frozen-model calibration controls; inference never receives labels.

Temperature/logit-affine calibration follows Guo et al. (ICML 2017).
The bounded point regression and the anchored runoff decoding are explicit
project controls, not claims of new calibration algorithms.
"""
import time

import numpy as np

EPSILON = 1e-12
REGULARIZATION = 1e-3
PROBABILITY_IDENTITY = np.array([1., 0., 0.])
PROBABILITY_LOWER = np.array([.25, -3., -3.])
PROBABILITY_UPPER = np.array([4., 3., 3.])
POINT_IDENTITY = np.array([1., 1., 0.])
POINT_LOWER = np.array([0., 0., -1.])
POINT_UPPER = np.array([3., 3., 1.])


class CalibrationError(RuntimeError):
    """A failed numerical fit, including its serializable diagnostic record."""

    def __init__(self, report):
        super().__init__(report["message"])
        self.report = report


def probability_reference(probability, epsilon=EPSILON):
    p = np.asarray(probability, dtype=np.float64)
    if (p.ndim < 2 or p.shape[-1] != 3 or not p.size
            or not np.isfinite(p).all() or np.any(p < 0)
            or np.any(p > 1 + 1e-6) or np.any(p.sum(axis=-1) <= 0)):
        raise ValueError("Expected nonnegative, finite three-class probabilities")
    if not np.isfinite(epsilon) or not 0 < epsilon < 1/3:
        raise ValueError("Invalid probability floor")
    floored = np.maximum(p, epsilon)
    total = floored.sum(axis=-1)
    return floored / total[..., None], total


def probability_transform(probability, parameters, epsilon=EPSILON):
    p, _ = probability_reference(probability, epsilon)
    theta = np.asarray(parameters, dtype=np.float64)
    if theta.shape != (3,) or not np.isfinite(theta).all() or theta[0] <= 0:
        raise ValueError("Expected positive inverse temperature and two biases")
    logits = theta[0] * np.log(p) + np.array([0., theta[1], theta[2]])
    logits -= logits.max(axis=-1, keepdims=True)
    values = np.exp(logits)
    return values / values.sum(axis=-1, keepdims=True)


def _labels(labels, n):
    y = np.asarray(labels)
    if (y.shape != (n,) or not np.issubdtype(y.dtype, np.integer)
            or np.any((y < 0) | (y > 2))):
        raise ValueError("Expected one integer three-class label per row")
    return y


def nll_value_gradient(parameters, log_probability, labels, regularization=REGULARIZATION):
    """NLL and analytical gradient for [inverse_temperature, bias+, bias-]."""
    theta = np.asarray(parameters, dtype=np.float64)
    logp = np.asarray(log_probability, dtype=np.float64)
    if theta.shape != (3,) or not np.isfinite(theta).all():
        raise ValueError("Invalid parameters")
    if logp.ndim != 2 or logp.shape[1] != 3 or not len(logp) or not np.isfinite(logp).all():
        raise ValueError("Expected finite [rows, 3] log probabilities")
    y = _labels(labels, len(logp))
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("Invalid regularization")
    z = theta[0] * logp + np.array([0., theta[1], theta[2]])
    shifted = z - z.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    total = exp.sum(axis=1)
    nll = np.mean(np.log(total) - shifted[np.arange(len(y)), y])
    error = exp / total[:, None]
    error[np.arange(len(y)), y] -= 1
    gradient = np.array([np.mean(np.sum(error * logp, axis=1)),
                         np.mean(error[:, 1]), np.mean(error[:, 2])])
    difference = theta - PROBABILITY_IDENTITY
    return float(nll + regularization * np.dot(difference, difference)), (
        gradient + 2 * regularization * difference)


def projected_gradient(parameters, gradient, lower, upper):
    theta, g = np.asarray(parameters), np.array(gradient, dtype=np.float64, copy=True)
    lower, upper = np.asarray(lower), np.asarray(upper)
    g[(theta <= lower + 1e-8) & (g > 0)] = 0
    g[(theta >= upper - 1e-8) & (g < 0)] = 0
    return g


def _fit_record(result, theta, lower, upper, value, initial, gradient, seconds):
    projected = projected_gradient(theta, gradient, lower, upper)
    ok = (bool(result.success) and np.isfinite(theta).all()
          and np.isfinite(value) and value <= initial + 1e-10
          and np.all(theta >= lower - 1e-10) and np.all(theta <= upper + 1e-10)
          and np.max(np.abs(projected)) <= 5e-6)
    return dict(status="passed" if ok else "failed", success=bool(result.success),
                message=str(result.message), solver_status=int(result.status),
                iterations=int(result.nit), initial_objective=float(initial),
                final_objective=float(value), gradient=np.asarray(gradient).tolist(),
                projected_gradient_max=float(np.max(np.abs(projected))),
                boundary_lower=np.isclose(theta, lower, atol=1e-8, rtol=0).tolist(),
                boundary_upper=np.isclose(theta, upper, atol=1e-8, rtol=0).tolist(),
                seconds=float(seconds))


def fit_probability(probability, labels, kind="TB", regularization=REGULARIZATION):
    """Fit T (one parameter) or TB (three) on a caller-supplied fitting set."""
    from scipy.optimize import minimize

    start = time.monotonic()
    p, total = probability_reference(probability)
    if p.ndim != 2:
        raise ValueError("Fit one lead and one seed at a time")
    y = _labels(labels, len(p))
    if kind not in ("T", "TB"):
        raise ValueError("Calibration kind must be T or TB")
    active = np.array([0] if kind == "T" else [0, 1, 2])
    identity = PROBABILITY_IDENTITY[active]
    lower, upper = PROBABILITY_LOWER[active], PROBABILITY_UPPER[active]
    logp = np.log(p)

    def objective(x):
        full = PROBABILITY_IDENTITY.copy()
        full[active] = x
        value, grad = nll_value_gradient(full, logp, y, regularization)
        return value, grad[active]

    initial = objective(identity)[0]
    result = minimize(objective, identity, jac=True, method="L-BFGS-B",
                      bounds=list(zip(lower, upper)),
                      options=dict(maxiter=250, maxls=30, ftol=1e-12, gtol=1e-8))
    value, gradient = objective(result.x)
    report = _fit_record(result, result.x, lower, upper, value, initial, gradient,
                         time.monotonic() - start)
    theta = PROBABILITY_IDENTITY.copy()
    theta[active] = result.x
    report.update(kind=kind, parameters=theta.tolist(), free_parameters=len(active),
                  regularization=float(regularization), fitting_rows=len(p),
                  epsilon=EPSILON, probability_floor_count=int(np.sum(np.asarray(probability) < EPSILON)),
                  original_probability_sum_max_error=float(np.max(np.abs(np.asarray(probability, dtype=float).sum(axis=-1)-1))),
                  floored_sum_range=[float(total.min()), float(total.max())])
    if report["status"] != "passed":
        raise CalibrationError(report)
    return report


def _point_inputs(point, base, scale):
    point, base, scale = [np.asarray(x, dtype=np.float64) for x in (point, base, scale)]
    if point.ndim != 1 or not point.size or point.shape != base.shape or point.shape != scale.shape:
        raise ValueError("Expected aligned one-dimensional point, base and scale")
    if (not all(np.isfinite(x).all() for x in (point, base, scale))
            or np.any(scale <= 0) or np.any(point < 0)):
        raise ValueError("Invalid point prediction or scale")
    return point, base, scale


def point_transform(point, base, scale, parameters):
    point, base, scale = _point_inputs(point, base, scale)
    theta = np.asarray(parameters, dtype=np.float64)
    if theta.shape != (3,) or not np.isfinite(theta).all():
        raise ValueError("Expected three point calibration parameters")
    r = (point - base) / scale
    # An anchored, algebraically equivalent form gives exact identity for Q.
    change = (theta[0] - 1) * np.maximum(r, 0) + (theta[1] - 1) * np.minimum(r, 0) + theta[2]
    return np.maximum(0., point + scale * change)


def fit_point(point, base, scale, target, regularization=REGULARIZATION):
    """Fit a convex pre-projection residual MSE with bounded signed slopes."""
    from scipy.optimize import lsq_linear

    start = time.monotonic()
    point, base, scale = _point_inputs(point, base, scale)
    target = np.asarray(target, dtype=np.float64)
    if target.shape != point.shape or not np.isfinite(target).all():
        raise ValueError("Invalid fitting target")
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("Invalid regularization")
    x, y = (point - base) / scale, (target - base) / scale
    design = np.column_stack((np.maximum(x, 0), np.minimum(x, 0), np.ones(len(x))))
    a = np.vstack((design / np.sqrt(len(x)), np.sqrt(regularization) * np.eye(3)))
    b = np.concatenate((y / np.sqrt(len(x)), np.sqrt(regularization) * POINT_IDENTITY))

    def objective(theta):
        error = a @ theta - b
        return float(error @ error), 2 * a.T @ error

    initial = objective(POINT_IDENTITY)[0]
    result = lsq_linear(a, b, bounds=(POINT_LOWER, POINT_UPPER), method="trf",
                        lsq_solver="exact", tol=1e-12, max_iter=250)
    value, gradient = objective(result.x)
    report = _fit_record(result, result.x, POINT_LOWER, POINT_UPPER,
                         value, initial, gradient, time.monotonic() - start)
    report.update(kind="P", parameters=result.x.tolist(), free_parameters=3,
                  regularization=float(regularization), fitting_rows=len(x),
                  solver_optimality=float(result.optimality),
                  active_mask=result.active_mask.tolist(),
                  objective="mean normalized residual squared error before final nonnegative projection")
    if report["status"] != "passed":
        raise CalibrationError(report)
    return report


def component_transform(probability, amplitude, normalized_original, base, scale, parameters):
    """Return calibrated Q, calibrated probability and anchored tail change."""
    p, total = probability_reference(probability)
    magnitude = np.asarray(amplitude, dtype=np.float64)
    normalized = np.asarray(normalized_original, dtype=np.float64)
    base, scale = np.asarray(base, dtype=np.float64), np.asarray(scale, dtype=np.float64)
    if (p.ndim != 2 or magnitude.shape != (len(p), 2) or normalized.shape != (len(p),)
            or base.shape != normalized.shape or scale.shape != normalized.shape):
        raise ValueError("Component predictions must be aligned for one lead")
    if (not all(np.isfinite(x).all() for x in (magnitude, normalized, base, scale))
            or np.any(magnitude < 0) or np.any(scale <= 0)):
        raise ValueError("Invalid frozen component or scale")
    new_probability = probability_transform(probability, parameters)
    delta = ((new_probability[:, 1] - p[:, 1]) * magnitude[:, 0] * total
             - (new_probability[:, 2] - p[:, 2]) * magnitude[:, 1] * total)
    point = np.maximum(0., base + scale * (normalized + delta))
    return point, new_probability, delta
