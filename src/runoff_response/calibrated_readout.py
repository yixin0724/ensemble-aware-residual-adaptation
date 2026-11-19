"""Delayed ordinary calibration of forecasts recorded when they were issued."""
import numpy as np
from .occurrence_adaptation import AdaptationSpec, adapt


def calibrate(ds, issued, spec):
    issued = np.asarray(issued, dtype=float)
    base, scale = np.asarray(ds["base"], float), np.asarray(ds["scale"], float)
    if issued.shape != base.shape or issued.shape != scale.shape or issued.ndim != 2 or issued.shape[1] != 2:
        raise ValueError("Two aligned issued point forecasts per row required")
    if not np.isfinite(issued).all() or np.any(issued < 0):
        raise ValueError("Finite nonnegative issued point forecasts required")
    if not np.isfinite(base).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Finite base and positive scale required")
    if spec is None:
        return dict(prediction=issued.copy(), identity=True, uses_issued_nonnegative_points=True)
    if not isinstance(spec, AdaptationSpec) or spec.kind not in ("total_scale", "affine"):
        raise ValueError("Ordinary point calibration specification required")
    x = (issued - base) / scale
    result = adapt(ds, x, spec)
    multiplier = result["multiplier"]
    correction = multiplier[..., 1] + (multiplier[..., 0] - 1.) * x
    prediction = np.maximum(issued + scale * correction, 0.)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite issued-point calibration")
    state = {k: result[k] for k in ("final_support", "final_cross", "final_square")}
    return dict(prediction=prediction, final_state=state, trace=[],
        uses_issued_nonnegative_points=True, no_historical_prediction_recomputation=True,
        released_rows_by_lead=result["released_rows_by_lead"], delays_days=result["delays_days"],
        history_only_feedback=True, multiplier_min=float(multiplier.min()),
        multiplier_max=float(multiplier.max()), support_min=float(result["support_at_issue"].min()),
        support_max=float(result["support_at_issue"].max()))
