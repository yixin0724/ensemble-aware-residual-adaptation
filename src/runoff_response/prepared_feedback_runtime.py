"""Connect explicit residual models to the existing mature-feedback kernels."""
import time

import numpy as np

from .forecast_state_aggregation import ForecastStateSpec, aggregate
from .independent_feedback import calibrate, stream, validate_calendar
from .independent_forecast_cache import extract
from .occurrence_adaptation import AdaptationSpec
from .scaled_nonlinear_readout import ScaledNonlinearSpec, decode_Q


STAGES = ("frozen", "calibrated", "adapted", "adapted_calibrated")


def _daily_calendar(dataset, issued_mask, event_days):
    mask, days, _, _, _ = validate_calendar(dataset, issued_mask, event_days)
    if np.any(np.diff(days) != np.timedelta64(1, "D")):
        raise ValueError("Preserve a consecutive daily maturity calendar")
    return mask, days


def prepare_feedback_cache(runtime, phase, family, *, feedback_family, model_path,
                           model_sha256, latest_fit_maturity, guard=None):
    """Build a full declared prediction grid; never derive issuance from y."""
    if phase not in runtime.bundle.spec.get("grids", {}):
        raise ValueError("Feedback needs a declared independently issued grid")
    prepared = runtime.prepare(phase, family)
    ds = prepared.dataset
    entry = runtime.bundle.spec["grids"][phase]
    days = np.arange(np.datetime64(entry["issue_start"], "D"),
                     np.datetime64(entry["issue_stop"], "D"))
    mask = ds["input_available"].copy()
    _daily_calendar(ds, mask, days)
    model = runtime.load_frozen(model_path, family, expected_sha256=model_sha256)
    expected = runtime.predict(model, prepared)
    started = time.monotonic()
    cache = extract(model, prepared.inputs, ds, feedback_family, expected,
        common_count=len(ds["issue"]), latest_fit_maturity=latest_fit_maturity, guard=guard)
    identity = dict(model_sha256=model_sha256, latest_fit_maturity=latest_fit_maturity,
        extraction_seconds=time.monotonic() - started, rows=len(ds["issue"]),
        issued=mask.sum(axis=0).tolist(), full_daily_calendar_days=len(days),
        saved_model_prediction_recovered_bitwise=True)
    return ds, cache, mask, days, identity


def _compact(result):
    return {key:value for key, value in result.items() if key not in
            ("prediction", "final_state", "trace", "multiplier", "support_at_issue")}


def run_mature_stages(dataset, cache, feedback_family, *, adaptation,
                      calibration, seed, issued_mask, event_days, guard=None):
    """Reproduce the original four stages under explicit update/calibration specs."""
    if not isinstance(adaptation, ScaledNonlinearSpec) or not isinstance(calibration, AdaptationSpec):
        raise ValueError("Declare both nonlinear adaptation and point calibration")
    issued_mask, event_days = _daily_calendar(dataset, issued_mask, event_days)
    frozen = decode_Q(dataset, cache["raw"], cache["threshold"])
    frozen[~issued_mask] = np.nan
    adapted = stream(dataset, cache, feedback_family, adaptation, seed,
        issued_mask=issued_mask, event_days=event_days, guard=guard)
    calibrated = calibrate(dataset, frozen, calibration,
        issued_mask=issued_mask, event_days=event_days, guard=guard)
    full = calibrate(dataset, adapted["prediction"], calibration,
        issued_mask=issued_mask, event_days=event_days, guard=guard)
    if not adapted["released_rows_by_lead"] == full["released_rows_by_lead"] == calibrated["released_rows_by_lead"]:
        raise ValueError("All four states must follow the same observed arrivals")
    predictions = dict(frozen=frozen, calibrated=calibrated["prediction"],
        adapted=adapted["prediction"], adapted_calibrated=full["prediction"])
    state = {"head_" + key:value for key, value in adapted["final_state"].items()}
    state.update({"frozen_calibration_" + key:value for key, value in calibrated["final_state"].items()})
    state.update({"adapted_calibration_" + key:value for key, value in full["final_state"].items()})
    contract = dict(head=_compact(adapted), frozen_calibration=_compact(calibrated),
                    updated_calibration=_compact(full))
    return predictions, state, adapted["trace"], contract


def aggregate_mature_stages(dataset, predictions, *, specification,
                           issued_mask, event_days, fallback=False, guard=None):
    """Preserve the fixed stage order, including the declared ordinary fallback."""
    if (set(predictions) != set(STAGES) or not isinstance(specification, ForecastStateSpec)
            or not isinstance(fallback, bool)):
        raise ValueError("Provide the four named states and an explicit aggregation rule")
    issued_mask, event_days = _daily_calendar(dataset, issued_mask, event_days)
    points = dict(predictions)
    if fallback:
        points["adapted"] = points["frozen"].copy()
        points["adapted_calibrated"] = points["calibrated"].copy()
    result = aggregate(dataset, np.stack([points[key] for key in STAGES], axis=2),
        specification, issued_mask=issued_mask, event_days=event_days, guard=guard)
    return dict(points, S=result["prediction"]), result
