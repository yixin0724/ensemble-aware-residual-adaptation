"""Phase-explicit continuation, bias and mature feedback for the new study.

The model loss and feedback kernels are unchanged. This adapter does not own a
dataset location or authorize access to later observations; its caller must
verify source identities and the common seal before constructing a later bundle.
"""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.fixed_background_continuation import basin_lead_weights, decoded_point, mean_three, risk_terms
from runoff_response.fixed_background_diagnostics import point_metrics
from runoff_response.fixed_background_training import FixedBackgroundTrainer
from runoff_response.forecast_state_aggregation import ForecastStateSpec
from runoff_response.io import source_record
from runoff_response.occurrence_adaptation import AdaptationSpec
from runoff_response.prepared_feedback_runtime import prepare_feedback_cache, run_mature_stages, aggregate_mature_stages
from runoff_response.scaled_nonlinear_readout import ScaledNonlinearSpec

IDENTITY = ("issue", "target_date", "site_index")
FIT_BOUNDS = {
    "train": dict(target_start="2000-01-01", target_stop="2008-01-01", mature_through="2008-01-02"),
    "refit": dict(target_start="2000-01-01", target_stop="2009-01-01", mature_through="2009-01-02"),
}
GRID_BOUNDS = {
    "selection": dict(issue_start="2008-01-02", issue_stop="2009-01-01", observed_target_stop="2009-01-01"),
    "development": dict(issue_start="2009-01-02", issue_stop="2015-01-01", observed_target_stop="2015-01-01"),
}
BIAS_RULES = (
    dict(name="zero", grouping="zero", rho=0.),
    dict(name="global_rho1", grouping="global", rho=1.),
    dict(name="global_rho0", grouping="global", rho=0.),
    dict(name="basin_rho1", grouping="basin", rho=1.),
    dict(name="basin_rho0", grouping="basin", rho=0.),
)


def validate_fitting(prepared, phase):
    if phase not in FIT_BOUNDS or prepared.phase != phase:
        raise ValueError("Only the explicitly named train/refit phase may fit a model")
    ds, rule = prepared.dataset, FIT_BOUNDS[phase]
    n = len(ds["y"])
    dates = ds["target_date"]
    sites = np.unique(ds["site_index"])
    if (not n or dates.shape != (n, 2) or dates.dtype.kind != "M" or np.isnat(dates).any()
            or dates.min() < np.datetime64(rule["target_start"])
            or dates.max() >= np.datetime64(rule["target_stop"])
            or (dates + np.timedelta64(2, "D")).max() > np.datetime64(rule["mature_through"])
            or not np.isfinite(ds["y"]).all() or (ds["y"] < 0).any()
            or not np.array_equal(sites, np.arange(len(sites)))
            or ds["scale"].shape != (n, 2) or ds["scale"].dtype != np.float64
            or not np.isfinite(ds["scale"]).all() or (ds["scale"] <= 0).any()):
        raise ValueError("Fitting inputs violate their complete cohort or early maturity boundary")
    return dict(phase=phase, rows=n, **rule,
        actual_latest_target=str(dates.max()), actual_latest_maturity=str((dates + np.timedelta64(2, "D")).max()))


def validate_prediction_phase(runtime, phase, latest_fit_maturity):
    """Check the declaration before prepare() opens a prediction grid."""
    if phase not in GRID_BOUNDS or phase not in runtime.bundle.spec.get("grids", {}):
        raise ValueError("Use a declared selection/development grid")
    entry, expected = runtime.bundle.spec["grids"][phase], GRID_BOUNDS[phase]
    if any(entry.get(key) != value for key, value in expected.items()):
        raise ValueError("The requested prediction calendar is outside the fixed protocol")
    latest = np.datetime64(latest_fit_maturity, "D")
    if np.isnat(latest) or latest > np.datetime64(entry["issue_start"], "D"):
        raise ValueError("The fitted model is not mature by the first prediction issue")
    return expected


class ConfirmationTrainer(FixedBackgroundTrainer):
    """Keep the exact optimizer arithmetic with explicit train/refit contracts."""
    def __init__(self, models, prepared, condition, *, maximum_extra_epochs):
        phase = validate_fitting(prepared, prepared.phase)
        if type(maximum_extra_epochs) is not int or not 0 <= maximum_extra_epochs <= 8:
            raise ValueError("Keep the predeclared zero-to-eight continuation extent")
        if prepared.family != condition["family"]:
            raise ValueError("Continuation condition and prepared model family differ")
        super().__init__(models, family=condition["family"], data_fingerprint=prepared.fingerprint(),
            objective=condition["objective"], scope=condition["scope"], learning_rate=condition["learning_rate"],
            weight_decay=.0001, rho=condition["rho"], seed=20261028)
        self.contract.update(fitting_calendar=phase, maximum_extra_epochs=maximum_extra_epochs,
                             confirmation_condition=deepcopy(condition))

    def train_epoch(self, prepared, background, weights, guard):
        phase = self.contract["fitting_calendar"]["phase"]
        actual = validate_fitting(prepared, phase)
        if (actual != self.contract["fitting_calendar"] or prepared.family != self.contract["family"]
                or self.completed_epochs >= self.contract["maximum_extra_epochs"]):
            raise ValueError("Do not change the fit calendar, family or fixed continuation length")
        ds, n = prepared.dataset, len(prepared.dataset["y"])
        if (background.shape != (2, n, 2) or background.dtype != np.float64
                or not np.isfinite(background).all() or (background < 0).any()
                or weights.shape != (n, 2) or weights.dtype != np.float64):
            raise ValueError("Keep aligned complete background points and basin/lead weights")
        expected = basin_lead_weights(ds["site_index"], np.ones((n, 2), dtype=bool))
        np.testing.assert_array_equal(weights, expected, strict=True)
        order = self.rng.permutation(n)
        sums, clipped, maxima, batches = {}, np.zeros(3, dtype=np.int64), np.zeros(3), 0
        for start in range(0, n, 128):
            take = order[start:start + 128]
            result = self.step_batch([x[take] for x in prepared.inputs],
                torch.from_numpy(ds["base"][take]), torch.from_numpy(ds["scale"][take]),
                torch.from_numpy(ds["y"][take]), torch.from_numpy(background[:, take]), torch.from_numpy(weights[take]))
            for key in ("loss_elements", "point_risk", "full_risk", "anchor_penalty",
                        "cross_term", "output_change_square", "member_change_disagreement"):
                sums[key] = sums.get(key, 0.) + result[key] * len(take)
            clipped += result["member_clipped"]
            maxima = np.maximum(maxima, result["member_gradient_norms"])
            batches += 1
            if start % 1024 == 0:
                guard.check()
        self.completed_epochs += 1
        if any(p.grad is not None for model in self.initial_models for p in model.parameters()):
            raise AssertionError("The frozen initial models received gradients")
        guard.check()
        return dict(fitting_phase=phase, completed_epoch=self.completed_epochs, rows=n, batches=batches,
            optimizer_steps_per_member=self.optimizer_steps_per_member,
            trajectory_average={k:v/n for k,v in sums.items()}, member_clipped_batches=clipped.tolist(),
            member_maximum_gradient_norm=maxima.tolist(),
            scope="Minibatch trajectory, not the final endpoint risk")


def decoded_grid(model, prepared, guard):
    chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(prepared.dataset["y"]), 256):
            stop = start + 256
            chunks.append(decoded_point(model, [x[start:stop] for x in prepared.inputs],
                torch.from_numpy(prepared.dataset["base"][start:stop]),
                torch.from_numpy(prepared.dataset["scale"][start:stop])).numpy())
            if start % 2048 == 0:
                guard.check()
    return np.concatenate(chunks)


def complete_point(members, background):
    if (members.ndim != 3 or members.shape[0] != 3 or members.shape[2] != 2
            or background.shape != (2, members.shape[1], 2)
            or members.dtype != np.float64 or background.dtype != np.float64):
        raise ValueError("Use three complete family points and two fixed family means")
    return ((mean_three(members) + background[0]) + background[1]) / 3.


def evaluate_models(models, prepared, background, initial_members, valid, condition, minimum, guard):
    members = np.stack([decoded_grid(model, prepared, guard) for model in models])
    ds = prepared.dataset
    safe_y = np.where(valid, ds["y"], 0.)
    terms = risk_terms(torch.from_numpy(members), torch.from_numpy(initial_members),
        torch.from_numpy(background), torch.from_numpy(safe_y), torch.from_numpy(ds["scale"]),
        objective=condition["objective"], rho=condition["rho"])
    prediction = terms["prediction"].numpy()
    np.testing.assert_array_equal(prediction, complete_point(members, background), strict=True)
    weights = basin_lead_weights(ds["site_index"], valid)
    summary = point_metrics(ds, prediction, valid, minimum)
    summary["risk_decomposition"] = {key:float(np.mean(value.numpy() * weights)) for key,value in terms.items()
        if key in ("point_risk", "full_risk", "initial_full_risk", "anchor_penalty", "cross_term",
                   "output_change_square", "member_change_disagreement", "loss_elements")}
    return dict(members=members, prediction=prediction, valid=valid), summary


def select_exports(condition_rows, conditions, maximum_extra_epochs=8):
    """Keep matched C controls and independently selected ordinary controls."""
    if set(condition_rows) != {c["name"] for c in conditions}:
        raise ValueError("All declared continuation trajectories are required")
    chosen = {}
    for condition in conditions:
        rows = condition_rows[condition["name"]]
        if [r["epoch"] for r in rows] != list(range(maximum_extra_epochs+1)):
            raise ValueError("Every trajectory must retain all endpoints including zero")
        if any(not np.isfinite(r["selection"]["joint_nmse"]) or r["selection"]["joint_nmse"] < 0 for r in rows):
            raise ValueError("The early F score must be finite and zero-safe")
        chosen[condition["name"]] = min(rows, key=lambda r:(r["selection"]["joint_nmse"], r["epoch"]))
    c_epoch = chosen["C_full"]["epoch"]
    result = dict(C_full=dict(condition="C_full", epoch=c_epoch),
        C_isolated_matched=dict(condition="C_isolated", epoch=c_epoch),
        C_isolated_selected=dict(condition="C_isolated", epoch=chosen["C_isolated"]["epoch"]),
        C_rho0_matched=dict(condition="C_rho0", epoch=c_epoch))
    for letter in ("R", "Z"):
        candidates = [c for c in conditions if c["family"] == f"projected_point_{letter}"]
        selected = min(enumerate(candidates), key=lambda x:(chosen[x[1]["name"]]["selection"]["joint_nmse"],
                                                          chosen[x[1]["name"]]["epoch"], x[0]))[1]
        result[letter+"_adapted"] = dict(condition=selected["name"], epoch=chosen[selected["name"]]["epoch"])
    return result


def fit_bias(prepared, anchor, rule):
    calendar = validate_fitting(prepared, prepared.phase)
    if rule not in BIAS_RULES:
        raise ValueError("Use a predeclared ordinary bias rule")
    ds = prepared.dataset
    sites = np.unique(ds["site_index"])
    if anchor.shape != ds["y"].shape or not np.isfinite(anchor).all() or (anchor < 0).any():
        raise ValueError("Bias fitting needs the matching complete regional F")
    means = np.stack([np.mean((ds["y"][ds["site_index"] == site] - anchor[ds["site_index"] == site])
                    / ds["scale"][ds["site_index"] == site],axis=0) for site in sites])
    grouping, rho = rule["grouping"], rule["rho"]
    coefficients = np.zeros_like(means) if grouping == "zero" else (
        np.broadcast_to(means.mean(axis=0)/(1.+rho),means.shape).copy() if grouping == "global" else means/(1.+rho))
    return dict(rule=deepcopy(rule), fitting_calendar=calendar, coefficients_by_site=coefficients.tolist(),
                training_basin_mean_normalized_residual=means.tolist(),
                fitted_scalar_count=0 if grouping == "zero" else (2 if grouping == "global" else 2*len(sites)))


def apply_bias(dataset, anchor, parameters):
    coefficients = np.asarray(parameters["coefficients_by_site"],dtype=np.float64)
    if (coefficients.ndim != 2 or coefficients.shape[1] != 2 or not np.isfinite(coefficients).all()
            or not np.array_equal(np.unique(dataset["site_index"]),np.arange(len(coefficients)))
            or anchor.shape != dataset["scale"].shape or anchor.dtype != np.float64):
        raise ValueError("Apply fixed coefficients on the same complete basin/lead coordinates")
    if parameters["rule"]["grouping"] == "zero":
        if coefficients.any():
            raise ValueError("The zero control must preserve its exact starting prediction")
        return anchor.copy()
    return np.maximum(anchor+dataset["scale"]*coefficients[dataset["site_index"]],0.)


def feedback_member(runtime, phase, family, model_record, latest_fit_maturity, config,
                    selection, seed, root, guard):
    validate_prediction_phase(runtime, phase, latest_fit_maturity)
    model_path = Path(root) / model_record["path"]
    if source_record(model_path, root) != model_record:
        raise ValueError("The exported continuation model changed")
    recipe, state_rule = selection["feedback_recipe"], selection["state_rule"]
    actual = next(iter(config["adaptations"])) if recipe == "fallback" else recipe
    if actual not in config["adaptations"] or state_rule not in config["state_rules"]:
        raise ValueError("Retain the base family's early selected feedback programme")
    feedback = config["families"][family]["feedback_family"]
    ds, cache, issued, days, identity = prepare_feedback_cache(runtime, phase, family,
        feedback_family=feedback, model_path=model_path, model_sha256=model_record["sha256"],
        latest_fit_maturity=latest_fit_maturity, guard=guard)
    points, state, trace, contract = run_mature_stages(ds, cache, feedback,
        adaptation=ScaledNonlinearSpec(**config["adaptations"][actual]),
        calibration=AdaptationSpec(**config["calibration"]), seed=seed,
        issued_mask=issued, event_days=days, guard=guard)
    del cache
    combined, aggregation = aggregate_mature_stages(ds, points,
        specification=ForecastStateSpec(**config["state_rules"][state_rule]),
        issued_mask=issued, event_days=days, fallback=recipe == "fallback", guard=guard)
    return dict(predictions=combined, head_state=state, head_trace=trace, head_contract=contract,
        aggregation=aggregation, cache_identity=identity, identity={k:ds[k] for k in IDENTITY},
        issued=issued, phase=phase, latest_fit_maturity=latest_fit_maturity)
