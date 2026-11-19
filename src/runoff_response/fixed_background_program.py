"""Fixed development comparisons and full-grid reporting for continuation."""
from copy import deepcopy

import numpy as np
import torch

from .fixed_background_continuation import basin_lead_weights, decoded_point, risk_terms
from .fixed_background_diagnostics import point_metrics


CONDITIONS = (
    dict(name="C_full_all", family="conditional_C", objective="full", scope="all", learning_rate=.0001),
    dict(name="C_isolated_all", family="conditional_C", objective="isolated", scope="all", learning_rate=.0001),
    dict(name="C_full_readout", family="conditional_C", objective="full", scope="readout", learning_rate=.0001),
    dict(name="R_full_all", family="projected_point_R", objective="full", scope="all", learning_rate=.003 / 10.),
    dict(name="Z_full_all", family="projected_point_Z", objective="full", scope="all", learning_rate=.003 / 10.),
)
MAX_EPOCHS = 8
SHUFFLE_SEED = 20261028


def finite_contract():
    return dict(format="fixed_background_finite_development_v1", conditions=deepcopy(list(CONDITIONS)),
        maximum_extra_epochs=MAX_EPOCHS, zero_update_retained=True, rho=1.,
        weight_decay=.0001, shuffle_seed=SHUFFLE_SEED, batch_size=128, member_clip_norm=1.,
        training_dropout=False, optimizer_initialization="fresh_per_member_AdamW",
        prediction_state="F", target_start="2000-01-01", target_stop="2008-01-01",
        selection_issue_start="2008-01-02", selection_issue_stop="2009-01-01",
        criterion="fixed_history_scale_macro_mse_v1", tie_rule="earliest_extra_epoch",
        source_role="previously_used_early_development_data", new_independent_confirmation=False)


def validate_cached_phase(prepared, cache, expected_identities, identity_function):
    ds = prepared.dataset
    n = len(ds["y"])
    for key in ("issue", "target_date", "site_index"):
        if (identity_function(ds[key]) != expected_identities[key]
                or not np.array_equal(ds[key], cache[key])):
            raise ValueError(f"Cached background is misaligned at {key}")
    if (cache["background"].dtype != np.float64 or cache["background"].shape != (2, n, 2)
            or not np.isfinite(cache["background"]).all() or (cache["background"] < 0).any()
            or cache["valid"].shape != (n, 2) or cache["valid"].dtype != bool):
        raise ValueError("The fixed background and its scoring support changed")
    points = cache[prepared.family]
    if (points.dtype != np.float64 or points.shape != (3, n, 2)
            or not np.isfinite(points).all() or (points < 0).any()):
        raise ValueError("The fixed initial member predictions changed")


def evaluate_regional(models, prepared, background, initial_points, valid, guard, *,
                      minimum_per_basin, objective):
    """Score actual F points; selection never uses the regularization penalty."""
    ds = prepared.dataset
    points = []
    with torch.no_grad():
        for model in models:
            model.eval()
            chunks = []
            for start in range(0, len(ds["y"]), 256):
                stop = start + 256
                chunks.append(decoded_point(model, [x[start:stop] for x in prepared.inputs],
                    torch.from_numpy(ds["base"][start:stop]),
                    torch.from_numpy(ds["scale"][start:stop])).numpy())
                if start % 2048 == 0:
                    guard.check()
            points.append(np.concatenate(chunks))
        points = np.stack(points)
        safe_target = np.where(valid, ds["y"], 0.)
        terms = risk_terms(torch.from_numpy(points), torch.from_numpy(initial_points),
            torch.from_numpy(background), torch.from_numpy(safe_target), torch.from_numpy(ds["scale"]),
            objective=objective, rho=1.)
    prediction = terms["prediction"].numpy()
    weights = basin_lead_weights(ds["site_index"], valid)
    summary = point_metrics(ds, prediction, valid, minimum_per_basin)
    summary["risk_decomposition"] = {key: float(np.mean(value.numpy() * weights)) for key, value in terms.items()
        if key in ("point_risk", "full_risk", "initial_full_risk", "anchor_penalty",
                   "cross_term", "output_change_square", "member_change_disagreement", "loss_elements")}
    summary["decomposition_scope"] = "Full-grid endpoint, not minibatch-trajectory averages"
    guard.check()
    return dict(members=points, prediction=prediction, valid=valid), summary


def choose_epoch(rows):
    if len(rows) != MAX_EPOCHS + 1 or [row["epoch"] for row in rows] != list(range(MAX_EPOCHS + 1)):
        raise ValueError("Retain all nine endpoints in the predetermined comparison")
    for row in rows:
        score = row["selection"]["joint_nmse"]
        if not np.isfinite(score) or score < 0:
            raise ValueError("The shared complete-point selection score must be finite and nonnegative")
    return min(rows, key=lambda row: (row["selection"]["joint_nmse"], row["epoch"]))


def selection_change(initial, selected):
    def percent(before, after):
        return None if before == 0 else 100. * (1. - after / before)

    if (initial["criterion"] != selected["criterion"] or len(initial["by_lead"]) != 2
            or len(selected["by_lead"]) != 2
            or any(any(a[key] != b[key] for key in ("lead", "targets", "basins"))
                   for a, b in zip(initial["by_lead"], selected["by_lead"], strict=True))):
        raise ValueError("Selection criteria or basin/lead support changed")
    return dict(joint_nmse_improvement_percent=percent(initial["joint_nmse"], selected["joint_nmse"]),
        by_lead=[dict(lead=a["lead"], **{key + "_improvement_percent": percent(a[key], b[key])
                 for key in ("macro_nmse", "macro_mse", "macro_mae")})
                 for a, b in zip(initial["by_lead"], selected["by_lead"], strict=True)],
        evidence_role="Reused 2008 development selection, not an unbiased improvement estimate")
