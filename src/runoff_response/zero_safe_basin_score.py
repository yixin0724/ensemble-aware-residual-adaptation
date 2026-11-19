"""Equal-basin squared error with a fixed, positive historical loss scale.

Zero forecast error is valid. Each basin is divided by its own legal target
count before averaging. This is not NSE, and it never uses evaluation-period
observation variance or inserts an epsilon into a logarithm.
"""
from contextlib import contextmanager
from copy import deepcopy

import numpy as np

from .prepared_point_program import _mask, _names, _point, mature_score_mask


CRITERION = "fixed_history_scale_macro_mse_v1"


def joint_basin_score(dataset, prediction, mask, *, minimum_per_basin):
    y = np.asarray(dataset["y"])
    prediction, mask = np.asarray(prediction), np.asarray(mask)
    scale, sites = np.asarray(dataset["scale"]), np.asarray(dataset["site_index"])
    if (type(minimum_per_basin) is not int or minimum_per_basin < 1
            or prediction.ndim != 2 or prediction.shape[1] != 2
            or prediction.shape != y.shape or mask.shape != y.shape
            or mask.dtype != bool or scale.shape != y.shape
            or sites.shape != (len(y),) or sites.dtype.kind not in "iu" or not len(y)):
        raise ValueError("Declare aligned two-lead data and minimum basin support")
    basins = np.unique(sites)
    if not np.array_equal(basins, np.arange(len(basins))):
        raise ValueError("Keep the complete consecutive basin index")
    if (not np.isfinite(y[mask]).all() or (y[mask] < 0).any()
            or not np.isfinite(prediction[mask]).all() or (prediction[mask] < 0).any()
            or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Scored values and the fixed historical scale must be valid")
    by_lead, counts = [], []
    for j in (0, 1):
        values, support = [], []
        for basin in basins:
            all_rows = sites == basin
            declared = scale[all_rows, j]
            if not np.all(declared == declared[0]):
                raise ValueError("The declared historical loss scale must be fixed within basin and lead")
            take = mask[:, j] & all_rows
            n = int(take.sum())
            if n < minimum_per_basin:
                raise ValueError("A declared basin lacks the required target support")
            error = prediction[take, j] - y[take, j]
            mse = float(error @ error) / n
            value = mse / float(declared[0]) ** 2
            if not np.isfinite(value) or value < 0:
                raise ValueError("Squared error must be finite and nonnegative")
            values.append(value)
            support.append(n)
        by_lead.append(float(np.mean(values)))
        counts.append(support)
    return dict(by_lead=by_lead, joint=float(np.mean(by_lead)), counts=counts,
                criterion=CRITERION)


def select_by_lead(dataset, points, menus, *, issued_mask, calendar, basin_count,
                   minimum_per_basin, guard=None):
    mask = _mask(issued_mask)
    valid = mature_score_mask(dataset, mask, **calendar)
    sites = np.asarray(dataset["site_index"])
    if (type(basin_count) is not int or basin_count < 2
            or type(minimum_per_basin) is not int or minimum_per_basin < 1
            or sites.shape != (len(mask),) or sites.dtype.kind not in "iu"
            or not np.array_equal(np.unique(sites), np.arange(basin_count)) or not menus):
        raise ValueError("Declare complete indexed basin support and a selection menu")
    for menu in menus.values():
        names = _names(menu)
        if len(names) != len(set(names)) or not set(names) <= set(points):
            raise ValueError("Menus must contain unique available candidates")
    scores = {}
    for name in dict.fromkeys(name for menu in menus.values() for name in menu):
        point = _point(points[name], mask)
        scores[name] = joint_basin_score(dataset, point, valid, minimum_per_basin=minimum_per_basin)
        if guard is not None:
            guard.check()
    selected = {label: [min(menu, key=lambda name: scores[name]["by_lead"][j]) for j in (0, 1)]
                for label, menu in menus.items()}
    return dict(selected=selected, scores=scores, scored_by_lead=valid.sum(axis=0).tolist(),
        calendar=deepcopy(calendar), criterion=CRITERION,
        tie_rule="first in declared menu order")


@contextmanager
def score_scope(policy):
    """Bind the explicit policy in one isolated worker, preserving old files.

    Old studies retain their original module functions after the context exits.
    The caller must verify the policy's source identity in its new configuration.
    This context grants no fitting or later-input permission.
    """
    if (policy.get("format") != "nine_network_zero_error_amendment_v1"
            or policy.get("criterion") != CRITERION
            or policy.get("all_44_basins_retained") is not True
            or policy.get("epoch_zero_retained") is not True
            or policy.get("new_epsilon_added") is not False):
        raise ValueError("An explicit consistent zero-error policy is required")
    from . import (prepared_fusion_study, prepared_mixed_study,
                   prepared_point_program, prepared_residual_runtime,
                   prepared_tree_runtime)
    bindings = [(module, "joint_basin_score", joint_basin_score) for module in (
        prepared_residual_runtime, prepared_mixed_study, prepared_tree_runtime)]
    bindings += [(module, "select_by_lead", select_by_lead) for module in (
        prepared_point_program, prepared_mixed_study, prepared_tree_runtime, prepared_fusion_study)]
    previous = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    try:
        for module, name, function in bindings:
            setattr(module, name, function)
        yield dict(criterion=CRITERION,
            bindings=[module.__name__ + "." + name for module, name, _ in bindings])
    finally:
        for module, name, function in previous:
            setattr(module, name, function)
