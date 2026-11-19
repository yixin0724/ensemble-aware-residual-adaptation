"""Bind the unchanged zero-safe metric to an explicit new effective cohort."""
from contextlib import contextmanager
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.io import read_json, source_record, verify_records
from runoff_response.zero_safe_basin_score import CRITERION, joint_basin_score, select_by_lead
from background_risk_confirmation_inputs_v1 import validate_cohort

FORMAT = "background_risk_confirmation_metric_v1"


def verify_policy(policy, root):
    if (policy.get("format") != FORMAT or policy.get("criterion") != CRITERION
            or policy.get("all_effective_basins_retained") is not True
            or policy.get("epoch_zero_retained") is not True
            or policy.get("new_epsilon_added") is not False or "all_44_basins_retained" in policy):
        raise ValueError("Use the new-cohort metric identity and preserve legal zero errors")
    root = Path(root).resolve()
    paths = {}
    for name in ("reservation", "effective_cohort"):
        record = policy[name]
        path = root / record["path"]
        if not path.resolve().is_relative_to(root) or source_record(path, root) != record:
            raise ValueError("Metric cohort evidence changed or escaped its source root")
        paths[name] = path
    cohort = read_json(paths["effective_cohort"])
    if cohort.get("reservation") != policy["reservation"]:
        raise ValueError("The effective metric cohort belongs to another reservation")
    sites = validate_cohort(read_json(paths["reservation"]), cohort)
    if policy.get("sites") != sites:
        raise ValueError("The metric must retain exactly the effective cohort in its declared order")
    verify_records(policy["sources"], root)
    return sites


@contextmanager
def score_scope(policy, root):
    """No old 44-basin flag is used, and old modules are restored on exit."""
    sites = verify_policy(policy, root)
    from runoff_response import (prepared_fusion_study, prepared_mixed_study,
        prepared_point_program, prepared_residual_runtime, prepared_tree_runtime)
    bindings = [(module, "joint_basin_score", joint_basin_score) for module in
        (prepared_residual_runtime, prepared_mixed_study, prepared_tree_runtime)]
    bindings += [(module, "select_by_lead", select_by_lead) for module in
        (prepared_point_program, prepared_mixed_study, prepared_tree_runtime, prepared_fusion_study)]
    previous = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    try:
        for module, name, function in bindings:
            setattr(module, name, function)
        yield dict(criterion=CRITERION, sites=sites)
    finally:
        for module, name, function in previous:
            setattr(module, name, function)
