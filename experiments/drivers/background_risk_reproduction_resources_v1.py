"""Resource declarations for a fresh replay, separate from its scientific recipe."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.execution import ExecutionBudget
from runoff_response.io import ResourceGuard

FORMAT = "background_risk_reproduction_resources_v1"
BUDGETS = ("neural_budget", "tree_budget", "background_budget", "analysis_budget")


def resource_spec(value, *, require_admission=False):
    if value.get("format") != FORMAT:
        raise ValueError("Declare resources for this fresh reproduction")
    maximum = value.get("maximum_stage_index")
    if type(maximum) is not int or not 1 <= maximum <= 245:
        raise ValueError("The admitted scope must name a prefix of the complete 245-stage programme")
    if value.get("memory_policy") not in ("enforce", "observe_only"):
        raise ValueError("Explicitly declare the memory policy; no implicit threshold changes")
    for name in BUDGETS:
        budget = ExecutionBudget.from_mapping(value[name])
        if budget.min_disk_gib < 20:
            raise ValueError("Keep at least 20 GiB of declared disk headroom")
        if name == "analysis_budget" and (budget.threads != 1 or budget.inter_op_threads != 1):
            raise ValueError("Retain the original serial statistics arithmetic")
    if (type(value.get("round_seconds")) is not int or value["round_seconds"] <= 0
            or type(value.get("maximum_artifact_bytes")) is not int or value["maximum_artifact_bytes"] <= 0
            or max(value[k]["job_seconds"] for k in BUDGETS) > value["round_seconds"]):
        raise ValueError("Require finite whole-scope time and disk allocations")
    if require_admission:
        estimate = value.get("estimated_scope_seconds")
        if (value.get("execution_admitted") is not True or not value.get("execution_basis")
                or not value.get("measured_environment") or isinstance(estimate, bool)
                or not isinstance(estimate, (int, float)) or not math.isfinite(estimate)
                or not 0 < estimate < value["round_seconds"]):
            raise RuntimeError("Execution requires an explicit scope, estimate, environment and execution basis")
    return value


@contextmanager
def memory_scope(policy):
    """Observe memory when declared, retaining elapsed-time and disk checks.

    This scope changes only this owned Python worker. Historical child workers
    receive the same explicit policy through their dedicated CLI wrapper.
    """
    if policy == "enforce":
        yield
        return
    if policy != "observe_only":
        raise ValueError("Unknown memory policy")
    previous = ResourceGuard.check

    def check(guard):
        maximum, minimum = guard.max_rss, guard.min_available
        guard.max_rss, guard.min_available = math.inf, 0
        try:
            return dict(previous(guard), memory_policy="observe_only")
        finally:
            guard.max_rss, guard.min_available = maximum, minimum

    ResourceGuard.check = check
    try:
        yield
    finally:
        ResourceGuard.check = previous
