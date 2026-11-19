"""New-cohort point programme with rates derived from early regional choices.

Version 1 is retained as the reviewed draft. The graph is unchanged; this
revision corrects the adaptation menu before reading any new observations.
"""
from copy import deepcopy
import math

import background_risk_confirmation_program_v1 as draft_graph

FROZEN_PREFIX = draft_graph.FROZEN_PREFIX
ADAPTED_GROUPS = draft_graph.ADAPTED_GROUPS
leaf_dependencies = draft_graph.leaf_dependencies
validate_ordinary_inputs = draft_graph.validate_ordinary_inputs
OWN_RATE = "one_tenth_original_selected_rate"
COMMON_RATE = "same_rate_as_C_readout"
RATE_FAMILIES = ("conditional_C", "projected_point_R", "projected_point_Z")


def adaptation_conditions():
    """Declare rules, not old-cohort selected absolute values."""
    conditions = [
        dict(name="C_full", family="conditional_C", objective="full", scope="readout", learning_rate_rule=OWN_RATE, rho=1.),
        dict(name="C_isolated", family="conditional_C", objective="isolated", scope="readout", learning_rate_rule=OWN_RATE, rho=1.),
        dict(name="C_rho0", family="conditional_C", objective="full", scope="readout", learning_rate_rule=OWN_RATE, rho=0.),
    ]
    for label in ("R", "Z"):
        for scope in ("readout", "all"):
            for rate_label, rule in (("own", OWN_RATE), ("common", COMMON_RATE)):
                for rho in (1., 0.):
                    conditions.append(dict(name=f"{label}_{scope}_{rate_label}_rho{int(rho)}",
                        family=f"projected_point_{label}", objective="full", scope=scope,
                        learning_rate_rule=rule, rho=rho))
    return conditions


def resolve_conditions(selected_regional_learning_rates):
    """Resolve only after legal early selection; retain native division by 10."""
    if set(selected_regional_learning_rates) != set(RATE_FAMILIES):
        raise ValueError("Supply the three named C/R/Z early selected regional rates")
    rates = dict(selected_regional_learning_rates)
    for family, value in rates.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid selected regional learning rate: {family}")
    result = adaptation_conditions()
    for condition in result:
        family = condition["family"] if condition["learning_rate_rule"] == OWN_RATE else "conditional_C"
        condition.update(learning_rate=rates[family] / 10., rate_source_family=family,
                         rate_source_regional_learning_rate=rates[family])
    return result


def build(seeds):
    specification = deepcopy(draft_graph.build(seeds))
    specification.update(adaptation_conditions=adaptation_conditions(),
        programme_revision="background_risk_confirmation_program_v2",
        learning_rate_resolution="early selected regional rate / 10, or the same derived C rate",
        ordinary_rate_rule_order=[OWN_RATE, COMMON_RATE],
        coincident_rate_rules="Keep both named entries and disclose numerical coincidence; do not claim independent methods",
        undeclared_absolute_adaptation_rates=False)
    validate_ordinary_inputs(specification)
    return specification
