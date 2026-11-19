"""Prespecified ordinary F/S opportunities and background-adaptation controls.

This builds an unselected point graph. It neither reads basin observations nor
declares a scientific programme admitted or frozen.
"""
from copy import deepcopy
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

from runoff_response.prepared_point_program import validate_program
import nine_network_program_v1 as original

FROZEN_PREFIX = "frozen__"
ADAPTED_GROUPS = (
    "C_full", "C_isolated_matched", "C_isolated_selected", "C_rho0_matched",
    "R_adapted", "Z_adapted", "C_bias", "R_bias", "Z_bias",
)


def adaptation_conditions():
    conditions = [
        dict(name="C_full", family="conditional_C", objective="full", scope="readout", learning_rate=.0001, rho=1.),
        dict(name="C_isolated", family="conditional_C", objective="isolated", scope="readout", learning_rate=.0001, rho=1.),
        dict(name="C_rho0", family="conditional_C", objective="full", scope="readout", learning_rate=.0001, rho=0.),
    ]
    for label in ("R", "Z"):
        for scope in ("readout", "all"):
            for learning_rate in (.0001, .001):
                for rho in (1., 0.):
                    conditions.append(dict(name=f"{label}_{scope}_lr{learning_rate}_rho{int(rho)}",
                        family=f"projected_point_{label}", objective="full", scope=scope,
                        learning_rate=learning_rate, rho=rho))
    return conditions


def leaf_dependencies(program):
    validate_program(program)
    result = {name: {name} for name in program["inputs"]}
    for node in program["nodes"]:
        result[node["name"]] = set().union(*(result[name] for name in node["inputs"]))
    return result


def validate_ordinary_inputs(specification):
    dependencies = leaf_dependencies(specification["composition"])
    names = specification["menus"]["selected_strong_ordinary"]
    if not names or len(names) != len(set(names)):
        raise ValueError("The ordinary menu must contain unique named candidates")
    prohibited = {name for name in specification["composition"]["inputs"]
                  if name.startswith(("conditional_C|", "C_tree|", "BR_C_"))}
    if any(dependencies[name] & prohibited for name in names):
        raise ValueError("A declared ordinary endpoint depends on a C source")
    if any(name not in specification["composition"]["outputs"] for name in names):
        raise ValueError("Every ordinary choice must be an available output")
    return {name: sorted(dependencies[name]) for name in names}


def build(seeds):
    prior = original.build(seeds)
    graph = deepcopy(prior["composition"])
    ordinary = list(prior["menus"]["selected_strong_ordinary"])
    original_nodes = deepcopy(graph["nodes"])
    translation = {name: name[:-1]+"F" if name.endswith("|S") else name for name in graph["inputs"]}
    for node in original_nodes:
        copied = deepcopy(node)
        copied["name"] = FROZEN_PREFIX + node["name"]
        copied["inputs"] = [translation[name] for name in node["inputs"]]
        graph["nodes"].append(copied)
        translation[node["name"]] = copied["name"]
    frozen_choices = [translation[name] for name in ordinary]
    graph["outputs"] = list(dict.fromkeys([*graph["outputs"], *frozen_choices]))
    new_inputs = [f"BR_{group}_{state}" for group in ADAPTED_GROUPS for state in ("S", "F")]
    graph["inputs"] += new_inputs
    graph["outputs"] += new_inputs
    new_ordinary = [f"BR_{group}_{state}" for group in ("R_adapted", "Z_adapted", "R_bias", "Z_bias")
                    for state in ("S", "F")]
    primary = "BR_C_full_S"
    result = dict(composition=graph,
        menus=dict(selected_strong_ordinary=[*ordinary, *frozen_choices, *new_ordinary]),
        report_outputs=list(dict.fromkeys([*prior["report_outputs"], *new_inputs])),
        primary=primary,
        primary_comparisons=[[primary, "selected_strong_ordinary"], [primary, "BR_C_isolated_matched_S"]],
        primary_leads=[1, 7], primary_focus=1, simultaneous_primary_comparisons=4,
        additional_input_semantics="Each BR input is already a complete nine-network F/S output; no second mixing is applied",
        ordinary_source_policy="No transitive conditional_C, C_tree or BR_C source",
        frozen_translation={name:translation[name] for name in ordinary},
        adaptation_conditions=adaptation_conditions(), maximum_extra_epochs=8,
        extra_epoch_selection="early F joint historical-scale NMSE; earlier epoch and declared condition order break ties",
        matched_controls_use_C_selected_epoch=True, no_new_observations_read=True)
    validate_program(graph)
    validate_ordinary_inputs(result)
    return result
