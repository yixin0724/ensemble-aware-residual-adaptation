"""Bind every frozen ordinary counterpart to actual neural and tree F leaves.

Earlier drafts recognized the tree '|S' delimiter but not the existing neural
'_s<seed>_S' convention. Keep those drafts immutable and correct the actual
graph before any new-cohort scientific run. Adaptation conditions are unchanged.
"""
from copy import deepcopy

import background_risk_confirmation_program_v2 as previous
import nine_network_program_v1 as base
from runoff_response.prepared_point_program import validate_program

FROZEN_PREFIX = previous.FROZEN_PREFIX
ADAPTED_GROUPS = previous.ADAPTED_GROUPS
leaf_dependencies = previous.leaf_dependencies
OWN_RATE, COMMON_RATE = previous.OWN_RATE, previous.COMMON_RATE
RATE_FAMILIES = previous.RATE_FAMILIES
adaptation_conditions = previous.adaptation_conditions
resolve_conditions = previous.resolve_conditions


def frozen_input_translation(inputs):
    inputs = list(inputs)
    result = {}
    for name in inputs:
        if name.endswith("|S") or name.endswith("_S"):
            target = name[:-1]+"F"
            if target not in inputs:
                raise ValueError("A declared feedback member lacks its actual frozen counterpart")
            result[name] = target
        else:
            result[name] = name
    return result


def validate_ordinary_inputs(specification):
    graph = specification["composition"]
    dependencies = leaf_dependencies(graph)
    names = specification["menus"]["selected_strong_ordinary"]
    if not names or len(names) != len(set(names)) or not set(names) <= set(graph["outputs"]):
        raise ValueError("Retain unique and explicitly available ordinary candidate names")
    prohibited = {name for name in graph["inputs"] if name.startswith(("conditional_C_s", "C_tree|", "BR_C_"))}
    if any(dependencies[name] & prohibited for name in names):
        raise ValueError("A declared ordinary endpoint depends on an actual C source")
    for name in specification["frozen_translation"].values():
        if any(leaf.endswith("_S") or leaf.endswith("|S") for leaf in dependencies[name]):
            raise ValueError("A frozen ordinary endpoint still depends on a feedback S leaf")
    return {name: sorted(dependencies[name]) for name in names}


def build(seeds):
    result = deepcopy(previous.build(seeds))
    original = base.build(seeds)
    translation = frozen_input_translation(original["composition"]["inputs"])
    by_name = {node["name"]: node for node in result["composition"]["nodes"]}
    for node in original["composition"]["nodes"]:
        frozen = by_name[FROZEN_PREFIX+node["name"]]
        frozen["inputs"] = [translation[name] for name in node["inputs"]]
        translation[node["name"]] = frozen["name"]
    expected = {name: translation[name] for name in original["menus"]["selected_strong_ordinary"]}
    if result["frozen_translation"] != expected:
        raise ValueError("Do not change the declared ordinary menu while correcting its input wiring")
    result.update(programme_revision="background_risk_confirmation_program_v3",
        frozen_neural_and_tree_inputs="Every _s<seed>_S or |S leaf maps to its existing F counterpart",
        ordinary_source_policy="No transitive conditional_C_s<seed>, C_tree or BR_C source")
    validate_program(result["composition"])
    validate_ordinary_inputs(result)
    return result
