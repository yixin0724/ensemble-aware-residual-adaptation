"""Exact numerical comparison with explicitly identified run metadata.

Paths and wall-clock times are not learned values. Model tensors, optimizer
state, RNGs, dates, masks, selection decisions, and scientific tables are.
These helpers never choose a tolerance from an observed discrepancy.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch


def exact_tree(left, right, *, location="root", counts=None):
    """Compare nested saved values, including tensor/array dtypes and shapes."""
    if counts is None:
        counts = dict(arrays=0, array_elements=0, scalars=0)
    if torch.is_tensor(left):
        if (not torch.is_tensor(right) or left.dtype != right.dtype
                or left.shape != right.shape or not torch.equal(left, right)):
            raise AssertionError(f"Tensor mismatch at {location}")
        counts["arrays"] += 1
        counts["array_elements"] += left.numel()
    elif isinstance(left, np.ndarray):
        if not isinstance(right, np.ndarray) or left.dtype != right.dtype or left.shape != right.shape:
            raise AssertionError(f"Array schema mismatch at {location}")
        try:
            np.testing.assert_array_equal(left, right, strict=True)
        except AssertionError as error:
            raise AssertionError(f"Array values differ at {location}: {str(error)[:500]}") from error
        counts["arrays"] += 1
        counts["array_elements"] += left.size
    elif isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise AssertionError(f"Mapping keys differ at {location}")
        for key in left:
            exact_tree(left[key], right[key], location=f"{location}.{key}", counts=counts)
    elif isinstance(left, (list, tuple)):
        if type(left) is not type(right) or len(left) != len(right):
            raise AssertionError(f"Sequence schema mismatch at {location}")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            exact_tree(a, b, location=f"{location}[{index}]", counts=counts)
    else:
        if type(left) is not type(right) or left != right:
            raise AssertionError(f"Scalar mismatch at {location}: {left!r} != {right!r}")
        counts["scalars"] += 1
    return counts


def fitting_curve(rows):
    """Remove only recorded epoch duration; keep losses, rates, and gradients."""
    if not isinstance(rows, list):
        raise ValueError("A fitting curve must be an explicit row list")
    result = []
    for value in rows:
        row = deepcopy(value)
        if "epoch_seconds" in row:
            seconds = row.pop("epoch_seconds")
            if not np.isfinite(seconds) or seconds < 0:
                raise ValueError("Invalid recorded fitting duration")
        result.append(row)
    return result


def bundle_contract(spec):
    """Numerical/task semantics without directory/hash and study-role metadata.

    Actual referenced bytes are checked separately by the audit reader. Keeping
    calendar fields here prevents relocation from hiding a phase-boundary change.
    """
    if set(spec) != {"format", "contract", "sites", "study_role", "training", "scales", "grids"}:
        raise ValueError("Unexpected prepared-bundle schema needs explicit review")
    result = deepcopy(spec)
    result.pop("study_role")
    for section in [result["training"], result["scales"], *result["grids"].values()]:
        if not {"directory", "manifest_sha256"} <= set(section):
            raise ValueError("A relocated input section lacks a bound manifest")
        section.pop("directory")
        section.pop("manifest_sha256")
    return result


def training_state_contract(payload):
    """Preserve all learning state and normalize only the explicit input bundle."""
    if not isinstance(payload, dict) or "input_specification" not in payload:
        raise ValueError("Expected a prepared training-state checkpoint")
    value = dict(payload)
    value["input_specification"] = bundle_contract(payload["input_specification"])
    return value


def pair_scientific_jobs(new_jobs, original_jobs):
    """Keep all 164 scientific actions, with the documented statistics alias."""
    early = ["raw", "history", "early-training", "supplement", "assemble", "scales",
             "selection-grid", "early-bundle"]
    if (len(new_jobs) != len(original_jobs) + 9
            or [(j.get("kind"), j.get("action")) for j in new_jobs[:8]] != [("inputs", a) for a in early]
            or (new_jobs[8].get("kind"), new_jobs[8].get("action")) != ("configuration", "configure")):
        raise ValueError("The complete raw-input/configuration prefix changed")
    result = []
    keys = ("kind", "action", "family", "recipe", "seed", "phase", "lead", "role")
    for index, (new, old) in enumerate(zip(new_jobs[9:], original_jobs, strict=True), 10):
        a, b = ({k: j.get(k) for k in keys} for j in (new, old))
        if b["kind"] == "analysis" and b["action"] == "complete-statistics":
            b["action"] = "statistics"
        if a != b:
            raise ValueError(f"Scientific action {index} changed: {a} != {b}")
        result.append((index, new, old))
    return result


def selected_fields(value, fields):
    missing = set(fields) - set(value)
    if missing:
        raise ValueError(f"Required scientific fields are missing: {sorted(missing)}")
    return {key: value[key] for key in fields}


def json_artifact_contract(relative, value):
    """Compare known science files; list execution-only files explicitly.

    None means the file is execution metadata, whose identity is still checked.
    Unknown JSON files stop the audit instead of being silently discarded.
    """
    path = Path(relative)
    name = path.name
    if name in ("progress.json", "overlap-checks.json", "report.json",
                "repeat-verification.json", "input-lock.json", "recovery-import.json"):
        return None
    if name == "predictions-sealed.json":
        return selected_fields(value, ("selection_changed",))
    if name == "job.json":
        return selected_fields(value, ("job",))
    if name == "curve.json":
        return fitting_curve(value)
    if path.parts[0] == "epoch-rows":
        return dict(epoch=value["epoch"], row=fitting_curve([value["row"]])[0],
                    checkpoint_kinds=sorted(value["checkpoint"]) if value["checkpoint"] is not None else None)
    if path.parts[0] == "recovery":
        return dict(job=value["job"], epoch=value["epoch"], curve=fitting_curve(value["curve"]),
                    checkpoint_epochs=sorted(value["checkpoints"], key=int))
    if name == "cache.json" or name.startswith("cache-s"):
        result = dict(value)
        seconds = result.pop("extraction_seconds")
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid cache extraction time")
        return result
    if name == "program-lock.json":
        return selected_fields(value, ("format", "program", "program_sha256",
                                       "training_mature_through", "selection_mature_through"))
    if name in {"model-choice.json", "checkpoint-scores.json", "feedback-scores.json", "state-scores.json",
                "adequacy.json", "iteration-choices.json", "calibration.json", "choices.json", "scores.json",
                "trace.json", "aggregate-trace.json", "contract.json", "aggregate-contract.json",
                "basin-scores.json", "slice-exclusions.json", "system-summary.json", "comparisons.json",
                "independent-sse.json", "uncertainty.json"}:
        return value
    raise ValueError(f"Unclassified scientific JSON output: {relative}")
