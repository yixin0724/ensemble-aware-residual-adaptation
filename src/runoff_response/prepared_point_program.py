"""Explicit composition and mature selection of already issued point forecasts.

Composition has no target argument. Selection and deployment availability are
separate operations; source declarations are not proof of training provenance.
"""
from copy import deepcopy
import hashlib
import json

import numpy as np

from .io import verify_records
from .issued_point_blend import blend


FORMAT = "runoff_response_point_program_v1"


def _names(values):
    if (not isinstance(values, (list, tuple)) or not values
            or any(not isinstance(name, str) or not name for name in values)):
        raise ValueError("Declare nonempty ordered names")
    return list(values)


def validate_program(program):
    if (set(program) != {"format", "inputs", "nodes", "outputs"}
            or program["format"] != FORMAT or not isinstance(program["nodes"], list)):
        raise ValueError("Declare the supported point-program format")
    inputs = _names(program["inputs"])
    if len(inputs) != len(set(inputs)):
        raise ValueError("Input names must be unique")
    known = set(inputs)
    for node in program["nodes"]:
        required = {"name", "op", "inputs"}
        if node.get("op") == "blend":
            required.add("weights")
        if set(node) != required or not isinstance(node["name"], str) or not node["name"]:
            raise ValueError("A composition node has undeclared fields")
        refs = _names(node["inputs"])
        if node["name"] in known or not set(refs) <= known:
            raise ValueError("Use unique nodes and earlier declared dependencies")
        if node["op"] == "mean":
            if len(refs) != len(set(refs)):
                raise ValueError("Mean members must be unique")
        elif node["op"] == "blend":
            weights = np.asarray(node["weights"], dtype=np.float64)
            if (len(refs) != 2 or weights.shape != (2,) or not np.isfinite(weights).all()
                    or (weights < 0).any() or (weights > 1).any()):
                raise ValueError("A blend needs two endpoints and two convex weights")
        elif node["op"] == "by_lead":
            if len(refs) != 2:
                raise ValueError("Declare one selected system for each of two leads")
        else:
            raise ValueError("Unknown point composition operation")
        known.add(node["name"])
    outputs = _names(program["outputs"])
    if len(outputs) != len(set(outputs)) or not set(outputs) <= known:
        raise ValueError("Outputs must be unique declared forecasts")


def _mask(mask):
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.ndim != 2 or mask.shape[1] != 2 or not len(mask) or not mask.any():
        raise ValueError("Declare a nonempty boolean rows-by-two publication mask")
    return mask


def _point(value, mask):
    point = np.asarray(value)
    if (point.shape != mask.shape or point.dtype != np.float64
            or not np.isfinite(point[mask]).all() or (point[mask] < 0).any()
            or not np.isnan(point[~mask]).all()):
        raise ValueError("Use aligned float64 issued points and NaN for unissued cells")
    return point


def compose_points(program, members, *, issued_mask, guard=None):
    """Preserve the declared nesting/order of means, blends and lead choices."""
    validate_program(program)
    mask = _mask(issued_mask)
    if set(members) != set(program["inputs"]):
        raise ValueError("Provide exactly the declared forecast members")
    values = {name: _point(members[name], mask) for name in program["inputs"]}
    for node in program["nodes"]:
        parts = [values[name] for name in node["inputs"]]
        if node["op"] == "mean":
            point = np.mean(np.stack(parts), axis=0)
        elif node["op"] == "blend":
            point = blend(*parts, node["weights"], issued_mask=mask)
        else:
            point = np.column_stack([parts[j][:, j] for j in (0, 1)])
        values[node["name"]] = _point(point, mask)
        if guard is not None:
            guard.check()
    return {name: values[name] for name in program["outputs"]}


def _day(value):
    day = np.datetime64(value, "D")
    if np.isnat(day):
        raise ValueError("Declare an actual calendar date")
    return day


def mature_score_mask(dataset, issued_mask, *, target_start, target_stop, mature_through):
    """Explicit target interval is half-open; maturity cutoff is inclusive."""
    mask = _mask(issued_mask)
    start, stop, cutoff = map(_day, (target_start, target_stop, mature_through))
    issue, target = np.asarray(dataset["issue"]), np.asarray(dataset["target_date"])
    y, valid = np.asarray(dataset["y"]), np.asarray(dataset["observation_valid"])
    available = np.asarray(dataset["input_available"])
    if (start >= stop or issue.shape != (len(mask),) or target.shape != mask.shape
            or issue.dtype != np.dtype("datetime64[D]") or target.dtype != np.dtype("datetime64[D]")
            or np.isnat(issue).any() or not np.array_equal(target, issue[:, None] + np.asarray([1, 7], dtype="timedelta64[D]"))
            or y.shape != mask.shape or valid.shape != mask.shape or valid.dtype != bool
            or available.shape != mask.shape or available.dtype != bool
            or (mask & ~available).any() or not np.array_equal(valid, np.isfinite(y) & (y >= 0))):
        raise ValueError("Selection dates, publication or observation validity are inconsistent")
    maturity = target + np.timedelta64(2, "D")
    if not np.array_equal(np.asarray(dataset["maturity"]), maturity):
        raise ValueError("Selection maturity must be target day plus two")
    return mask & valid & (target >= start) & (target < stop) & (maturity <= cutoff)


def select_by_lead(dataset, points, menus, *, issued_mask, calendar, basin_count,
                   minimum_per_basin, guard=None):
    """Use equal-basin log RMSE and the caller's order to break exact ties."""
    mask = _mask(issued_mask)
    valid = mature_score_mask(dataset, mask, **calendar)
    sites = np.asarray(dataset["site_index"])
    if (not isinstance(basin_count, int) or basin_count < 2
            or not isinstance(minimum_per_basin, int) or minimum_per_basin < 1
            or sites.shape != (len(mask),) or sites.dtype.kind not in "iu"
            or not np.array_equal(np.unique(sites), np.arange(basin_count)) or not menus):
        raise ValueError("Declare complete indexed basin support and a selection menu")
    for menu in menus.values():
        names = _names(menu)
        if len(names) != len(set(names)) or not set(names) <= set(points):
            raise ValueError("Menus must have unique available candidates")
    scores = {}
    ordered = dict.fromkeys(name for menu in menus.values() for name in menu)
    for name in ordered:
        point = _point(points[name], mask)
        values, counts = [], []
        for j in (0, 1):
            per_basin, support = [], []
            for site in range(basin_count):
                take = valid[:, j] & (sites == site)
                n = int(take.sum())
                if n < minimum_per_basin:
                    raise ValueError("A selection candidate lacks the declared basin support")
                error = point[take, j] - dataset["y"][take, j]
                sse = float(error @ error)
                if not np.isfinite(sse) or sse <= 0:
                    raise ValueError("Selection requires finite positive squared errors")
                per_basin.append(.5 * np.log(sse / n))
                support.append(n)
            values.append(float(np.mean(per_basin)))
            counts.append(support)
        scores[name] = dict(by_lead=values, joint=float(np.mean(values)), counts=counts)
        if guard is not None:
            guard.check()
    selected = {label: [min(menu, key=lambda name: scores[name]["by_lead"][j]) for j in (0, 1)]
                for label, menu in menus.items()}
    return dict(selected=selected, scores=scores, scored_by_lead=valid.sum(axis=0).tolist(),
                calendar=deepcopy(calendar), tie_rule="first in declared menu order")


def program_digest(program):
    validate_program(program)
    return _digest(program)


def _digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def freeze_program(program, *, sources, training_mature_through, selection_mature_through):
    """Bind the selected program to declared source files and separate dates."""
    digest = program_digest(program)
    if not sources or len({r["path"] for r in sources}) != len(sources):
        raise ValueError("Bind a nonempty unique source list")
    result = dict(format="runoff_response_point_program_lock_v1", program=deepcopy(program),
                  program_sha256=digest, sources=deepcopy(sources),
                  training_mature_through=str(_day(training_mature_through)),
                  selection_mature_through=str(_day(selection_mature_through)))
    result["contract_sha256"] = _digest(result)
    return result


def require_program_available(lock, *, source_root, first_issue):
    """Call before opening a deployment phase; this does not authorize a study."""
    if (lock.get("format") != "runoff_response_point_program_lock_v1"
            or program_digest(lock["program"]) != lock["program_sha256"]
            or _digest({k: v for k, v in lock.items() if k != "contract_sha256"}) != lock.get("contract_sha256")):
        raise ValueError("The selected point program changed after freezing")
    first = _day(first_issue)
    training, selection = map(_day, (lock["training_mature_through"], lock["selection_mature_through"]))
    if first < max(training, selection):
        raise ValueError("All training and model-selection labels must mature before deployment")
    if not lock["sources"] or len({r["path"] for r in lock["sources"]}) != len(lock["sources"]):
        raise ValueError("Deployment requires the declared source records")
    verify_records(lock["sources"], source_root)
    return dict(program_sha256=lock["program_sha256"], first_issue=str(first),
                training_mature_through=str(training), selection_mature_through=str(selection),
                source_count=len(lock["sources"]))
