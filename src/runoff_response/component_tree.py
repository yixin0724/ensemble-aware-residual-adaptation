"""Independent HGB estimates of signed residual components.

Two-part conditional means and histogram boosting are existing methods. This
module tests their use in the declared runoff setting; it is not NGBoost.
Prediction uses public sklearn staged APIs. Private tree arrays are read only
for version-bound capacity accounting and deterministic-prefix audits.
"""
import hashlib
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .tree_point import features as historical_features

PROGRAMS = ("C_tree", "A_tree", "Z_tree", "R_tree")
ROLES = ("centre", "probability", "magnitude_positive", "magnitude_negative",
         "contribution_positive", "contribution_negative", "point_Z", "point_R")
STEPS = (1, 5, 10, 20, 40, 80, 120, 200, 300, 400)
MAXIMUM = dict(zip(ROLES, (800, 400, 400, 400, 800, 800, 2400, 2400)))


def requirements(program, iteration):
    """Actual boosting iterations, including three trees per classifier round."""
    if program not in PROGRAMS or int(iteration) != iteration or iteration < 1:
        raise ValueError("Unknown program or nonpositive integer stage")
    t = int(iteration)
    if program == "C_tree":
        return dict(centre=t, probability=t, magnitude_positive=t, magnitude_negative=t)
    if program == "A_tree":
        return dict(centre=2*t, contribution_positive=2*t, contribution_negative=2*t)
    # For point programs the argument is its actual stage, not common T.
    return {"point_Z" if program == "Z_tree" else "point_R": t}


def program_stages(program):
    if program not in PROGRAMS:
        raise ValueError(program)
    return STEPS if program in ("C_tree", "A_tree") else tuple(sorted(set(STEPS) | {6*t for t in STEPS}))


def role_stages(role):
    if role not in ROLES:
        raise ValueError(role)
    return tuple(sorted({need[role] for p in PROGRAMS for t in program_stages(p)
                         if role in (need := requirements(p, t))}))


def features(ds, bank, scale_info, target, indices=None):
    validate_scales(scale_info, len(ds["base"]))
    x, names = historical_features(ds, bank, target, "compact", indices)
    scales = scale_info[:, target] if indices is None else scale_info[indices, target]
    extra = np.log(scales.astype(np.float32)).astype(np.float64)
    result = np.concatenate((x, extra), axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite tree scale inputs")
    return result, names + ["log_conditional_amplitude", "log_station_amplitude"]


def validate_scales(scales, n):
    if (np.shape(scales) != (n, 2, 2) or not np.isfinite(scales).all()
            or np.any(scales <= 0)):
        raise ValueError("Expected finite positive N x 2 x 2 frozen scales")


def targets(ds, scale_info, target):
    validate_scales(scale_info, len(ds["base"]))
    if target not in (0, 1):
        raise ValueError(target)
    r = ((ds["y"][:, target]-ds["base"][:, target])/ds["scale"][:, target]).astype(np.float32)
    z = (r/scale_info[:, target, 0].astype(np.float32)).astype(np.float64)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite residual target")
    centre = np.clip(z, -1., 1.)
    positive, negative = np.maximum(z-1., 0.), np.maximum(-z-1., 0.)
    event = np.where(z > 1., 1, np.where(z < -1., 2, 0)).astype(np.int64)
    return dict(point_R=r.astype(np.float64), point_Z=z, centre=centre,
                contribution_positive=positive, contribution_negative=negative,
                magnitude_positive=positive, magnitude_negative=negative, probability=event)


def training_view(x, target, weight, role):
    if role not in ROLES or len(x) != len(weight):
        raise ValueError("Unknown role or inconsistent training rows")
    w = np.asarray(weight, dtype=np.float64)
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Retain finite positive original row weights")
    event = target["probability"]
    if set(np.unique(event)) != {0, 1, 2}:
        raise ValueError("All declared event classes require fitting support")
    if role.startswith("magnitude_"):
        keep = event == (1 if role.endswith("positive") else 2)
        return x[keep], target[role][keep], w[keep]
    return x, target[role], w


def build(role, iterations):
    if role not in ROLES or int(iterations) != iterations or iterations < 1:
        raise ValueError("Unknown tree role or stage")
    common = dict(learning_rate=.05, max_iter=int(iterations), max_leaf_nodes=31,
                  min_samples_leaf=40, l2_regularization=1., max_bins=127,
                  max_features=1., early_stopping=False, random_state=20261028,
                  categorical_features=None)
    if role == "probability":
        return HistGradientBoostingClassifier(loss="log_loss", class_weight=None, **common)
    return HistGradientBoostingRegressor(loss="squared_error", **common)


def canonical_probabilities(values, classes):
    classes = np.asarray(classes)
    if classes.shape != (3,) or set(classes) != {0, 1, 2}:
        raise ValueError("Require explicit centre/positive/negative class mapping")
    value = np.asarray(values, dtype=np.float64)[:, [int(np.flatnonzero(classes == i)[0]) for i in (0, 1, 2)]]
    if (value.shape[1] != 3 or not np.isfinite(value).all() or np.any(value < 0)
            or not np.allclose(value.sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError("Invalid event probability vector")
    return value


def staged_outputs(model, x, stages, role):
    """Return raw learned outputs; apply component ranges only at synthesis."""
    wanted = set(stages)
    if role not in ROLES or not wanted or min(wanted) < 1 or max(wanted) > model.n_iter_:
        raise ValueError("Requested stage outside the fitted model")
    generator = model.staged_predict_proba(x) if role == "probability" else model.staged_predict(x)
    output = {}
    for iteration, raw in enumerate(generator, 1):
        if iteration in wanted:
            value = canonical_probabilities(raw, model.classes_) if role == "probability" else np.asarray(raw, dtype=np.float64)
            if not np.isfinite(value).all():
                raise FloatingPointError("Nonfinite tree output")
            output[iteration] = value.copy()
        if iteration == max(wanted):
            break
    if set(output) != wanted:
        raise ValueError("A declared stage was not returned")
    return output


def normalized_prediction(program, output):
    if program == "C_tree":
        u = np.clip(output["centre"], -1., 1.)
        p = canonical_probabilities(output["probability"], (0, 1, 2))
        return u + p[:, 1]*np.maximum(output["magnitude_positive"], 0.) - p[:, 2]*np.maximum(output["magnitude_negative"], 0.)
    if program == "A_tree":
        return np.clip(output["centre"], -1., 1.) + np.maximum(output["contribution_positive"], 0.) - np.maximum(output["contribution_negative"], 0.)
    if program in ("Z_tree", "R_tree"):
        return np.asarray(output["point_Z" if program == "Z_tree" else "point_R"], dtype=np.float64)
    raise ValueError(program)


def decode(program, output, ds, scale_info, target):
    validate_scales(scale_info, len(ds["base"]))
    value = normalized_prediction(program, output)
    if value.shape != (len(ds["base"]),):
        raise ValueError("Point output must have one value per forecast row")
    tau = 1. if program == "R_tree" else scale_info[:, target, 0].astype(np.float64)
    point = np.maximum(0., ds["base"][:, target] + ds["scale"][:, target]*tau*value)
    if not np.isfinite(point).all():
        raise FloatingPointError("Nonfinite restored runoff forecast")
    return point


def capacity(model, stage=None):
    stage = model.n_iter_ if stage is None else stage
    if not 1 <= stage <= model.n_iter_:
        raise ValueError("Capacity stage outside the fitted prefix")
    trees = [tree for iteration in model._predictors[:stage] for tree in iteration]
    return dict(iterations=int(stage), trees=len(trees),
                nodes=sum(len(t.nodes) for t in trees),
                leaves=sum(int(t.nodes["is_leaf"].sum()) for t in trees))


def prefix_state(model, stage):
    """Audit deterministic fitted prefixes without hashing struct padding."""
    digest = hashlib.sha256()
    def add(label, value):
        a = np.ascontiguousarray(value)
        digest.update(json.dumps([label, list(a.shape), a.dtype.str]).encode())
        digest.update(a.tobytes())
    cap = capacity(model, stage)
    add("baseline", model._baseline_prediction)
    add("classes", getattr(model, "classes_", np.array([], dtype=np.int64)))
    add("n_bins", model._bin_mapper.n_bins_non_missing_)
    for i, thresholds in enumerate(model._bin_mapper.bin_thresholds_):
        add(f"thresholds_{i}", thresholds)
    for i, group in enumerate(model._predictors[:stage]):
        for k, tree in enumerate(group):
            for name in tree.nodes.dtype.names:
                add(f"tree_{i}_{k}_{name}", tree.nodes[name])
            for name in ("binned_left_cat_bitsets", "raw_left_cat_bitsets"):
                add(f"tree_{i}_{k}_{name}", getattr(tree, name))
    return dict(**cap, fitted_prefix_sha256=digest.hexdigest(), input_features=int(model.n_features_in_))
