"""Select complete HGB trajectories and verify an extended fit's old prefix.

This is an execution/reproducibility helper, not a new forecasting method.
Reference checks use the same training data, validation data and fitted feature
schema; the caller is responsible for documenting those data identities.
"""
import numpy as np

from .tree_point import decode, score_one


def checkpoints(values, iterations):
    values = tuple(values)
    if (not values or any(isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, np.integer)) for v in values)
            or values != tuple(sorted(set(values)))
            or values[0] < 1 or values[-1] != iterations):
        raise ValueError("Declare increasing integer checkpoints ending at the fitted limit")
    return values


def select_trajectory(model, x, ds, target, objective, steps, *, reference=None,
                      reference_curves=None, reference_prediction=None, guard=None):
    """Choose only from the supplied selection phase; prefer an earlier tie.

    With a reference, every recorded old checkpoint must be present and its
    complete decoded point vector must exactly match. The recorded old scores
    and the old saved selected vector are checked separately. No private tree
    structures are truncated and no model, input, or reference is mutated.
    """
    steps = checkpoints(steps, model.n_iter_)
    if target not in (0, 1) or len(x) != len(ds["y"]):
        raise ValueError("A valid horizon and complete aligned selection rows are required")
    old_scores, old_selected, old_iterator = {}, None, None
    if reference is not None:
        if reference.n_iter_ >= model.n_iter_:
            raise ValueError("An extended trajectory must exceed the reference fitted limit")
        current_parameters, old_parameters = model.get_params(), reference.get_params()
        current_parameters.pop("max_iter")
        old_parameters.pop("max_iter")
        if current_parameters != old_parameters:
            raise ValueError("Only the fitted iteration limit may change")
        if reference_curves is None or reference_prediction is None:
            raise ValueError("Reference curves and its saved selected predictions are required")
        old_steps = checkpoints([r["iteration"] for r in reference_curves], reference.n_iter_)
        if set(old_steps) - set(steps):
            raise ValueError("Retain every original selection checkpoint")
        if not np.isfinite([r["selection_log_rmse"] for r in reference_curves]).all():
            raise ValueError("Reference scores must be finite")
        old_scores = {r["iteration"]: r["selection_log_rmse"] for r in reference_curves}
        old_selected = min(reference_curves,
                           key=lambda r: (r["selection_log_rmse"], r["iteration"]))
        old_iterator = iter(reference.staged_predict(x))
    elif reference_curves is not None or reference_prediction is not None:
        raise ValueError("Reference metadata requires its fitted reference model")

    curves, best, prediction = [], None, None
    checked, scalars, visited = 0, 0, 0
    for iteration, raw in enumerate(model.staged_predict(x), 1):
        visited = iteration
        old_raw = next(old_iterator) if reference is not None and iteration <= reference.n_iter_ else None
        if iteration not in steps:
            continue
        q = decode(raw, ds, target, objective)
        score = score_one(ds, q, target)
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite selection score")
        row = dict(iteration=iteration, selection_log_rmse=score)
        curves.append(row)
        if iteration in old_scores:
            old_q = decode(old_raw, ds, target, objective)
            np.testing.assert_array_equal(q, old_q)
            np.testing.assert_allclose(score, old_scores[iteration], rtol=1e-12, atol=1e-12)
            if iteration == old_selected["iteration"]:
                np.testing.assert_array_equal(q, reference_prediction)
            checked += 1
            scalars += len(q)
        if best is None or (score, iteration) < (best["selection_log_rmse"], best["iteration"]):
            best, prediction = row, q.copy()
        if guard is not None:
            guard.check()
    if visited != model.n_iter_ or len(curves) != len(steps):
        raise ValueError("A fitted trajectory omitted a declared checkpoint")
    if old_iterator is not None:
        sentinel = object()
        if next(old_iterator, sentinel) is not sentinel or checked != len(old_scores):
            raise ValueError("Incomplete reference trajectory verification")
    return dict(curves=curves, selected=best, prediction=prediction,
                prefix_checkpoints=checked, prefix_scalar_predictions=scalars,
                complete_reference_prefix_exact=reference is not None)
