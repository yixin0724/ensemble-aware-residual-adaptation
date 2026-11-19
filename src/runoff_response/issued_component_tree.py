"""Issue selected component-tree prefixes without consulting future labels.

The caller supplies already selected stages and a read-only model loader.
Observation attachment, calibration and scoring remain separate operations.
"""
import numpy as np

from . import component_tree as tree


def predict_head(ds, bank, scale_info, head, selections, load_role, *, issued_mask, guard=None):
    """Return one masked Q vector per program for one independent horizon."""
    n = len(ds["base"])
    mask = np.asarray(issued_mask)
    available = np.asarray(ds["input_available"])
    if (head not in (0, 1) or mask.shape != (n, 2) or mask.dtype != bool
            or available.shape != mask.shape or available.dtype != bool
            or (mask & ~available).any()):
        raise ValueError("Use explicit, available per-head publication masks")
    if not selections or any(p not in tree.PROGRAMS for p in selections):
        raise ValueError("At least one declared tree program is required")
    requirements = {p: tree.requirements(p, stage) for p, stage in selections.items()}
    result = {p: np.full(n, np.nan, dtype=np.float64) for p in selections}
    take = np.flatnonzero(mask[:, head])
    if not len(take):
        return result
    x, _ = tree.features(ds, bank, scale_info, head, take)
    needed = {role: sorted({r[role] for r in requirements.values() if role in r})
              for role in tree.ROLES if any(role in r for r in requirements.values())}
    outputs = {}
    for role, stages in needed.items():
        model = load_role(role, stages)
        if model.n_features_in_ != x.shape[1]:
            raise ValueError("Stored tree and issue inputs have different dimensions")
        outputs[role] = tree.staged_outputs(model, x, stages, role)
        del model
        if guard is not None:
            guard.check()
    view = {k: ds[k][take] for k in ("base", "scale")}
    for program, roles in requirements.items():
        output = {role: outputs[role][stage] for role, stage in roles.items()}
        result[program][take] = tree.decode(program, output, view, scale_info[take], head)
    return result
