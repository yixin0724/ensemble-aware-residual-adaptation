"""Temporary mature-case SGD around an unchanged persistent basin state.

The permanent trajectory follows ``scaled_nonlinear_readout.stream``. Its
parameters, Adam moments, sample order, and issued control are returned so that
callers can compare them with the original implementation. Temporary query
updates use deep copies and never enter the permanent optimizer or replay RNG.
"""
import copy
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch

from .basin_readout_v2 import IndependentAdamW
from .nonlinear_readout import NonlinearBasinDelta
from .online_readout import point
from .scaled_nonlinear_readout import (
    ScaledNonlinearSpec, decode_Q, loss_elements, validate,
)


@dataclass(frozen=True)
class QueryRefinementSpec:
    policy: str
    step_size: float
    steps: int = 2

    def __post_init__(self):
        if self.policy not in ("grid", "context"):
            raise ValueError("Use a declared, externally constructed support rule")
        if not math.isfinite(self.step_size) or self.step_size < 0:
            raise ValueError("Finite nonnegative temporary step size required")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("Positive temporary step count required")


def validate_support(issue, target, sites, tables, window_days=365, budget=16):
    """Check dates and identities without inspecting any response values."""
    maturity = target + np.timedelta64(2, "D")
    n = len(issue)
    for policy, indices in tables.items():
        if policy not in ("grid", "context"):
            raise ValueError("Undeclared support table")
        indices = np.asarray(indices)
        if (indices.shape != (n, 2, budget) or indices.dtype.kind != "i"
                or (indices < -1).any() or (indices >= n).any()):
            raise ValueError("Aligned signed indices with -1 padding required")
        for start in range(0, n, 1024):
            take = indices[start:start+1024]
            valid = take >= 0
            safe = np.maximum(take, 0)
            own = np.arange(start, start+len(take))
            if np.any(valid[..., 1:] & ~valid[..., :-1]):
                raise ValueError("Support padding must follow the valid prefix")
            for j in (0, 1):
                chosen, mask = safe[:, j], valid[:, j]
                age = issue[own, None]-maturity[chosen, j]
                if np.any(mask & ((sites[chosen] != sites[own, None])
                                 | (age < np.timedelta64(0, "D"))
                                 | (age > np.timedelta64(window_days, "D")))):
                    raise ValueError("Support violates basin, maturity, or window")
                if np.any(mask & (chosen == own[:, None])):
                    raise ValueError("A query cannot supervise itself")
                if np.any(mask[:, 1:] & (maturity[chosen[:, 1:], j]
                                         <= maturity[chosen[:, :-1], j])):
                    raise ValueError("Support must have distinct, ordered maturity dates")


def refine_current(model, tensors, ds, sites, query_rows, indices, lead_index,
                   family, specification, permanent_raw):
    """Copy, update on legal support, predict once, and discard the copy.

    ``indices`` must first pass ``validate_support``. Only indexed observations
    are read here, so later unavailable labels may remain nonfinite in storage.
    Gradients are summed across independent basin tasks, then clipped per basin.
    """
    result = np.asarray(permanent_raw, dtype=np.float64).copy()
    if specification.step_size == 0:
        return result
    selected = indices[query_rows, lead_index]
    nonempty = (selected >= 0).any(axis=1)
    if not nonempty.any():
        return result
    take = selected[selected >= 0].astype(np.int64)
    if len(np.unique(sites[query_rows])) != len(query_rows):
        raise ValueError("One query per basin and date is required")
    observed = np.asarray(ds["y"])[take, lead_index]
    if not np.isfinite(observed).all():
        raise ValueError("A selected mature observation is not finite")
    residual = torch.tensor((observed-ds["base"][take, lead_index])
                            /ds["scale"][take, lead_index], dtype=torch.float32)
    earlier, preactivation, features, logits, threshold = tensors
    temporary = copy.deepcopy(model)
    params = tuple(temporary.parameters())
    basins = params[0].shape[0]
    counts = np.bincount(sites[take], minlength=basins)
    weights = torch.tensor(1./counts[sites[take]], dtype=torch.float32)

    def forward(rows):
        return temporary(earlier[rows, lead_index], preactivation[rows, lead_index],
                         features[rows, lead_index], logits[rows, lead_index],
                         torch.from_numpy(sites[rows]))

    for _ in range(specification.steps):
        objective = (loss_elements(forward(take), residual, threshold[take, lead_index],
                                   family, "point_R")*weights).sum()
        if not bool(torch.isfinite(objective)):
            raise FloatingPointError("Nonfinite temporary support objective")
        gradients = torch.autograd.grad(objective, params)
        norm = torch.sqrt(sum(g.square().reshape(basins, -1).sum(1) for g in gradients))
        if not bool(torch.isfinite(norm).all()):
            raise FloatingPointError("Nonfinite temporary support gradient")
        multiplier = torch.clamp(1./norm.clamp_min(1e-12), max=1.)
        with torch.no_grad():
            for parameter, gradient in zip(params, gradients):
                shape = (basins,)+(1,)*(gradient.ndim-1)
                parameter.sub_(specification.step_size*gradient*multiplier.reshape(shape))
    with torch.inference_mode():
        result[nonempty] = point(forward(query_rows[nonempty]), family).numpy().astype(np.float64)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite temporary prediction")
    return result


def stream(ds, cache, family, spec, seed, supports, refinements, guard=None):
    """Issue temporary predictions while reproducing the original stable flow.

    The permanent loop intentionally retains the arithmetic of the frozen
    scaled readout. This separate implementation leaves earlier source locks
    intact; equivalence must be verified against that implementation and its
    saved real-data results before an experiment.
    """
    issue, target, sites, basins, layout = validate(ds, cache, family)
    if not isinstance(spec, ScaledNonlinearSpec):
        raise TypeError("An explicit persistent ScaledNonlinearSpec is required")
    if not refinements or any(not isinstance(v, QueryRefinementSpec) for v in refinements.values()):
        raise ValueError("Named temporary configurations required")
    if any(v.policy not in supports for v in refinements.values()):
        raise ValueError("Missing declared support table")
    validate_support(issue, target, sites, supports)
    if spec.loss.startswith("component") and family not in ("C", "product"):
        raise ValueError("Component loss requires a component model")
    earlier, preactivation, features, logits, threshold = [torch.from_numpy(cache[k])
        for k in ("earlier", "preactivation", "features", "logits", "threshold")]
    tensors = (earlier, preactivation, features, logits, threshold)
    models = [NonlinearBasinDelta(basins, earlier.shape[-1], features.shape[-1],
                  [cache["output_weights"][f"{j}_{b}"] for b in range(len(layout))]) for j in range(2)]
    optimizers = [IndependentAdamW(m.parameters(), spec.learning_rate, spec.weight_decay) for m in models]
    rngs = [[np.random.default_rng(seed+31*j+673*s) for s in range(basins)] for j in range(2)]
    maturity = target+np.timedelta64(2, "D")
    release_orders = [np.argsort(maturity[:, j], kind="stable") for j in range(2)]
    order = np.argsort(issue, kind="stable")
    days, starts = np.unique(issue[order], return_index=True)
    stops = np.r_[starts[1:], len(issue)]
    pointers, calls, replays = [0, 0], [0, 0], [0, 0]
    clipped, maximum_norm = [0, 0], [0., 0.]
    activity = np.zeros((basins, 2), dtype=int)
    hashes = [hashlib.sha256(), hashlib.sha256()]
    trace, prediction = [], np.empty((len(issue), 2), dtype=np.float64)
    refined = {name: np.empty_like(prediction) for name in refinements}

    def forward(j, rows):
        return models[j](earlier[rows, j], preactivation[rows, j], features[rows, j],
                         logits[rows, j], torch.from_numpy(sites[rows]))

    for day, start, stop in zip(days, starts, stops):
        rows = order[start:stop]
        for j in range(2):
            release = release_orders[j]
            end = int(np.searchsorted(maturity[release, j], day, side="right"))
            new = release[pointers[j]:end]
            if len(new):
                lower = int(np.searchsorted(maturity[release, j], day-np.timedelta64(spec.replay_days, "D"), side="left"))
                old = release[lower:pointers[j]]
                active, parts, replay_count = np.zeros(basins, bool), [], 0
                for basin in np.unique(sites[new]):
                    active[basin] = True
                    eligible = old[sites[old] == basin]
                    replay = rngs[j][basin].choice(eligible, min(len(eligible), spec.replay_rows), replace=False)
                    parts.append(np.concatenate((new[sites[new] == basin], replay)))
                    replay_count += len(replay)
                take = np.concatenate(parts)
                if np.any(maturity[take, j] > day) or np.any(issue[take] >= day):
                    raise AssertionError("Unavailable target in persistent replay")
                observed = np.asarray(ds["y"])[take, j]
                if not np.isfinite(observed).all():
                    raise ValueError("Nonfinite mature observation")
                residual = torch.tensor((observed-ds["base"][take, j])/ds["scale"][take, j], dtype=torch.float32)
                count = np.bincount(sites[take], minlength=basins)
                weight = torch.tensor(1./count[sites[take]], dtype=torch.float32)
                optimizer = optimizers[j]
                optimizer.zero_grad()
                loss = (loss_elements(forward(j, take), residual, threshold[take, j], family, spec.loss)*weight).sum()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite persistent objective")
                loss.backward()
                norms = optimizer.step(active)[active]
                calls[j] += 1
                activity[active, j] += 1
                replays[j] += replay_count
                clipped[j] += int((norms > 1.).sum())
                maximum_norm[j] = max(maximum_norm[j], float(norms.max()))
                hashes[j].update(np.asarray([int(day.astype(int)), len(new), replay_count], dtype="<i8").tobytes())
                hashes[j].update(np.asarray(take, dtype="<i8").tobytes())
                with torch.no_grad():
                    squared = sum(float(p.square().sum()) for p in models[j].parameters())
                if not math.isfinite(squared):
                    raise FloatingPointError("Nonfinite persistent displacement")
                trace.append(dict(day=str(day), lead=(1, 7)[j], active_basins=int(active.sum()),
                    new_rows=len(new), replay_rows=replay_count, latest_target=str(target[take, j].max()),
                    maximum_gradient_norm=float(norms.max()), total_displacement_l2=math.sqrt(squared)))
            pointers[j] = end
            if calls[j] == 0:
                value = cache["raw"][rows, j]
            else:
                with torch.inference_mode():
                    value = point(forward(j, rows), family).numpy().astype(np.float64)
                untouched = activity[sites[rows], j] == 0
                value[untouched] = cache["raw"][rows[untouched], j]
            correction = cache["threshold"][rows, j].astype(np.float64)*np.asarray(value, dtype=np.float64)
            prediction[rows, j] = np.maximum(ds["base"][rows, j]+ds["scale"][rows, j]*correction, 0.)
            for name, config in refinements.items():
                if config.step_size == 0:
                    refined[name][rows, j] = prediction[rows, j]
                    continue
                adjusted = refine_current(models[j], tensors, ds, sites, rows,
                    supports[config.policy], j, family, config, value)
                correction = cache["threshold"][rows, j].astype(np.float64)*adjusted
                refined[name][rows, j] = np.maximum(ds["base"][rows, j]+ds["scale"][rows, j]*correction, 0.)
        if guard is not None:
            guard.check()
    if any(not np.isfinite(a).all() for a in (prediction, *refined.values())):
        raise FloatingPointError("Nonfinite runoff")
    state = {f"lead{lead}_{key}": value.detach().numpy().copy()
             for lead, model in zip((1, 7), models) for key, value in model.state_dict().items()}
    for j, lead in enumerate((1, 7)):
        np.testing.assert_array_equal(optimizers[j].count, activity[:, j])
        state[f"lead{lead}_adam_step"] = optimizers[j].count.copy()
        for k, (m, v) in enumerate(zip(optimizers[j].first, optimizers[j].second)):
            state[f"lead{lead}_adam_first_{k}"] = m.numpy().copy()
            state[f"lead{lead}_adam_second_{k}"] = v.numpy().copy()
    return dict(prediction=prediction, refined_predictions=refined, final_state=state, trace=trace,
        raw_units="Z", threshold_frozen=True, loss=spec.loss, scope="basin",
        nonlinear_hidden_adaptation=True, cold_start=True, paired_rows_only=True,
        released_rows_by_lead=pointers, update_days_by_lead=calls, basin_update_days=activity.tolist(),
        replay_rows_by_lead=replays, clipped_model_steps=clipped, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], delays_days=[3, 9],
        history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for m in models for p in m.parameters()))
