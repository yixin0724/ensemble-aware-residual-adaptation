"""Delayed nonlinear adaptation with an explicit, frozen residual threshold.

The basin scale ``s`` and threshold ``tau`` have different roles. Cached raw
values are in Z = (Y - B)/(s*tau) coordinates, whereas point risks are in the
original residual coordinates R = (Y - B)/s. This module never rewrites ``s``.
The statistical models and threshold estimator remain fixed throughout a run.
"""
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import conditional
from .basin_readout_v2 import IndependentAdamW
from .nonlinear_readout import NonlinearBasinDelta
from .online_readout import channel_layout, point


@dataclass(frozen=True)
class ScaledNonlinearSpec:
    loss: str = "point_R"
    learning_rate: float = 1e-4
    weight_decay: float = 1.
    replay_days: int = 365
    replay_rows: int = 16

    def __post_init__(self):
        if self.loss not in ("point_R", "huber_R", "component_Z", "component_raw"):
            raise ValueError("Unknown explicit scaled-readout risk")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Positive finite learning rate required")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Finite nonnegative displacement decay required")
        if self.learning_rate*self.weight_decay >= 1:
            raise ValueError("Decay must not reverse displacement sign")
        for value in (self.replay_days, self.replay_rows):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("Replay bounds must be nonnegative integers")


def loss_elements(output, residual_R, threshold, family, loss):
    """Unreduced risks; no gradient flows into the independently fit threshold."""
    tau = threshold.detach()
    if tau.shape != residual_R.shape or not bool(torch.isfinite(tau).all()) or not bool((tau > 0).all()):
        raise ValueError("Aligned positive frozen threshold required")
    if loss in ("component_Z", "component_raw"):
        if family not in ("C", "product"):
            raise ValueError("Component risk requires the component parameterization")
        value = conditional.loss_elements(output, residual_R/tau, "conditional")
        return value if loss == "component_Z" else tau.square()*value
    correction_R = tau*point(output, family)
    if loss == "point_R":
        return (correction_R-residual_R).square()
    if loss == "huber_R":
        return F.smooth_l1_loss(correction_R, residual_R, beta=1., reduction="none")
    raise ValueError("Unknown explicit scaled-readout risk")


def validate(ds, cache, family):
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    target = np.asarray(ds["target_date"], dtype="datetime64[D]")
    site = np.asarray(ds["site_index"])
    n = len(issue)
    if not n or issue.shape != (n,) or np.isnat(issue).any() or np.isnat(target).any():
        raise ValueError("Finite nonempty issue and target dates required")
    if not np.array_equal(target, issue[:, None]+np.array([1, 7], dtype="timedelta64[D]")):
        raise ValueError("Expected D+1 and D+7 targets")
    if site.shape != (n,) or not np.issubdtype(site.dtype, np.integer) or (site < 0).any():
        raise ValueError("Aligned nonnegative basin indices required")
    if len(set(zip(site.tolist(), issue.astype(int).tolist()))) != n:
        raise ValueError("Duplicate basin/issue pair")
    basins = int(site.max())+1
    if not np.array_equal(np.unique(site), np.arange(basins)):
        raise ValueError("Contiguous basin indices required")
    layout = channel_layout(family)
    if cache.get("raw_units") != "Z" or cache.get("threshold_frozen") is not True:
        raise ValueError("Explicit Z units and frozen-threshold cache identity required")
    shapes = {"raw": (n, 2), "threshold": (n, 2), "logits": (n, 2, sum(layout))}
    for key, shape in shapes.items():
        value = np.asarray(cache[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid cached {key}")
    if cache["threshold"].dtype != np.float32 or (cache["threshold"] <= 0).any():
        raise ValueError("Positive float32 frozen thresholds required")
    if family == "cmal" and not np.all(cache["threshold"] == 1.):
        raise ValueError("The ordinary CMAL control retains its original unit threshold")
    for key in ("base", "scale"):
        value = np.asarray(ds[key])
        if value.shape != (n, 2) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key}")
    if (ds["scale"] <= 0).any() or np.shape(ds["y"]) != (n, 2):
        raise ValueError("Positive basin scales and aligned target storage required")
    features, earlier, preactivation = [np.asarray(cache[k]) for k in ("features", "earlier", "preactivation")]
    if features.ndim != 4 or features.shape[:3] != (n, 2, len(layout)) or features.shape[-1] < 1:
        raise ValueError("Aligned final hidden features required")
    if earlier.ndim != 4 or earlier.shape[:3] != features.shape[:3] or earlier.shape[-1] < 1:
        raise ValueError("Aligned earlier representation required")
    if preactivation.shape != features.shape:
        raise ValueError("Aligned hidden preactivations required")
    if any(v.dtype != np.float32 or not np.isfinite(v).all()
           for v in (features, earlier, preactivation, cache["logits"])):
        raise ValueError("Neural cached values must be finite float32")
    weights = cache["output_weights"]
    for j in (0, 1):
        for b, channels in enumerate(layout):
            value = np.asarray(weights[f"{j}_{b}"])
            if value.shape != (channels, features.shape[-1]) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError("Original output-layer weights required")
    return issue, target, site.astype(np.int64), basins, layout


def decode_Q(ds, raw_Z, threshold):
    # Keep the current region model's original float64 operation order.
    correction = np.asarray(threshold, dtype=np.float64)*np.asarray(raw_Z, dtype=np.float64)
    return np.maximum(ds["base"]+ds["scale"]*correction, 0.)


def stream(ds, cache, family, spec, seed, guard=None):
    """Cold-start at the first supplied issue, then use only mature paired rows.

    The caller must provide checkpoints fit before this stream begins. This
    function does not turn retrospective training outputs into issued forecasts.
    It also does not reconstruct forecast rows excluded by the paired dataset.
    """
    issue, target, sites, basins, layout = validate(ds, cache, family)
    baseline = decode_Q(ds, cache["raw"], cache["threshold"])
    if spec is None:
        return dict(prediction=baseline, identity=True, raw_units="Z", threshold_frozen=True)
    if not isinstance(spec, ScaledNonlinearSpec):
        raise TypeError("ScaledNonlinearSpec required")
    if spec.loss.startswith("component") and family not in ("C", "product"):
        raise ValueError("A component risk is not defined for an ordinary point head")
    earlier, preactivation, features, logits, threshold = [torch.from_numpy(cache[k])
        for k in ("earlier", "preactivation", "features", "logits", "threshold")]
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
                    raise AssertionError("Unavailable target in scaled readout replay")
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
                    raise FloatingPointError("Nonfinite scaled readout objective")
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
                    raise FloatingPointError("Nonfinite scaled readout displacement")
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
        if guard is not None:
            guard.check()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite scaled readout prediction")
    state = {f"lead{lead}_{key}": value.detach().numpy().copy()
             for lead, model in zip((1, 7), models) for key, value in model.state_dict().items()}
    for j, lead in enumerate((1, 7)):
        np.testing.assert_array_equal(optimizers[j].count, activity[:, j])
        state[f"lead{lead}_adam_step"] = optimizers[j].count.copy()
        for k, (m, v) in enumerate(zip(optimizers[j].first, optimizers[j].second)):
            state[f"lead{lead}_adam_first_{k}"] = m.numpy().copy()
            state[f"lead{lead}_adam_second_{k}"] = v.numpy().copy()
    return dict(prediction=prediction, final_state=state, trace=trace,
        raw_units="Z", threshold_frozen=True, loss=spec.loss, scope="basin",
        nonlinear_hidden_adaptation=True, cold_start=True, paired_rows_only=True,
        released_rows_by_lead=pointers, update_days_by_lead=calls, basin_update_days=activity.tolist(),
        replay_rows_by_lead=replays, clipped_model_steps=clipped, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], delays_days=[3, 9],
        history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for m in models for p in m.parameters()))
