"""Delayed updates of fixed neural features with ordinary readout controls.

Only zero-initialized displacement parameters are trained. AdamW decays these
displacements towards the saved predictor; this is not an Adam/L2 identity.
"""
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import conditional, mean_distribution


@dataclass(frozen=True)
class ReadoutSpec:
    loss: str = "components"
    learning_rate: float = 1e-4
    weight_decay: float = 1.
    replay_days: int = 90
    replay_rows: int = 128

    def __post_init__(self):
        if self.loss not in ("components", "point", "huber", "likelihood"):
            raise ValueError("Unknown online supervision")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Positive finite learning rate required")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Finite nonnegative displacement decay required")
        if self.learning_rate * self.weight_decay >= 1:
            raise ValueError("Decay must not reverse displacement sign")
        for v in (self.replay_days, self.replay_rows):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError("Replay bounds must be nonnegative integers")


class ReadoutDelta(nn.Module):
    def __init__(self, width, channels):
        super().__init__()
        self.channels = tuple(channels)
        self.weights = nn.ParameterList([nn.Parameter(torch.zeros(c, width)) for c in channels])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(c)) for c in channels])

    def forward(self, features, original_logits):
        parts = [F.linear(features[:, b], w, bias)
                 for b, (w, bias) in enumerate(zip(self.weights, self.biases))]
        return original_logits + torch.cat(parts, dim=-1)


def point(output, family):
    if family in ("C", "product"):
        center, _, _, tail = conditional.decode(output)
        return center + tail
    if family == "cmal":
        return mean_distribution.mixture_mean(output, "cmal", 3, 1e-5)
    if family in ("mse", "huber"):
        return output.sum(dim=-1)
    raise ValueError("Unknown fixed model family")


def elements(output, residual, family, loss):
    if loss == "components":
        if family not in ("C", "product"):
            raise ValueError("Component loss requires the conditional parameterization")
        return conditional.loss_elements(output, residual, "conditional")
    if loss == "likelihood":
        if family != "cmal":
            raise ValueError("Likelihood requires CMAL")
        return mean_distribution.loss_elements(output, residual, "cmal", 3, 1e-5)
    value = point(output, family)
    if loss == "point":
        return (value - residual).square()
    if loss == "huber":
        return F.smooth_l1_loss(value, residual, beta=1., reduction="none")
    raise ValueError("Unknown readout loss")


def channel_layout(family):
    if family in ("C", "product"):
        return (1, 5)
    if family == "cmal":
        return (12,)
    if family in ("mse", "huber"):
        return (1,)
    raise ValueError("Unknown family")


def stream(ds, cache, family, spec, seed, guard=None):
    """Use a label only at target_date+2; update each lead independently."""
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    target = np.asarray(ds["target_date"], dtype="datetime64[D]")
    site = np.asarray(ds["site_index"])
    n = len(issue)
    logits, features, raw = [np.asarray(cache[k]) for k in ("logits", "features", "raw")]
    layout = channel_layout(family)
    if not n or raw.shape != (n, 2) or logits.shape != (n, 2, sum(layout)):
        raise ValueError("Invalid raw prediction or logit shape")
    if features.ndim != 4 or features.shape[:3] != (n, 2, len(layout)):
        raise ValueError("One penultimate feature vector per final layer required")
    if features.dtype != np.float32 or logits.dtype != np.float32:
        raise ValueError("The saved neural representation is float32")
    if any(not np.isfinite(a).all() for a in (logits, features, raw)):
        raise ValueError("Finite issued features and logits required")
    if site.shape != (n,) or not np.issubdtype(site.dtype, np.integer) or np.any(site < 0):
        raise ValueError("Nonnegative basin indices required")
    if len(set(zip(site.tolist(), issue.astype(int).tolist()))) != n:
        raise ValueError("Duplicate basin/issue pair")
    if not np.array_equal(target, issue[:, None] + np.array([1, 7], dtype="timedelta64[D]")):
        raise ValueError("Expected D+1 and D+7")
    base, scale = np.asarray(ds["base"]), np.asarray(ds["scale"])
    if base.shape != raw.shape or scale.shape != raw.shape or np.shape(ds["y"]) != raw.shape:
        raise ValueError("Invalid target, baseline or scale shape")
    if not np.isfinite(base).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Finite baseline and strictly positive scale required")
    if spec is None:
        return dict(prediction=np.maximum(base + scale * raw, 0.), identity=True)
    if not isinstance(spec, ReadoutSpec):
        raise TypeError("ReadoutSpec required")
    fx, z0 = torch.from_numpy(features), torch.from_numpy(logits)
    models = [ReadoutDelta(features.shape[-1], layout) for _ in range(2)]
    optimizers = [torch.optim.AdamW(m.parameters(), lr=spec.learning_rate,
        weight_decay=spec.weight_decay, foreach=False) for m in models]
    rngs = [np.random.default_rng(seed + 31 * j) for j in range(2)]
    generators = [torch.Generator().manual_seed(seed + 2179 + 31 * j) for j in range(2)]
    maturity = target + np.timedelta64(2, "D")
    release_orders = [np.argsort(maturity[:, j], kind="stable") for j in range(2)]
    order = np.argsort(issue, kind="stable")
    days, starts = np.unique(issue[order], return_index=True)
    stops = np.r_[starts[1:], n]
    pointers = [0, 0]
    steps, replayed, clipped = [0, 0], [0, 0], [0, 0]
    norms, deltas = [0., 0.], [0., 0.]
    hashes = [hashlib.sha256(), hashlib.sha256()]
    prediction = np.empty((n, 2), dtype=float)
    trace = []
    for day, start, stop in zip(days, starts, stops):
        rows = order[start:stop]
        for j in range(2):
            release_order = release_orders[j]
            end = int(np.searchsorted(maturity[release_order, j], day, side="right"))
            new = release_order[pointers[j]:end]
            if len(new):
                lower = int(np.searchsorted(maturity[release_order, j],
                    day - np.timedelta64(spec.replay_days, "D"), side="left"))
                old = release_order[lower:pointers[j]]
                replay = rngs[j].choice(old, min(len(old), spec.replay_rows), replace=False)
                take = np.concatenate((new, replay))
                if np.any(maturity[take, j] > day) or np.any(issue[take] >= day):
                    raise AssertionError("Attempted to update with unavailable labels")
                y = np.asarray(ds["y"])[take, j]
                if not np.isfinite(y).all():
                    raise ValueError("Mature observations must be finite")
                residual = torch.tensor((y - base[take, j]) / scale[take, j], dtype=torch.float32)
                if spec.loss == "likelihood":
                    noise = torch.randn(residual.shape, generator=generators[j])
                    residual = residual + .05 * torch.tensor(y / scale[take, j], dtype=torch.float32) * noise
                counts = np.bincount(site[take])
                represented = np.count_nonzero(counts)
                weight = torch.tensor(len(take) / (represented * counts[site[take]]), dtype=torch.float32)
                optimizer = optimizers[j]
                optimizer.zero_grad(set_to_none=True)
                output = models[j](fx[take, j], z0[take, j])
                loss = (elements(output, residual, family, spec.loss) * weight).mean()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite mature-label loss")
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(models[j].parameters(), 1.))
                if not math.isfinite(norm):
                    raise FloatingPointError("Nonfinite readout gradient")
                optimizer.step()
                with torch.no_grad():
                    delta = math.sqrt(sum(float(p.square().sum()) for p in models[j].parameters()))
                if not math.isfinite(delta):
                    raise FloatingPointError("Nonfinite readout displacement")
                steps[j] += 1
                replayed[j] += len(replay)
                clipped[j] += int(norm > 1.)
                norms[j] = max(norms[j], norm)
                deltas[j] = max(deltas[j], delta)
                hashes[j].update(np.asarray([int(day.astype(int)), len(new), len(replay)], dtype="<i8").tobytes())
                hashes[j].update(np.asarray(take, dtype="<i8").tobytes())
                trace.append(dict(day=str(day), lead=(1, 7)[j], new_rows=len(new), replay_rows=len(replay),
                    latest_target=str(target[take, j].max()), gradient_norm=norm, displacement_l2=delta))
            pointers[j] = end
            if steps[j] == 0:
                value = raw[rows, j]
            else:
                with torch.inference_mode():
                    value = point(models[j](fx[rows, j], z0[rows, j]), family).numpy().astype(float)
            prediction[rows, j] = np.maximum(base[rows, j] + scale[rows, j] * value, 0.)
        if guard is not None:
            guard.check()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite online runoff prediction")
    state = {f"lead{lead}_{key}": value.detach().cpu().numpy().copy()
             for lead, model in zip((1, 7), models) for key, value in model.state_dict().items()}
    return dict(prediction=prediction, final_state=state, trace=trace,
        released_rows_by_lead=pointers, steps_by_lead=steps, replay_rows_by_lead=replayed,
        clipped_steps_by_lead=clipped, maximum_gradient_norm=norms,
        maximum_displacement_l2=deltas, sampling_sha256=[h.hexdigest() for h in hashes],
        delays_days=[3, 9], history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for m in models for p in m.parameters()))
