"""Matched replay for shared or independently updated basin readouts."""
from dataclasses import dataclass
import hashlib
import math
import numpy as np
import torch
from torch import nn

from .online_readout import ReadoutDelta, ReadoutSpec, channel_layout, elements, point
from .online_readout import stream as original_stream


@dataclass(frozen=True)
class BasinReadoutSpec:
    loss: str = "components"
    scope: str = "basin"
    learning_rate: float = 1e-4
    weight_decay: float = 1.
    replay_days: int = 90
    replay_rows: int = 16

    def __post_init__(self):
        ReadoutSpec(self.loss, self.learning_rate, self.weight_decay, self.replay_days, self.replay_rows)
        if self.scope not in ("shared", "basin"):
            raise ValueError("Scope must be shared or basin")


class BasinDelta(nn.Module):
    def __init__(self, basins, width, channels):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.zeros(basins, c, width)) for c in channels])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(basins, c)) for c in channels])

    def forward(self, features, original_logits, sites):
        parts = [torch.bmm(w[sites], features[:, b, :, None]).squeeze(-1) + bias[sites]
                 for b, (w, bias) in enumerate(zip(self.weights, self.biases))]
        return original_logits + torch.cat(parts, -1)


class IndependentAdamW:
    """Batched ordinary AdamW with a separate counter for each basin.

The leading parameter axis indexes independent models. Inactive models are
not decayed and do not update either moment. Numerical equivalence to separate
PyTorch optimizers is checked with independent gradient inputs.
"""
    def __init__(self, parameters, learning_rate, weight_decay):
        self.params = list(parameters)
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.basins = self.params[0].shape[0]
        if any(p.shape[0] != self.basins for p in self.params):
            raise ValueError("Independent parameters require a common basin axis")
        self.count = np.zeros(self.basins, dtype=np.int64)
        self.first = [torch.zeros_like(p) for p in self.params]
        self.second = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, active):
        active = np.asarray(active, bool)
        if active.shape != (self.basins,):
            raise ValueError("One activity flag per basin required")
        indices = torch.from_numpy(np.flatnonzero(active))
        norms = torch.zeros(self.basins)
        gradients = [torch.zeros_like(p) if p.grad is None else p.grad for p in self.params]
        for g in gradients:
            norms += g.square().reshape(self.basins, -1).sum(-1)
        norms = norms.sqrt()
        if not bool(torch.isfinite(norms[indices]).all()):
            raise FloatingPointError("Nonfinite active basin gradient")
        if not len(indices):
            return norms.numpy()
        coefficients = torch.clamp(1. / (norms[indices] + 1e-6), max=1.)
        self.count[active] += 1
        # Compute bias corrections from each model's actual number of updates.
        step_size = self.learning_rate / (1. - .9 ** self.count[active])
        variance_correction = np.sqrt(1. - .999 ** self.count[active])
        for p, g, m, v in zip(self.params, gradients, self.first, self.second):
            shape = (-1,) + (1,) * (p.ndim - 1)
            gradient = g[indices] * coefficients.reshape(shape)
            first = m[indices].clone()
            second = v[indices].clone()
            first.lerp_(gradient, .1)
            second.mul_(.999).addcmul_(gradient, gradient, value=.001)
            correction = torch.tensor(variance_correction, dtype=p.dtype).reshape(shape)
            denominator = second.sqrt() / correction + 1e-8
            step = torch.tensor(step_size, dtype=p.dtype).reshape(shape)
            updated = p[indices] * (1. - self.learning_rate * self.weight_decay)
            updated -= step * first / denominator
            p[indices] = updated
            m[indices] = first
            v[indices] = second
        return norms.numpy()


def stream(ds, cache, family, spec, seed, guard=None):
    # Reuse the established input contract without running any old adaptation.
    baseline = original_stream(ds, cache, family, None, seed)
    if spec is None:
        return baseline
    if not isinstance(spec, BasinReadoutSpec):
        raise TypeError("BasinReadoutSpec required")
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    target = np.asarray(ds["target_date"], dtype="datetime64[D]")
    sites = np.asarray(ds["site_index"], dtype=np.int64)
    basins, n = int(sites.max()) + 1, len(issue)
    layout = channel_layout(family)
    features = torch.from_numpy(cache["features"])
    logits = torch.from_numpy(cache["logits"])
    models, optimizers = [], []
    for _ in range(2):
        if spec.scope == "basin":
            model = BasinDelta(basins, features.shape[-1], layout)
            optimizer = IndependentAdamW(model.parameters(), spec.learning_rate, spec.weight_decay)
        else:
            model = ReadoutDelta(features.shape[-1], layout)
            optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate,
                weight_decay=spec.weight_decay, foreach=False)
        models.append(model)
        optimizers.append(optimizer)
    rngs = [[np.random.default_rng(seed + 31 * j + 673 * s) for s in range(basins)] for j in range(2)]
    generators = [torch.Generator().manual_seed(seed + 2179 + 31 * j) for j in range(2)]
    maturity = target + np.timedelta64(2, "D")
    release_orders = [np.argsort(maturity[:, j], kind="stable") for j in range(2)]
    order = np.argsort(issue, kind="stable")
    days, starts = np.unique(issue[order], return_index=True)
    stops = np.r_[starts[1:], n]
    pointers, calls, replays = [0, 0], [0, 0], [0, 0]
    clip_count, maximum_norm = [0, 0], [0., 0.]
    activity = np.zeros((basins, 2), dtype=int)
    hashes = [hashlib.sha256(), hashlib.sha256()]
    trace = []
    prediction = np.empty((n, 2), dtype=float)

    def forward(j, rows):
        args = [features[rows, j], logits[rows, j]]
        if spec.scope == "basin":
            args.append(torch.from_numpy(sites[rows]))
        return models[j](*args)

    for day, start, stop in zip(days, starts, stops):
        rows = order[start:stop]
        for j in range(2):
            release = release_orders[j]
            end = int(np.searchsorted(maturity[release, j], day, side="right"))
            new = release[pointers[j]:end]
            if len(new):
                lower = int(np.searchsorted(maturity[release, j], day - np.timedelta64(spec.replay_days, "D"), side="left"))
                old = release[lower:pointers[j]]
                parts = []
                active = np.zeros(basins, bool)
                replay_count = 0
                for basin in np.unique(sites[new]):
                    active[basin] = True
                    eligible = old[sites[old] == basin]
                    replay = rngs[j][basin].choice(eligible, min(len(eligible), spec.replay_rows), replace=False)
                    parts.append(np.concatenate((new[sites[new] == basin], replay)))
                    replay_count += len(replay)
                take = np.concatenate(parts)
                if np.any(maturity[take, j] > day) or np.any(issue[take] >= day):
                    raise AssertionError("Unavailable label in matched replay")
                observed = np.asarray(ds["y"])[take, j]
                if not np.isfinite(observed).all():
                    raise ValueError("Nonfinite mature observation")
                residual = torch.tensor((observed - ds["base"][take, j]) / ds["scale"][take, j], dtype=torch.float32)
                if spec.loss == "likelihood":
                    noise = torch.randn(residual.shape, generator=generators[j])
                    residual += .05 * torch.tensor(observed / ds["scale"][take, j], dtype=torch.float32) * noise
                count = np.bincount(sites[take], minlength=basins)
                weight = torch.tensor(1. / count[sites[take]], dtype=torch.float32)
                optimizer = optimizers[j]
                optimizer.zero_grad()
                loss = (elements(forward(j, take), residual, family, spec.loss) * weight).sum()
                if spec.scope == "shared":
                    loss = loss / active.sum()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite readout loss")
                loss.backward()
                if spec.scope == "basin":
                    norms = optimizer.step(active)[active]
                else:
                    norm = float(torch.nn.utils.clip_grad_norm_(models[j].parameters(), 1.))
                    if not math.isfinite(norm):
                        raise FloatingPointError("Nonfinite shared gradient")
                    optimizer.step()
                    norms = np.asarray([norm])
                calls[j] += 1
                activity[active, j] += 1
                replays[j] += replay_count
                clip_count[j] += int((norms > 1.).sum())
                maximum_norm[j] = max(maximum_norm[j], float(norms.max()))
                hashes[j].update(np.asarray([int(day.astype(int)), len(new), replay_count], dtype="<i8").tobytes())
                hashes[j].update(np.asarray(take, dtype="<i8").tobytes())
                with torch.no_grad():
                    squared = sum(float(p.square().sum()) for p in models[j].parameters())
                if not math.isfinite(squared):
                    raise FloatingPointError("Nonfinite readout displacement")
                trace.append(dict(day=str(day), lead=(1, 7)[j], active_basins=int(active.sum()),
                    new_rows=len(new), replay_rows=replay_count, latest_target=str(target[take, j].max()),
                    maximum_gradient_norm=float(norms.max()), total_displacement_l2=math.sqrt(squared)))
            pointers[j] = end
            if calls[j] == 0:
                value = cache["raw"][rows, j]
            else:
                with torch.inference_mode():
                    value = point(forward(j, rows), family).numpy().astype(float)
                if spec.scope == "basin":
                    untouched = activity[sites[rows], j] == 0
                    value[untouched] = cache["raw"][rows[untouched], j]
            prediction[rows, j] = np.maximum(ds["base"][rows, j] + ds["scale"][rows, j] * value, 0.)
        if guard is not None:
            guard.check()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite runoff")
    state = {f"lead{lead}_{key}": value.detach().numpy().copy()
             for lead, model in zip((1, 7), models) for key, value in model.state_dict().items()}
    if spec.scope == "basin":
        for j, lead in enumerate((1, 7)):
            np.testing.assert_array_equal(optimizers[j].count, activity[:, j])
            state[f"lead{lead}_adam_step"] = optimizers[j].count.copy()
            for k, (m, v) in enumerate(zip(optimizers[j].first, optimizers[j].second)):
                state[f"lead{lead}_adam_first_{k}"] = m.numpy().copy()
                state[f"lead{lead}_adam_second_{k}"] = v.numpy().copy()
    return dict(prediction=prediction, final_state=state, trace=trace, scope=spec.scope,
        released_rows_by_lead=pointers, update_days_by_lead=calls, basin_update_days=activity.tolist(),
        replay_rows_by_lead=replays, clipped_model_steps=clip_count, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], delays_days=[3, 9],
        history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for m in models for p in m.parameters()))
