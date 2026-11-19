"""Delayed basin adaptation of a nonlinear hidden layer and its output layer.

The first response layer and history encoder remain fixed. Incremental
arithmetic keeps the originally issued logits when all displacements are zero.
"""
from dataclasses import dataclass
import hashlib
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .basin_readout_v2 import BasinReadoutSpec, IndependentAdamW
from .basin_readout_v2 import stream as linear_stream
from .online_readout import channel_layout, elements, point
from .online_readout import stream as original_stream


@dataclass(frozen=True)
class NonlinearReadoutSpec(BasinReadoutSpec):
    adapt_hidden: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.scope != "basin":
            raise ValueError("This experiment uses independent basin parameters")
        if not isinstance(self.adapt_hidden, bool):
            raise ValueError("adapt_hidden must be boolean")


class NonlinearBasinDelta(nn.Module):
    """An ordinary two-layer displacement, with each basin's own parameters."""

    def __init__(self, basins, earlier_width, hidden_width, original_weights):
        super().__init__()
        self.hidden_weights = nn.ParameterList()
        self.hidden_biases = nn.ParameterList()
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for b, original in enumerate(original_weights):
            original = torch.as_tensor(original).clone()
            channels = original.shape[0]
            if original.ndim != 2 or original.shape[1] != hidden_width:
                raise ValueError("Original final-layer width does not match the hidden layer")
            self.register_buffer(f"original_weight_{b}", original)
            self.hidden_weights.append(nn.Parameter(torch.zeros(basins, hidden_width, earlier_width)))
            self.hidden_biases.append(nn.Parameter(torch.zeros(basins, hidden_width)))
            self.weights.append(nn.Parameter(torch.zeros(basins, channels, hidden_width)))
            self.biases.append(nn.Parameter(torch.zeros(basins, channels)))

    def forward(self, earlier, preactivation, features, original_logits, sites):
        parts = []
        for b, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            displacement = torch.bmm(self.hidden_weights[b][sites], earlier[:, b, :, None]).squeeze(-1)
            displacement = displacement + self.hidden_biases[b][sites]
            # The matched activation difference is exactly zero at initialization.
            change = F.silu(preactivation[:, b] + displacement) - F.silu(preactivation[:, b])
            hidden = features[:, b] + change
            original = getattr(self, f"original_weight_{b}")
            part = F.linear(change, original)
            part = part + torch.bmm(weight[sites], hidden[..., None]).squeeze(-1) + bias[sites]
            parts.append(part)
        return original_logits + torch.cat(parts, -1)


def stream(ds, cache, family, spec, seed, guard=None):
    # Reuse the established input contract without running any old adaptation.
    baseline = original_stream(ds, cache, family, None, seed)
    if spec is None:
        return baseline
    if not isinstance(spec, NonlinearReadoutSpec):
        raise TypeError("NonlinearReadoutSpec required")
    if not spec.adapt_hidden:
        ordinary = BasinReadoutSpec(spec.loss, spec.scope, spec.learning_rate,
                                   spec.weight_decay, spec.replay_days, spec.replay_rows)
        return linear_stream(ds, cache, family, ordinary, seed, guard)
    earlier = np.asarray(cache.get("earlier"))
    preactivation = np.asarray(cache.get("preactivation"))
    shape = cache["features"].shape
    if earlier.ndim != 4 or earlier.shape[:3] != shape[:3] or earlier.shape[-1] < 1 or preactivation.shape != shape:
        raise ValueError("Aligned earlier features and hidden preactivations required")
    if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (earlier, preactivation)):
        raise ValueError("New cached features must be finite float32")
    weight_map = cache.get("output_weights", {})
    for j in (0, 1):
        for b, channels in enumerate(channel_layout(family)):
            w = np.asarray(weight_map.get(f"{j}_{b}"))
            if w.shape != (channels, shape[-1]) or w.dtype != np.float32 or not np.isfinite(w).all():
                raise ValueError("Finite original final-layer weights required")
    earlier = torch.from_numpy(earlier)
    preactivation = torch.from_numpy(preactivation)
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    target = np.asarray(ds["target_date"], dtype="datetime64[D]")
    sites = np.asarray(ds["site_index"], dtype=np.int64)
    basins, n = int(sites.max()) + 1, len(issue)
    layout = channel_layout(family)
    features = torch.from_numpy(cache["features"])
    logits = torch.from_numpy(cache["logits"])
    models, optimizers = [], []
    for j in range(2):
        model = NonlinearBasinDelta(basins, earlier.shape[-1], features.shape[-1],
                                    [weight_map[f"{j}_{b}"] for b in range(len(layout))])
        optimizer = IndependentAdamW(model.parameters(), spec.learning_rate, spec.weight_decay)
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
        return models[j](earlier[rows, j], preactivation[rows, j], features[rows, j],
                         logits[rows, j], torch.from_numpy(sites[rows]))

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
    return dict(prediction=prediction, final_state=state, trace=trace, scope=spec.scope, nonlinear_hidden_adaptation=True,
        released_rows_by_lead=pointers, update_days_by_lead=calls, basin_update_days=activity.tolist(),
        replay_rows_by_lead=replays, clipped_model_steps=clip_count, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], delays_days=[3, 9],
        history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for m in models for p in m.parameters()))
