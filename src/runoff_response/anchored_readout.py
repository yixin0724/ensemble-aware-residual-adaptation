"""Event-amplitude teacher anchoring for delayed local readout learning."""
from dataclasses import dataclass
import hashlib
import math
import numpy as np
import torch
from torch.nn import functional as F
from .basin_readout_v2 import BasinReadoutSpec, BasinDelta, IndependentAdamW
from .basin_readout_v2 import stream as established_stream
from .online_readout import ReadoutDelta, channel_layout, elements, point
from .online_readout import stream as original_stream
from .conditional import decode


@dataclass(frozen=True)
class AnchoredReadoutSpec(BasinReadoutSpec):
    policy: str = "conditional"
    alpha: float = .5

    def __post_init__(self):
        super().__post_init__()
        if self.policy not in ("conditional", "mean_teacher", "half_amplitude"):
            raise ValueError("Unknown teacher/weight policy")
        if not math.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
            raise ValueError("Teacher weight must lie in [0,1]")
        if self.policy == "half_amplitude" and self.loss != "components":
            raise ValueError("Amplitude weighting needs explicit component supervision")
        if self.policy == "mean_teacher" and self.loss == "components":
            raise ValueError("Mean-target smoothing is not the component-weight control")


def anchored_elements(output, residual, family, loss, policy, alpha, magnitude=None, teacher_raw=None, noise=None):
    if alpha == 0:
        return elements(output, residual if noise is None else residual + noise, family, loss)
    if loss == "components":
        if family not in ("C", "product") or policy not in ("conditional", "half_amplitude"):
            raise ValueError("Invalid component anchoring")
        center, _, amplitude, _ = decode(output)
        positive, negative = residual > 1., residual < -1.
        label = positive.long() + 2 * negative.long()
        occurrence = -F.log_softmax(output[..., 1:4], dim=-1).gather(-1,label[...,None]).squeeze(-1)
        # Labels remain those of the actual residual, even arbitrarily near a threshold.
        targets = torch.stack((residual - 1., -residual - 1.), dim=-1)
        mask = torch.stack((positive, negative), dim=-1)
        if policy == "conditional":
            targets = (1.-alpha)*targets + alpha*magnitude
            amplitude_loss = (mask*(amplitude-targets).square()).sum(-1)
        else:
            amplitude_loss = (1.-alpha)*(mask*(amplitude-targets).square()).sum(-1)
        return (center-residual.clamp(-1.,1.)).square() + occurrence + amplitude_loss
    if policy == "conditional":
        proxy = residual.clamp(-1.,1.) + magnitude[...,0]*(residual>1.) - magnitude[...,1]*(residual < -1.)
    elif policy == "mean_teacher":
        proxy = teacher_raw
    else:
        raise ValueError("Noncomponent policy cannot reweight amplitude loss")
    target = (1.-alpha)*residual + alpha*proxy
    if noise is not None:
        target = target + noise
    return elements(output,target,family,loss)


def stream(ds, cache, family, spec, seed, guard=None):
    # Reuse the established input contract without running any old adaptation.
    baseline = original_stream(ds, cache, family, None, seed)
    if spec is None:
        return baseline
    if not isinstance(spec, AnchoredReadoutSpec):
        raise TypeError("AnchoredReadoutSpec required")
    if spec.alpha == 0:
        ordinary = BasinReadoutSpec(spec.loss,spec.scope,spec.learning_rate,spec.weight_decay,spec.replay_days,spec.replay_rows)
        return established_stream(ds,cache,family,ordinary,seed,guard)
    teacher_raw = torch.tensor(cache["raw"],dtype=torch.float32)
    teacher_magnitude = None
    if spec.policy == "conditional":
        mu = np.asarray(cache.get("magnitude"))
        if mu.shape != np.shape(cache["raw"]) + (2,) or not np.isfinite(mu).all() or np.any(mu < 0):
            raise ValueError("Finite nonnegative issued teacher magnitudes required")
        teacher_magnitude = torch.tensor(mu,dtype=torch.float32)
        if not bool(torch.isfinite(teacher_magnitude).all()):
            raise ValueError("Teacher magnitudes cannot be represented in float32")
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
                noise = None
                if spec.loss == "likelihood":
                    noise = .05 * torch.tensor(observed / ds["scale"][take,j],dtype=torch.float32) * torch.randn(residual.shape,generator=generators[j])
                count = np.bincount(sites[take], minlength=basins)
                weight = torch.tensor(1. / count[sites[take]], dtype=torch.float32)
                optimizer = optimizers[j]
                optimizer.zero_grad()
                losses = anchored_elements(forward(j,take),residual,family,spec.loss,spec.policy,spec.alpha,
                    magnitude=None if teacher_magnitude is None else teacher_magnitude[take,j],
                    teacher_raw=teacher_raw[take,j],noise=noise)
                loss = (losses * weight).sum()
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
        teacher_policy=spec.policy, teacher_alpha=spec.alpha, teacher_is_fixed_issued_prediction=True,
        deterministic_algorithms_enabled=torch.are_deterministic_algorithms_enabled(),
        released_rows_by_lead=pointers, update_days_by_lead=calls, basin_update_days=activity.tolist(),
        replay_rows_by_lead=replays, clipped_model_steps=clip_count, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], delays_days=[3, 9],
        history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for m in models for p in m.parameters()))
