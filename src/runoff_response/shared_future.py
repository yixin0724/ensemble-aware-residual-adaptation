"""Lead-shared signed responses with explicit endpoint/intermediate loss masks.

All leads share the same history encoder and two response branches. This is
a statistical lead-conditioned MLP, not a recurrent/physical hydrograph model.
The caller supplies frozen references and prefix-safe conditional scales.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn

from . import conditional
from .dense import DenseHistoryEncoder
from .scaled_nonlinear_readout import decode_Q, validate

LEADS = tuple(range(1, 8))
ENDPOINTS = (0, 6)
MIDDLE = (1, 2, 3, 4, 5)


def canonical_weather(ds, scalers):
    """Preserve a short issued prefix even if the long forecast is unavailable."""
    for key in ("mean", "std"):
        np.testing.assert_array_equal(np.asarray(scalers["path1"][key])[6:],
                                      np.asarray(scalers["path7"][key])[6:14])
    n = len(ds["issue"])
    short = ds["path1"][:, 6:].reshape(n, 4, 2)
    weather = ds["path7"][:, 6:].reshape(n, 10, 2).copy()
    available = ds.get("input_available", np.ones((n, 2), dtype=bool))
    both = available.all(axis=1)
    np.testing.assert_array_equal(short[both], weather[both, :4])
    weather[available[:, 0], :4] = short[available[:, 0]]
    if not np.isfinite(weather).all():
        raise ValueError("Finite placeholders must accompany independent issuance masks")
    return weather


def interpolate_endpoints(values):
    """New linear reference/normalizer; exact endpoint bytes are retained."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim < 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("Supply two finite endpoint quantities per row")
    weights = (np.arange(7, dtype=np.float64) / 6).reshape(1, 7, *([1] * (x.ndim - 2)))
    result = (1 - weights) * x[:, :1] + weights * x[:, 1:2]
    result[:, ENDPOINTS] = x
    return result


def reference_metadata(ds, preprocessing, scalers):
    """Only known history, forecasts and calendar enter these seven-lead inputs."""
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    if not len(issue) or np.isnat(issue).any():
        raise ValueError("Nonempty finite issue calendar required")
    base, scale = (interpolate_endpoints(ds[key]) for key in ("base", "scale"))
    if (base < 0).any() or (scale <= 0).any():
        raise ValueError("Nonnegative references and positive normalizers required")
    target_date = issue[:, None] + np.asarray(LEADS, dtype="timedelta64[D]")
    np.testing.assert_array_equal(target_date[:, ENDPOINTS], ds["target_date"])
    raw = np.stack((base / scale, (base - ds["anchor"][:, None]) / scale, np.log1p(base)), axis=-1)
    mean = interpolate_endpoints(np.asarray(preprocessing["base_state_mean"])[None])[0]
    std = interpolate_endpoints(np.asarray(preprocessing["base_state_std"])[None])[0]
    if (std <= 0).any():
        raise ValueError("Positive frozen reference-feature standardizers required")
    base_state = ((raw - mean) / std).astype(np.float32)
    # Original features are rounded to eight decimal places before scaling.
    doy = (target_date - target_date.astype("datetime64[Y]")).astype(int)
    calendar = np.round(np.stack([f(doy * 2 * np.pi * k / 365.25)
        for k in (1, 2) for f in (np.sin, np.cos)], axis=-1), 8)
    mean = interpolate_endpoints(np.asarray(scalers["season"]["mean"])[None])[0]
    std = interpolate_endpoints(np.asarray(scalers["season"]["std"])[None])[0]
    if (std <= 0).any():
        raise ValueError("Positive frozen calendar standardizers required")
    calendar = ((calendar - mean) / std).astype(np.float32)
    np.testing.assert_allclose(base_state[:, ENDPOINTS], ds["base_state"], rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(calendar[:, ENDPOINTS], ds["season"], rtol=2e-6, atol=2e-6)
    base_state[:, ENDPOINTS] = ds["base_state"]
    calendar[:, ENDPOINTS] = ds["season"]
    return dict(base=base, scale=scale, base_state=base_state, season=calendar,
                target_date=target_date, maturity=target_date + np.timedelta64(2, "D"))


class SharedFutureComponents(nn.Module):
    """Two shared 96/32 SiLU branches; no per-lead learnable parameters."""

    def __init__(self, *, supervision="C", context_length=128, state_width=77,
                 widths=(96, 32), dense_hidden=128, dense_dropout=.1):
        super().__init__()
        if supervision not in ("C", "R", "Z") or len(widths) != 2 or min(widths) < 1:
            raise ValueError("Declare matched C/R/Z supervision and two positive widths")
        self.supervision, self.context_length = supervision, context_length
        self.state_width, self.widths = int(state_width), tuple(widths)
        self.dense_hidden, self.dense_dropout = dense_hidden, dense_dropout
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed())
            self.encoder = DenseHistoryEncoder(context_length, dense_hidden, dense_dropout, True)
        # History, state, calendar, B metadata, weather positions, masks, lead.
        inputs = 32 + state_width + 4 + 3 + 20 + 10 + 1
        self.branches = nn.ModuleList()
        for channels in (1, 5):
            head = nn.Sequential(nn.Linear(inputs, widths[0]), nn.SiLU(),
                                 nn.Linear(widths[0], widths[1]), nn.SiLU(),
                                 nn.Linear(widths[1], channels))
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            self.branches.append(head)
        with torch.no_grad():
            self.branches[1][-1].bias[:3] = torch.tensor([math.log(.95), math.log(.025), math.log(.025)])
            self.branches[1][-1].bias[3:] = math.log(math.expm1(1.))
        self.scale_readouts = nn.ModuleList([nn.Linear(2, widths[0], bias=False) for _ in range(2)])
        for layer in self.scale_readouts:
            nn.init.zeros_(layer.weight)
        self.register_buffer("prefix", torch.arange(10)[None] < (torch.arange(7)[:, None] + 4), persistent=False)
        self.register_buffer("lead_coordinate", torch.arange(7, dtype=torch.float32) / 6, persistent=False)

    def threshold(self, scales):
        if scales.ndim != 3 or tuple(scales.shape[1:]) != (7, 2):
            raise ValueError("Seven explicit conditional and station scales required")
        scales = scales.detach()
        if not bool(torch.isfinite(scales).all()) or not bool((scales > 0).all()):
            raise ValueError("Scales must be finite and strictly positive")
        return scales[..., 0]

    def forward_leads(self, sequence, state, season, weather, base_state, scales,
                      *, indices=ENDPOINTS, capture=False):
        if not indices or any(i not in range(7) for i in indices) or len(set(indices)) != len(indices):
            raise ValueError("Unique declared lead indices required")
        n, count = len(sequence), len(indices)
        if (state.shape != (n, self.state_width) or season.shape != (n, 7, 4)
                or weather.shape != (n, 10, 2) or base_state.shape != (n, 7, 3)):
            raise ValueError("Aligned history and seven-lead metadata required")
        self.threshold(scales)
        ix = list(indices)
        hidden = self.encoder(sequence)[1][0][-1]
        mask = self.prefix[ix]
        path = torch.where(mask[None, :, :, None], weather[:, None], torch.zeros_like(weather[:, None]))
        x = torch.cat((hidden[:, None].expand(-1, count, -1), state[:, None].expand(-1, count, -1),
                       season[:, ix], base_state[:, ix], path.flatten(2),
                       mask[None].to(hidden.dtype).expand(n, -1, -1),
                       self.lead_coordinate[ix][None, :, None].expand(n, -1, -1)), dim=-1)
        log_scale = torch.log(scales[:, ix].detach())
        outputs, records = [], []
        for head, scale_layer in zip(self.branches, self.scale_readouts):
            earlier = head[1](head[0](x) + scale_layer(log_scale))
            preactivation = head[2](earlier)
            features = head[3](preactivation)
            outputs.append(head[4](features))
            if capture:
                records.append(dict(earlier=earlier, preactivation=preactivation, features=features))
        raw = torch.cat(outputs, dim=-1)
        return (raw, records) if capture else raw

    def forward(self, *inputs):
        return self.forward_leads(*inputs)

    def forward_all(self, *inputs):
        return self.forward_leads(*inputs, indices=tuple(range(7)))

    def specification(self):
        return dict(family="shared_future_components_v1", supervision=self.supervision,
                    context_length=self.context_length, state_width=self.state_width,
                    widths=list(self.widths), dense_hidden=self.dense_hidden,
                    dense_dropout=self.dense_dropout)


def build_model(specification):
    spec = dict(specification)
    if spec.pop("family") != "shared_future_components_v1":
        raise ValueError("Expected the shared-future specification")
    return SharedFutureComponents(**spec)


def training_targets(ds, model=None):
    y, base, scale, weight = (ds["daily_" + k] for k in ("y", "base", "scale", "weight"))
    if any(v.shape != (len(y), 7) for v in (y, base, scale, weight)):
        raise ValueError("Seven aligned labels, references, scales and weights required")
    valid = weight > 0
    if not np.isfinite(y[valid]).all() or not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("Finite observed labels and nonnegative explicit weights required")
    residual = np.where(valid, (y - base) / scale, 0.)
    return torch.tensor(np.stack((residual, -base / scale), axis=-1), dtype=torch.float32)


def loss_elements(model, raw, target, scales):
    if raw.shape[:-1] != target.shape[:-1] or target.shape[-1] != 2 or scales.shape != target.shape:
        raise ValueError("Align logits, R/lower targets and two frozen scales")
    residual, lower = target.unbind(-1)
    tau = scales[..., 0].detach()
    if model.supervision == "C":
        return conditional.loss_elements(raw, residual / tau, "conditional")
    center, _, _, tail = conditional.decode(raw)
    correction = tau * (center + tail)
    correction = torch.where(correction < lower, lower, correction)
    error = correction - residual
    if model.supervision == "Z":
        error = error / tau
    return error.square()


def objective_parts(model, raw, target, weight, scales, coefficient):
    if coefficient not in (0., 1.) or weight.shape != target.shape[:2] or raw.shape[1:] != (7, 6):
        raise ValueError("Use the frozen E/F7 masks, seven logits and explicit weights")
    end = list(ENDPOINTS)
    main = (loss_elements(model, raw[:, end], target[:, end], scales[:, end]) * weight[:, end]).mean()
    extra = torch.zeros((), dtype=main.dtype, device=main.device)
    if coefficient:
        mid = list(MIDDLE)
        extra = (loss_elements(model, raw[:, mid], target[:, mid], scales[:, mid]) * weight[:, mid]).mean()
    return main, extra


def train_epoch(model, optimizer, inputs, target, weight, rng, guard, *, coefficient):
    model.train()
    order = rng.permutation(len(target))
    main_total = mid_total = 0.
    clipped = batches = 0
    maximum_norm = 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        sample = [x[take] for x in inputs]
        optimizer.zero_grad(set_to_none=True)
        raw = model.forward_all(*sample)
        main, middle = objective_parts(model, raw, target[take], weight[take], sample[-1], coefficient)
        loss = main + coefficient * middle
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite shared-future loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not math.isfinite(norm):
            raise FloatingPointError("Nonfinite shared-future gradient")
        optimizer.step()
        main_total += float(main.detach()) * len(take)
        mid_total += float(middle.detach()) * len(take)
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    main, middle = main_total / len(target), mid_total / len(target)
    return dict(loss=main + coefficient * middle, main_loss=main, middle_loss=middle,
                coefficient=coefficient, clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum_norm)


def predict(model, inputs, ds, batch=256):
    model.eval()
    correction = []
    with torch.inference_mode():
        for start in range(0, len(ds["base"]), batch):
            sample = [x[start:start + batch] for x in inputs]
            raw = model(*sample)
            center, _, _, tail = conditional.decode(raw)
            e = (center + tail).cpu().numpy().astype(np.float64)
            tau = model.threshold(sample[-1])[:, list(ENDPOINTS)].cpu().numpy().astype(np.float64)
            correction.append(tau * e)
    result = np.maximum(ds["base"] + ds["scale"] * np.concatenate(correction), 0.)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite shared-future prediction")
    return result


def extract_cache(model, inputs, ds, family, expected, *, common_count, latest_fit_maturity, guard=None):
    """Explicit shared activations; two independent local heads remain unchanged."""
    n = len(ds["issue"])
    cutoff = np.datetime64(latest_fit_maturity, "D")
    if (not n or common_count != n or np.isnat(cutoff) or cutoff > ds["issue"].min()
            or family not in ("C", "product")):
        raise ValueError("Use an aligned full grid and a mature component checkpoint")
    a, b = model.widths
    result = dict(earlier=np.empty((n, 2, 2, a), np.float32),
        preactivation=np.empty((n, 2, 2, b), np.float32), features=np.empty((n, 2, 2, b), np.float32),
        logits=np.empty((n, 2, 6), np.float32), raw=np.empty((n, 2), np.float64),
        threshold=np.empty((n, 2), np.float32), output_weights={}, raw_units="Z", threshold_frozen=True,
        family=family, latest_fit_maturity=str(cutoff), threshold_mode="conditional",
        shared_region_head=True, independent_local_endpoint_heads=True, common_count=n)
    for j in (0, 1):
        for branch, head in enumerate(model.branches):
            result["output_weights"][f"{j}_{branch}"] = head[-1].weight.detach().cpu().numpy().copy()
    model.eval()
    with torch.inference_mode():
        for start in range(0, n, 256):
            stop = min(start + 256, n)
            sample = [x[start:stop] for x in inputs]
            raw, records = model.forward_leads(*sample, capture=True)
            center, _, _, tail = conditional.decode(raw)
            result["raw"][start:stop] = (center + tail).cpu().numpy().astype(np.float64)
            result["logits"][start:stop] = raw.cpu().numpy()
            result["threshold"][start:stop] = model.threshold(sample[-1])[:, list(ENDPOINTS)].cpu().numpy()
            for branch, record in enumerate(records):
                for key, value in record.items():
                    result[key][start:stop, :, branch] = value.cpu().numpy()
            if guard is not None:
                guard.check()
    validate(ds, result, family)
    np.testing.assert_array_equal(decode_Q(ds, result["raw"], result["threshold"]), expected)
    result["saved_model_prediction_recovered_bitwise"] = True
    return result


def verify_inference_contract(model, inputs, ds):
    model.eval()
    small = [x[:128].clone() for x in inputs]
    with torch.inference_mode():
        before = model.forward_all(*small)
        for j in range(7):
            changed = [x.clone() for x in small]
            changed[3][:, j + 4:] += 31.
            other = [i for i in range(7) if i != j]
            changed[2][:, other] += 9.
            changed[4][:, other] -= 17.
            changed[5][:, other] *= 4.
            if not torch.equal(before[:, j], model.forward_all(*changed)[:, j]):
                raise AssertionError(f"Lead {j+1} reads other leads or a weather suffix")
    data = {k: v[:128] for k, v in ds.items()}
    first = predict(model, small, data)
    for key in ("y", "q90", "daily_y"):
        if key in data:
            data[key] = np.full_like(data[key], np.nan)
    np.testing.assert_array_equal(first, predict(model, small, data))
    return dict(all_seven_prefixes_isolated=True, other_lead_metadata_isolated=True,
                inference_independent_of_labels=True, scales_detached=True,
                shared_response_parameters=True, no_future_Q_feedback=True)
