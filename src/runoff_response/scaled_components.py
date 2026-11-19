"""Frozen conditional residual scales with explicit component/point objectives.

The scale estimator lives outside this module. Its two positive inputs are
(shrunk conditional amplitude, training-station amplitude) for each lead.
Neither the auxiliary features nor the threshold receives a runoff gradient.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import conditional, dense

NORMALIZERS = ("unit", "station", "conditional")
RISKS = ("component_Z", "component_raw", "point_R", "point_Z", "huber_R")


class ScaleInputs:
    def __init__(self, *args, normalizer="conditional", scale_risk="component_Z", **kwargs):
        if normalizer not in NORMALIZERS or scale_risk not in RISKS:
            raise ValueError("Undeclared threshold or objective")
        super().__init__(*args, **kwargs)
        self.normalizer, self.scale_risk = normalizer, scale_risk
        is_component = hasattr(self, "center_heads")
        if is_component:
            if self.kind not in ("conditional", "product_mse") or scale_risk == "huber_R":
                raise ValueError("Unsupported component-head objective")
        elif self.kind != "plain_huber" or scale_risk != "huber_R" or normalizer != "unit":
            raise ValueError("The ordinary control is unit-scale Huber")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+40602)
            self.scale_readouts = nn.ModuleList([
                nn.Linear(2, self.widths[0], bias=False) for _ in range(4 if is_component else 2)])
            for layer in self.scale_readouts:
                nn.init.zeros_(layer.weight)

    def threshold(self, scales):
        scales = scales.detach()
        if scales.ndim != 3 or tuple(scales.shape[1:]) != (2, 2):
            raise ValueError("Expected two positive auxiliary scales per lead")
        if not bool(torch.isfinite(scales).all()) or not bool((scales > 0).all()):
            raise ValueError("Frozen scales must be finite and positive")
        if self.normalizer == "unit":
            return torch.ones_like(scales[..., 0])
        return scales[..., 1 if self.normalizer == "station" else 0]

    def _head(self, head, x, log_scale, index):
        value = head[0](x) + self.scale_readouts[index](log_scale)
        for layer in head[1:]:
            value = layer(value)
        return value

    def forward(self, sequence, state, season, path1, path7, base_state, scales):
        self.threshold(scales)
        log_scale = torch.log(scales.detach())
        hidden = self.encoder(sequence)[1][0][-1]
        history = torch.cat((hidden, state), dim=1)
        values = []
        for j, weather in enumerate((path1, path7)):
            x = torch.cat((history, season[:, j], base_state[:, j], weather), dim=1)
            if hasattr(self, "center_heads"):
                center = self._head(self.center_heads[j], x, log_scale[:, j], j)
                tail = self._head(self.tail_heads[j], x, log_scale[:, j], j+2)
                values.append(torch.cat((center, tail), dim=-1))
            else:
                values.append(self._head(self.heads[j], x, log_scale[:, j], j))
        return torch.stack(values, dim=1)

    def specification(self):
        value = super().specification()
        value.update(family="scale_conditional" if hasattr(self, "center_heads") else "scale_response",
                     normalizer=self.normalizer, scale_risk=self.scale_risk, information="forecast")
        return value


class ScaledConditional(ScaleInputs, dense.DenseConditional):
    pass


class ScaledPoint(ScaleInputs, dense.DenseResponse):
    pass


def build_model(specification):
    spec = dict(specification)
    family = spec.get("family")
    if family not in ("scale_conditional", "scale_response"):
        return dense.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history" or spec.pop("information", "forecast") != "forecast":
        raise ValueError("Retain the declared dense history and issued-weather inputs")
    return (ScaledConditional if family == "scale_conditional" else ScaledPoint)(**spec)


def normalized_prediction(model, raw):
    if isinstance(model, ScaledConditional):
        center, _, _, tail = conditional.decode(raw)
        return center + tail
    return raw.sum(dim=-1)


def loss_elements(model, raw, residual, scales):
    tau = model.threshold(scales)
    if model.scale_risk in ("component_Z", "component_raw"):
        value = conditional.loss_elements(raw, residual/tau, "conditional")
        return value if model.scale_risk == "component_Z" else tau.square()*value
    point = normalized_prediction(model, raw)
    if model.scale_risk == "point_Z":
        return (point-residual/tau).square()
    correction = tau*point
    if model.scale_risk == "point_R":
        return (correction-residual).square()
    if model.scale_risk == "huber_R":
        return F.smooth_l1_loss(correction, residual, beta=1., reduction="none")
    raise ValueError(model.scale_risk)


def training_targets(ds, model):
    return torch.tensor((ds["y"]-ds["base"])/ds["scale"], dtype=torch.float32)


def predict(model, inputs, ds, batch=256):
    if not isinstance(model, ScaleInputs):
        return dense.predict(model, inputs, ds, batch)
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds["base"]), batch):
            small = [x[start:start+batch] for x in inputs]
            raw = model(*small)
            z = normalized_prediction(model, raw).numpy().astype(np.float64)
            tau = model.threshold(small[-1]).numpy().astype(np.float64)
            values.append(tau*z)
    prediction = np.maximum(ds["base"]+ds["scale"]*np.concatenate(values), 0.)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite scaled-component runoff prediction")
    return prediction


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        sample = [x[take] for x in inputs]
        raw = model(*sample)
        loss = (loss_elements(model, raw, target[take], sample[-1])*weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite scaled-component objective")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite scaled-component gradient")
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach())*len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    model.eval()
    sample = [x[:128].clone() for x in inputs]
    with torch.inference_mode():
        before = model(*sample)
        changed = [x.clone() for x in sample]
        changed[2][:, 1] += 19.
        changed[4] *= -9.
        changed[5][:, 1] += 13.
        changed[6][:, 1] *= 7.
        if not torch.equal(before[:, 0], model(*changed)[:, 0]):
            raise AssertionError("D+1 uses D+7-only features or scales")
        if not torch.equal(model.threshold(sample[-1])[:, 0], model.threshold(changed[-1])[:, 0]):
            raise AssertionError("D+1 decoding uses the other lead's scale")
    small = {k: v[:128] for k, v in ds.items()}
    first = predict(model, sample, small)
    altered = {**small, "y": np.full_like(small["y"], np.nan), "q90": np.full_like(small["q90"], -99.)}
    if not np.array_equal(first, predict(model, sample, altered)):
        raise AssertionError("Prediction uses evaluation labels")
    return dict(d1_prefix_and_scale_isolated=True, inference_independent_of_labels=True,
                frozen_scale_has_no_runoff_gradient=True, normalizer=model.normalizer,
                scale_risk=model.scale_risk, context_length=model.context_length)
