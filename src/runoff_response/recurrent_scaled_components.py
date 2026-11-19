"""Matched recurrent encoders with explicit frozen-scale information.

The signed-component objective, point objectives and CMAL density come from
the existing implementations. LSTM is an ordinary alternate representation,
not an additional original contribution. Old dense builders are unchanged.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import conditional, initialization, mean_distribution
from .scaled_components import ScaleInputs


class RecurrentScaleInputs(ScaleInputs):
    """Reuse the real scale-conditioned head path, with recurrent validation.

Concrete classes explicitly initialize their established recurrent parent:
the older ScaleInputs constructor deliberately permits only dense C/Huber.
This extension adds MSE and CMAL without relaxing that historical contract.
"""

    def _initialize_scales(self, normalizer, scale_risk):
        if not isinstance(self.encoder, nn.LSTM):
            raise ValueError("A real LSTM encoder is required")
        if (self.encoder.input_size, self.encoder.hidden_size,
            self.encoder.num_layers, self.encoder.bidirectional,
            self.encoder.batch_first, self.encoder.proj_size) != (6, 32, 1, False, True, 0):
            raise ValueError("Use the declared single-layer 6-to-32 recurrent encoder")
        self.normalizer, self.scale_risk = normalizer, scale_risk
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed() + 40602)
            self.scale_readouts = nn.ModuleList([
                nn.Linear(2, self.widths[0], bias=False)
                for _ in range(4 if hasattr(self, "center_heads") else 2)])
            for layer in self.scale_readouts:
                nn.init.zeros_(layer.weight)

    def forward(self, sequence, *other_inputs):
        if sequence.ndim != 3 or tuple(sequence.shape[1:]) != (self.context_length, 6):
            raise ValueError(f"Expected (batch, {self.context_length}, 6) historical sequence")
        if len(other_inputs) != 6:
            raise ValueError("Require the six declared state/weather/scale inputs")
        return ScaleInputs.forward(self, sequence, *other_inputs)

    def _specification(self, original, family):
        return dict(original, family=family, backbone="lstm_history",
                    information="forecast", normalizer=self.normalizer,
                    scale_risk=self.scale_risk)


class RecurrentConditional(RecurrentScaleInputs, initialization.InitializedConditional):
    def __init__(self, kind="conditional", widths=(96, 32), context_length=128,
                 initial_forget_bias=3., normalizer="conditional", scale_risk="component_Z"):
        if (kind, scale_risk) not in (("conditional", "component_Z"), ("product_mse", "point_R")):
            raise ValueError("Keep the component objective or its same-parameterization point control")
        if normalizer not in ("unit", "station", "conditional"):
            raise ValueError("Unknown frozen threshold")
        initialization.InitializedConditional.__init__(self, kind=kind, widths=widths,
            context_length=context_length, initial_forget_bias=initial_forget_bias)
        self._initialize_scales(normalizer, scale_risk)

    def specification(self):
        return self._specification(initialization.InitializedConditional.specification(self),
                                   "recurrent_scale_conditional")


class RecurrentPoint(RecurrentScaleInputs, initialization.InitializedResponse):
    def __init__(self, kind="plain_huber", architecture="shared", widths=(192, 32),
                 context_length=128, initial_forget_bias=3., normalizer="unit", scale_risk="huber_R"):
        if (kind, scale_risk) not in (("plain_huber", "huber_R"), ("plain_mse", "point_R")):
            raise ValueError("Use the ordinary MSE or Huber point objective")
        if normalizer != "unit" or architecture != "shared":
            raise ValueError("Ordinary points use unit threshold and the shared encoder")
        initialization.InitializedResponse.__init__(self, kind=kind, architecture=architecture,
            widths=widths, context_length=context_length, initial_forget_bias=initial_forget_bias)
        self._initialize_scales(normalizer, scale_risk)

    def specification(self):
        return self._specification(initialization.InitializedResponse.specification(self),
                                   "recurrent_scale_response")


class RecurrentCMAL(RecurrentScaleInputs, mean_distribution.MeanDistributionResponse):
    def __init__(self, density="cmal", components=3, parameterization="component_mean",
                 target_noise=.05, widths=(192, 32), context_length=128,
                 initial_forget_bias=3., epsilon=1e-5, normalizer="unit", scale_risk="cmal_nll"):
        if (density, components, parameterization, normalizer, scale_risk) != (
                "cmal", 3, "component_mean", "unit", "cmal_nll") or epsilon != 1e-5:
            raise ValueError("Preserve the declared three-component CMAL mean control")
        mean_distribution.MeanDistributionResponse.__init__(self, density=density,
            components=components, parameterization=parameterization, target_noise=target_noise,
            widths=widths, context_length=context_length, initial_forget_bias=initial_forget_bias,
            epsilon=epsilon)
        self._initialize_scales(normalizer, scale_risk)

    def specification(self):
        return self._specification(mean_distribution.MeanDistributionResponse.specification(self),
                                   "recurrent_scale_cmal")


def build_model(specification):
    spec = dict(specification)
    if spec.pop("backbone", None) != "lstm_history" or spec.pop("information", None) != "forecast":
        raise ValueError("Require explicit recurrent architecture and forecast information identities")
    classes = dict(recurrent_scale_conditional=RecurrentConditional,
                   recurrent_scale_response=RecurrentPoint, recurrent_scale_cmal=RecurrentCMAL)
    family = spec.pop("family", None)
    if family not in classes:
        raise ValueError(f"Unknown recurrent family {family}")
    return classes[family](**spec)


def normalized_prediction(model, raw):
    if isinstance(model, RecurrentConditional):
        center, _, _, tail = conditional.decode(raw)
        return center + tail
    if isinstance(model, RecurrentCMAL):
        return mean_distribution.mixture_mean(raw, model.density, model.components, model.epsilon)
    if isinstance(model, RecurrentPoint):
        return raw.sum(dim=-1)
    raise ValueError("Use the explicit recurrent model classes")


def loss_elements(model, raw, residual, scales):
    tau = model.threshold(scales)
    if model.scale_risk == "component_Z":
        return conditional.loss_elements(raw, residual / tau, "conditional")
    if model.scale_risk == "cmal_nll":
        return mean_distribution.loss_elements(raw, residual, model.density,
                                              model.components, model.epsilon)
    correction = tau * normalized_prediction(model, raw)
    if model.scale_risk == "point_R":
        return (correction - residual).square()
    if model.scale_risk == "huber_R":
        return F.smooth_l1_loss(correction, residual, beta=1., reduction="none")
    raise ValueError(model.scale_risk)


def training_targets(ds, model):
    if isinstance(model, RecurrentCMAL):
        # The original relative target noise scales with Q/s, not residual R.
        # Keep [R, Q/s] as a separate last axis for each of the two horizons.
        return mean_distribution.training_targets(ds, model)
    return torch.tensor((ds["y"] - ds["base"]) / ds["scale"], dtype=torch.float32)


def predict(model, inputs, ds, batch=256):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds["base"]), batch):
            small = [x[start:start+batch] for x in inputs]
            raw = model(*small)
            point = normalized_prediction(model, raw).numpy().astype(np.float64)
            tau = model.threshold(small[-1]).numpy().astype(np.float64)
            values.append(tau * point)
    result = np.maximum(ds["base"] + ds["scale"] * np.concatenate(values), 0.)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite recurrent point prediction")
    return result


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        sample = [x[take] for x in inputs]
        raw = model(*sample)
        residual = (mean_distribution.noisy_target(target[take], model.target_noise)
                    if isinstance(model, RecurrentCMAL) else target[take])
        loss = (loss_elements(model, raw, residual, sample[-1]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite recurrent training objective")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite recurrent gradient")
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total / len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    sample = [x[:128].clone() for x in inputs]
    model.eval()
    with torch.inference_mode():
        before = model(*sample)
        changed = [x.clone() for x in sample]
        changed[2][:, 1] += 19.
        changed[4] *= -9.
        changed[5][:, 1] += 13.
        changed[6][:, 1] *= 7.
        if not torch.equal(before[:, 0], model(*changed)[:, 0]):
            raise AssertionError("D+1 reads the other horizon's weather or scale")
        if not torch.equal(model.threshold(sample[-1])[:, 0], model.threshold(changed[-1])[:, 0]):
            raise AssertionError("D+1 threshold reads the other horizon")
    small = {k: v[:128] for k, v in ds.items()}
    prediction = predict(model, sample, small)
    without_labels = {k: v for k, v in small.items() if k not in ("y", "q90")}
    np.testing.assert_array_equal(prediction, predict(model, sample, without_labels))
    return dict(backbone="lstm_history", real_lstm=isinstance(model.encoder, nn.LSTM),
                context_length=model.context_length, initial_forget_bias=model.initial_forget_bias,
                d1_prefix_and_scale_isolated=True, inference_independent_of_labels=True,
                normalizer=model.normalizer, scale_risk=model.scale_risk,
                no_hidden_state_carried_between_issued_forecasts=True)
