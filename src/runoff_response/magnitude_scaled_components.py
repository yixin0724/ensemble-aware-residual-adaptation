"""Declared magnitude scores with the original conditional-scale decoder.

These are applications of existing mean-consistent scores. Model parameters,
point decoding, center labels and event labels are unchanged. A protocol must
choose the score, common shift, and data/selection procedure explicitly.
"""
import numpy as np
import torch
from torch.nn import functional as F

from . import amplitude, conditional, scaled_components
from .positive_mean_scores import shifted_gamma_deviance

RULES = ("mse", "positive_half_mse", "positive_poisson",
         "positive_shifted_gamma", "both_shifted_gamma")
GAMMA_RULES = ("positive_shifted_gamma", "both_shifted_gamma")


class MagnitudeConditional(scaled_components.ScaledConditional):
    def __init__(self, *args, magnitude_rule, magnitude_shift=None, **kwargs):
        if magnitude_rule not in RULES:
            raise ValueError("Undeclared magnitude score")
        if magnitude_rule in GAMMA_RULES:
            if (isinstance(magnitude_shift, bool) or not isinstance(magnitude_shift, (int, float))
                    or not np.isfinite(magnitude_shift) or magnitude_shift <= 0):
                raise ValueError("Shifted scores require an explicit positive common shift")
        elif magnitude_shift is not None:
            raise ValueError("A non-Gamma score must not silently carry a shift")
        super().__init__(*args, **kwargs)
        if self.kind != "conditional" or self.scale_risk != "component_Z" or self.normalizer != "conditional":
            raise ValueError("This comparison preserves the original conditional Z component setup")
        self.magnitude_rule = magnitude_rule
        self.magnitude_shift = magnitude_shift

    def specification(self):
        result = super().specification()
        result.update(family="magnitude_scale_conditional", magnitude_rule=self.magnitude_rule,
                      magnitude_shift=self.magnitude_shift)
        return result


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "magnitude_scale_conditional":
        return scaled_components.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history" or spec.pop("information", "forecast") != "forecast":
        raise ValueError("Retain the declared backbone and issued-weather information")
    return MagnitudeConditional(**spec)


def loss_elements(model, raw, residual, scales):
    if not isinstance(model, MagnitudeConditional) or model.magnitude_rule == "mse":
        # Exact baseline operation order, also used by the real-data replay.
        return scaled_components.loss_elements(model, raw, residual, scales)
    z = residual / model.threshold(scales)
    positive, negative = z > 1., z < -1.
    event = positive.long() + 2 * negative.long()
    occurrence = -F.log_softmax(raw[..., 1:4], dim=-1).gather(-1, event[..., None]).squeeze(-1)
    center = (torch.tanh(raw[..., 0]) - z.clamp(-1., 1.)).square()
    mu = F.softplus(raw[..., 4:6])
    positive_mse = positive * (mu[..., 0] - (z - 1.)).square()
    negative_mse = negative * (mu[..., 1] - (-z - 1.)).square()
    if model.magnitude_rule == "positive_half_mse":
        tail = 0.5 * positive_mse + negative_mse
    elif model.magnitude_rule == "positive_poisson":
        tail = amplitude.positive_deviance(raw[..., 4], z - 1., positive) + negative_mse
    else:
        positive_score = shifted_gamma_deviance(raw[..., 4], z - 1., positive, shift=model.magnitude_shift)
        negative_score = (shifted_gamma_deviance(raw[..., 5], -z - 1., negative, shift=model.magnitude_shift)
                          if model.magnitude_rule == "both_shifted_gamma" else negative_mse)
        tail = positive_score + negative_score
    return center + occurrence + tail


training_targets = scaled_components.training_targets
predict = scaled_components.predict


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    """Keep the original stochastic kernel except for the declared score."""
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        optimizer.zero_grad(set_to_none=True)
        sample = [x[take] for x in inputs]
        raw = model(*sample)
        loss = (loss_elements(model, raw, target[take], sample[-1]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite magnitude objective")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite magnitude gradient")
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
    result = scaled_components.verify_inference_contract(model, inputs, ds)
    if isinstance(model, MagnitudeConditional):
        result.update(magnitude_rule=model.magnitude_rule, magnitude_shift=model.magnitude_shift,
                      point_decoder_unchanged=True)
    return result
