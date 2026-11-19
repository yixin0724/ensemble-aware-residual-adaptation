"""Occurrence supervision with a detached prediction-cost metric.

For fixed input-dependent amplitudes, the extra score is a positive-definite
quadratic score on the three event probabilities. Stop-gradient only freezes
that metric in this update; it does not establish propriety or convergence of
the joint shared network. The original C and contribution APIs stay unchanged.
"""
import math
import numbers

import numpy as np
import torch
from torch.nn import functional as F

from . import conditional, contribution, dense
from .contribution import predict, training_targets


METRICS = ("brier", "unit_signed", "amplitude_signed")


def validate(metric, coefficient):
    if metric not in METRICS:
        raise ValueError("Unknown occurrence metric")
    if (isinstance(coefficient, bool) or not isinstance(coefficient, numbers.Real)
            or not math.isfinite(coefficient) or coefficient < 0):
        raise ValueError("coefficient must be finite and nonnegative")
    return metric, float(coefficient)


class OccurrenceCostDense(dense.DenseConditional):
    def __init__(self, metric="amplitude_signed", coefficient=1., kind="conditional", **kwargs):
        if kind != "conditional":
            raise ValueError("Occurrence cost retains C supervision")
        self.metric, self.coefficient = validate(metric, coefficient)
        super().__init__(kind=kind, **kwargs)

    def specification(self):
        return {**super().specification(), "family": "occurrence_cost_dense",
                "information": "forecast", "metric": self.metric,
                "coefficient": self.coefficient}


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "occurrence_cost_dense":
        return contribution.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history":
        raise ValueError("Expected dense history backbone")
    if spec.pop("information", "forecast") != "forecast":
        raise ValueError("Expected forecast information")
    return OccurrenceCostDense(**spec)


def occurrence_elements(output, residual, metric="amplitude_signed"):
    """Brier plus a signed-direction quadratic, without amplitude gradients.

The weight uses both predicted event amplitudes for every possible observed
class. It never selects a weight from the realized amplitude or label. At fixed
weights M=I+vv^T, v=(0,mu+,-mu-); unit_signed fixes v=(0,1,-1).
"""
    if metric not in METRICS:
        raise ValueError("Unknown occurrence metric")
    _, probability, magnitude, _ = conditional.decode(output)
    label = (residual > 1.).long() + 2 * (residual < -1.).long()
    delta = probability - F.one_hot(label, num_classes=3).to(output.dtype)
    brier = delta.square().sum(-1)
    if metric == "brier":
        return brier
    amplitude = magnitude.detach() if metric == "amplitude_signed" else torch.ones_like(magnitude)
    direction = amplitude[..., 0] * delta[..., 1] - amplitude[..., 1] * delta[..., 2]
    return brier + direction.square()


def loss_elements(output, residual, metric="amplitude_signed", coefficient=1.):
    metric, coefficient = validate(metric, coefficient)
    component = conditional.loss_elements(output, residual, "conditional")
    if coefficient == 0.:
        return component
    extra = occurrence_elements(output, residual, metric)
    alpha = coefficient / (1. + coefficient)
    return (1. - alpha) * component + alpha * extra


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, OccurrenceCostDense):
        return contribution.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        optimizer.zero_grad(set_to_none=True)
        raw = model(*[x[take] for x in inputs])
        loss = (loss_elements(raw, target[take], model.metric, model.coefficient)
                * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite occurrence-cost loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite occurrence-cost gradient")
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
    checks = contribution.verify_inference_contract(model, inputs, ds)
    if isinstance(model, OccurrenceCostDense):
        checks.update(metric=model.metric, coefficient=model.coefficient,
                      occurrence_metric_amplitude_gradient=False,
                      original_C_output_and_parameter_count=True)
    return checks
