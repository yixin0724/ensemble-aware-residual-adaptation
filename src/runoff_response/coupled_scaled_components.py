"""Existing component loss plus an explicit original-residual point risk.

This adapts the project's earlier joint-loss idea to frozen conditional
scales. The architecture and prediction map are exactly the scaled C model.
"""
import math

import numpy as np
import torch

from . import conditional, scaled_components as base


class CoupledScaledConditional(base.ScaledConditional):
    def __init__(self, *, point_coefficient=0.1, **kwargs):
        if (isinstance(point_coefficient, bool) or not math.isfinite(point_coefficient)
                or point_coefficient < 0):
            raise ValueError("Require a finite nonnegative point coefficient")
        kwargs.setdefault("kind", "conditional")
        kwargs.setdefault("normalizer", "conditional")
        kwargs.setdefault("scale_risk", "component_Z")
        if kwargs["kind"] != "conditional" or kwargs["scale_risk"] != "component_Z":
            raise ValueError("The coupled branch retains explicit component-Z supervision")
        super().__init__(**kwargs)
        self.point_coefficient = float(point_coefficient)

    def specification(self):
        return dict(super().specification(), family="coupled_scale_conditional",
                    point_coefficient=self.point_coefficient)


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "coupled_scale_conditional":
        return base.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history" or spec.pop("information", "forecast") != "forecast":
        raise ValueError("Retain the declared dense-history issued-weather model")
    return CoupledScaledConditional(**spec)


def loss_elements(model, raw, residual, scales):
    component = base.loss_elements(model, raw, residual, scales)
    if not isinstance(model, CoupledScaledConditional) or model.point_coefficient == 0:
        return component
    u, _, _, tail = conditional.decode(raw)
    point_error = model.threshold(scales)*(u+tail)-residual
    return component + model.point_coefficient*point_error.square()


training_targets = base.training_targets
predict = base.predict
verify_inference_contract = base.verify_inference_contract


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
            raise FloatingPointError("Nonfinite coupled component/point objective")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite coupled gradient")
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach())*len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum_norm)
