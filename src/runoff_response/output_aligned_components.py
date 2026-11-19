"""Component supervision with a point loss in R/Z and optional Q>=0 alignment.

These are declared adaptations of ordinary normalization and nonnegative
projection, not a new optimizer or an altered prediction architecture.
"""
import math

import numpy as np
import torch

from . import conditional, coupled_scaled_components as prior, scaled_components as base


class OutputAlignedConditional(base.ScaledConditional):
    def __init__(self, *, point_coordinate="R", project_nonnegative=True,
                 point_coefficient=.1, **kwargs):
        if point_coordinate not in ("R", "Z") or not isinstance(project_nonnegative, bool):
            raise ValueError("Declare the R/Z point coordinate and a boolean projection")
        if (isinstance(point_coefficient, bool) or not math.isfinite(point_coefficient)
                or point_coefficient < 0):
            raise ValueError("The point coefficient must be finite and nonnegative")
        kwargs.setdefault("kind", "conditional")
        kind = kwargs["kind"]
        if kind not in ("conditional", "product_mse"):
            raise ValueError("Use component supervision or the same-head point control")
        expected = "component_Z" if kind == "conditional" else "point_"+point_coordinate
        kwargs.setdefault("normalizer", "conditional")
        kwargs.setdefault("scale_risk", expected)
        if kwargs["scale_risk"] != expected:
            raise ValueError("The component/control objective must match its declared role")
        if kind == "product_mse" and point_coefficient != 1:
            raise ValueError("The ordinary point control has coefficient one")
        super().__init__(**kwargs)
        self.point_coordinate = point_coordinate
        self.project_nonnegative = project_nonnegative
        self.point_coefficient = float(point_coefficient)

    def specification(self):
        return dict(super().specification(), family="output_aligned_scale_conditional",
                    point_coordinate=self.point_coordinate,
                    project_nonnegative=self.project_nonnegative,
                    point_coefficient=self.point_coefficient)


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "output_aligned_scale_conditional":
        return prior.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history" or spec.pop("information", "forecast") != "forecast":
        raise ValueError("Retain the declared dense-history forecast model")
    return OutputAlignedConditional(**spec)


def training_targets(ds, model):
    if not isinstance(model, OutputAlignedConditional):
        return prior.training_targets(ds, model)
    residual = (ds["y"]-ds["base"])/ds["scale"]
    lower = -ds["base"]/ds["scale"]
    # The second channel is known B/s metadata, not another future label.
    return torch.tensor(np.stack((residual, lower), axis=-1), dtype=torch.float32)


def loss_elements(model, raw, target, scales):
    if not isinstance(model, OutputAlignedConditional):
        return prior.loss_elements(model, raw, target, scales)
    if target.ndim != 3 or tuple(target.shape[1:]) != (2, 2):
        raise ValueError("Training targets contain R and the known lower=-B/s")
    residual, lower = target.unbind(dim=-1)
    component = (base.loss_elements(model, raw, residual, scales)
                 if model.kind == "conditional" else None)
    if model.point_coefficient == 0:
        return component
    u, _, _, tail = conditional.decode(raw)
    e = u+tail
    tau = model.threshold(scales)
    correction = tau*e
    if model.project_nonnegative:
        # At equality use the model branch; strictly below, the point gradient
        # is zero while explicit component supervision remains active.
        correction = torch.where(correction < lower, lower, correction)
    if model.point_coordinate == "Z" and not model.project_nonnegative:
        error = e-residual/tau
    else:
        error = correction-residual
        if model.point_coordinate == "Z":
            error = error/tau
    point = error.square()
    return point if component is None else component+model.point_coefficient*point


predict = base.predict
verify_inference_contract = base.verify_inference_contract


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, OutputAlignedConditional):
        return prior.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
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
            raise FloatingPointError("Nonfinite output-aligned objective")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite output-aligned gradient")
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach())*len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum_norm)
