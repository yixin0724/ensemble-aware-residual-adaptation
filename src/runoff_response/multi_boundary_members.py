"""Shared members with explicit residual boundaries in the original R units.

This isolates the supervision decomposition. It does not rescale the complete
residual or the basin target scale, and it adds no trainable parameters.
The current research design is multi-boundary-design-v1.md.
"""
import copy
import math
import numbers

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import conditional, shared_dense_members as shared


def boundary_values(values):
    result = tuple(values)
    if not result or any(isinstance(x, bool) or not isinstance(x, numbers.Real)
            or not math.isfinite(x) or x <= 0 for x in result):
        raise ValueError("Declare finite positive member boundaries")
    if any(not np.isfinite(np.float32(x)) or np.float32(x) <= 0 for x in result):
        raise ValueError("Boundaries must remain finite and positive in float32")
    return tuple(float(x) for x in result)


def point_R(output, boundary):
    """Scale the bounded center only; the two excess means remain in R units."""
    center, _, _, excess = conditional.decode(output)
    return boundary * center + excess


def component_loss(output, residual, boundary, kind):
    center, _, magnitude, excess = conditional.decode(output)
    center = boundary * center
    if kind == "product_mse":
        return (center + excess - residual).square()
    if kind != "conditional":
        raise ValueError("Use component supervision or its matched point control")
    positive, negative = residual > boundary, residual < -boundary
    label = positive.long() + 2 * negative.long()
    event = -F.log_softmax(output[..., 1:4], -1).gather(-1, label[..., None]).squeeze(-1)
    target_center = torch.maximum(torch.minimum(residual, boundary), -boundary)
    amplitude = (positive * (magnitude[..., 0] - (residual - boundary)).square()
        + negative * (magnitude[..., 1] - (-residual - boundary)).square())
    return (center - target_center).square() + event + amplitude


class MultiBoundaryMembers(shared.SharedDenseMembers):
    def __init__(self, base_model, boundaries=(.5, 1., 2.)):
        values = boundary_values(boundaries)
        super().__init__(base_model, members=len(values))
        if self.family != "conditional" or self.base.kind not in ("conditional", "product_mse"):
            raise ValueError("Keep the original C/product architecture and output definition")
        self.boundaries = values
        self.register_buffer("component_boundaries", torch.tensor(values, dtype=torch.float32))

    def specification(self):
        result = super().specification()
        result.update(family="multi_boundary_members", boundaries=list(self.boundaries),
            component_units="R", excess_amplitude_rescaled=False)
        result.pop("members")
        return result

    def member_view(self, member):
        view = super().member_view(member)
        view.register_buffer("component_boundary", self.component_boundaries[member].detach().clone())
        return view

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        expected = torch.tensor(self.boundaries, dtype=self.component_boundaries.dtype,
            device=self.component_boundaries.device)
        if not torch.equal(self.component_boundaries, expected):
            raise ValueError("Saved boundaries disagree with the declared model")
        return result


def build_model(specification):
    spec = copy.deepcopy(specification)
    if spec.pop("family", None) != "multi_boundary_members":
        raise ValueError("An explicit multi-boundary specification is required")
    if spec.pop("component_units", "R") != "R" or spec.pop("excess_amplitude_rescaled", False) is not False:
        raise ValueError("Keep excess amplitudes in the original residual coordinates")
    if spec.pop("initialization", "random_signs") != "random_signs":
        raise ValueError("Keep the original member initialization")
    if spec.pop("shared_layer_norm_affine", True) is not True:
        raise ValueError("Keep the original shared feature normalization")
    if spec.pop("canonical_inference", "serial member, batch 256") != "serial member, batch 256":
        raise ValueError("Preserve the canonical serial member path")
    return MultiBoundaryMembers(**spec)


def training_targets(ds, model):
    return shared.training_targets(ds, model)


def loss_elements(model, output, target):
    if output.ndim != 4 or output.shape[1:] != (model.members, 2, 6):
        raise ValueError("Expected batch/member/lead/six component logits")
    residual = target[:, None].expand(-1, model.members, -1)
    if all(x == 1. for x in model.boundaries):
        return shared.loss_elements(model, output, target)
    boundary = model.component_boundaries.to(dtype=output.dtype)[None, :, None]
    return component_loss(output, residual, boundary, model.base.kind)


def predict_members(model, inputs, ds, batch=256):
    if batch != 256:
        raise ValueError("Preserve the declared 256-row serial inference")
    model.eval()
    result = []
    with torch.inference_mode():
        for member in range(model.members):
            values = []
            for start in range(0, len(ds["base"]), batch):
                raw = model.forward_member([x[start:start+batch] for x in inputs], member)
                value = (shared.point(model, raw) if model.boundaries[member] == 1.
                    else point_R(raw, model.component_boundaries[member]))
                values.append(value.numpy().astype(np.float64))
            prediction = np.maximum(ds["base"] + ds["scale"] * np.concatenate(values), 0.)
            if not np.isfinite(prediction).all():
                raise FloatingPointError("Nonfinite member runoff prediction")
            result.append(prediction)
    return np.stack(result)


def predict(model, inputs, ds, batch=256):
    return predict_members(model, inputs, ds, batch).mean(axis=0)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    # Preserve every old operation and random draw for the unit-boundary case.
    if all(x == 1. for x in model.boundaries):
        return shared.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        raw = model(*[x[take] for x in inputs])
        elements = loss_elements(model, raw, target[take])
        loss = (elements * weight[take, None, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite multi-boundary loss")
        loss.backward()
        norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not math.isfinite(norm):
            raise FloatingPointError("Nonfinite multi-boundary gradient")
        optimizer.step()
        total += float(loss.detach()) * len(take)
        clipped += norm > 1
        maximum = max(maximum, norm)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=int(clipped), batches=batches,
        maximum_gradient_norm=maximum, loss_averaged_over_members=True)


def verify_inference_contract(model, inputs, ds):
    checks = shared.verify_inference_contract(model, inputs, ds)
    small = {k: v[:128] for k, v in ds.items()}
    sample = [x[:128] for x in inputs]
    blind = {k: v for k, v in small.items() if k not in ("y", "q90")}
    np.testing.assert_array_equal(predict_members(model, sample, small),
        predict_members(model, sample, blind))
    checks.update(boundaries=list(model.boundaries), component_units="R",
        excess_amplitude_rescaled=False, boundary_has_trainable_parameters=False)
    return checks
