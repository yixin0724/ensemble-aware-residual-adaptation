"""Different regional supervision across otherwise identical shared members.

The encoder/adapters derive from the existing TabM-mini-inspired adaptation.
Loss allocation is an experimental runoff design, not a general novelty claim.
All outputs retain the original component decoder and original R units.
"""
import copy
import math
import numbers

import numpy as np
import torch
from torch.nn import functional as F

from . import conditional, multi_boundary_members as multi, shared_dense_members as shared


FAMILY = "member_loss_allocation"
ASSIGNMENTS = {"CCC": ("C", "C", "C"), "HHH": ("H", "H", "H"),
    "CHH": ("C", "H", "H"), "PHH": ("P", "H", "H"), "mixed": ("M", "M", "M")}


class LossAllocatedMembers(multi.MultiBoundaryMembers):
    def __init__(self, base_model, allocation, beta=.5):
        if allocation not in ASSIGNMENTS:
            raise ValueError("Declare one fixed three-member allocation")
        if (isinstance(beta, bool) or not isinstance(beta, numbers.Real)
                or not math.isfinite(beta) or beta <= 0):
            raise ValueError("Declare a finite positive Smooth L1 beta")
        if base_model.get("family") != "conditional" or base_model.get("kind") != "conditional":
            raise ValueError("All members must use the original six-output C parameterization")
        super().__init__(base_model, boundaries=(1., 1., 1.))
        self.allocation = allocation
        self.smooth_l1_beta = float(beta)

    def specification(self):
        result = super().specification()
        result.pop("boundaries")
        result.update(family=FAMILY, allocation=self.allocation, beta=self.smooth_l1_beta,
            fixed_component_boundary=1., member_objectives=list(ASSIGNMENTS[self.allocation]))
        return result


def build_model(specification):
    spec = copy.deepcopy(specification)
    if spec.pop("family", None) != FAMILY:
        raise ValueError("An explicit loss-allocation specification is required")
    allocation = spec.get("allocation")
    if (allocation not in ASSIGNMENTS or spec.pop("member_objectives", list(ASSIGNMENTS.get(allocation, ())))
            != list(ASSIGNMENTS[allocation])):
        raise ValueError("Member objectives must match the declared allocation")
    fixed = spec.pop("fixed_component_boundary", 1.)
    if isinstance(fixed, bool) or fixed != 1.:
        raise ValueError("This finite design keeps the original unit boundary")
    for key, expected in (("component_units", "R"), ("excess_amplitude_rescaled", False),
            ("initialization", "random_signs"), ("shared_layer_norm_affine", True),
            ("canonical_inference", "serial member, batch 256")):
        value = spec.pop(key, expected)
        if value != expected or (isinstance(expected, bool) and value is not expected):
            raise ValueError(f"Preserve the established {key}")
    return LossAllocatedMembers(**spec)


training_targets = shared.training_targets
predict_members = multi.predict_members
predict = multi.predict


def loss_elements(model, output, target):
    if output.ndim != 4 or output.shape[1:] != (3, 2, 6) or target.shape != (len(output), 2):
        raise ValueError("Expected batch/member/lead/six outputs and batch/lead targets")
    if model.allocation == "CCC":
        return shared.loss_elements(model, output, target)
    residual = target[:, None].expand(-1, 3, -1)
    point = shared.point(model, output)
    huber = F.smooth_l1_loss(point, residual, beta=model.smooth_l1_beta, reduction="none")
    if model.allocation == "HHH":
        return huber
    if model.allocation == "PHH":
        return torch.stack(((point[:, 0]-target).square(), huber[:, 1], huber[:, 2]), dim=1)
    component = conditional.loss_elements(output, residual, "conditional")
    if model.allocation == "CHH":
        return torch.stack((component[:, 0], huber[:, 1], huber[:, 2]), dim=1)
    if model.allocation == "mixed":
        return component / 3. + 2. * huber / 3.
    raise ValueError("Unknown member allocation")


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if model.allocation == "CCC":
        return shared.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        elements = loss_elements(model, output, target[take])
        loss = (elements * weight[take, None, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite allocated regional loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not math.isfinite(norm):
            raise FloatingPointError("Nonfinite allocated regional gradient")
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
    checks = multi.verify_inference_contract(model, inputs, ds)
    checks.update(allocation=model.allocation, member_objectives=list(ASSIGNMENTS[model.allocation]),
        beta=model.smooth_l1_beta, all_members_same_parameterization=True,
        inference_has_no_true_regime_gate=True)
    return checks
