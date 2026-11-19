"""Fixed per-lead expected-contribution supervision in one shared model.

The coefficient is a training configuration, not an input-dependent selector.
Both leads still update the shared encoder. Uniform endpoint coefficients
delegate to the frozen C/CK arithmetic, including its operation order.
"""
import numbers
import math

import numpy as np
import torch

from . import contribution, dense
from .contribution import predict, training_targets


def validate_coefficients(values):
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError("Require one fixed coefficient for each of the two leads")
    for value in values:
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or value < 0):
            raise ValueError("Contribution coefficients must be finite and nonnegative")
    return tuple(float(value) for value in values)


class LeadContributionDense(dense.DenseConditional):
    def __init__(self, coefficient_by_lead=(0., 1.), kind="conditional", **kwargs):
        if kind != "conditional":
            raise ValueError("Per-lead contribution retains conditional parameterization")
        self.coefficient_by_lead = validate_coefficients(coefficient_by_lead)
        super().__init__(kind=kind, **kwargs)

    def specification(self):
        return {**super().specification(), "family": "lead_contribution_dense",
                "information": "forecast", "coefficient_by_lead": list(self.coefficient_by_lead)}


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "lead_contribution_dense":
        return contribution.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history":
        raise ValueError("Expected the dense history backbone")
    if spec.pop("information", "forecast") != "forecast":
        raise ValueError("This implementation declares forecast inputs")
    if "initial_forget_bias" in spec:
        raise ValueError("Dense encoders have no forget gate")
    return LeadContributionDense(**spec)


def loss_elements(output, residual, coefficients):
    coefficients = validate_coefficients(coefficients)
    if output.ndim != 3 or output.shape[1:] != (2, 6) or residual.shape != output.shape[:2]:
        raise ValueError("Expected two six-output leads and matching residuals")
    if coefficients[0] == coefficients[1]:
        return contribution.loss_elements(output, residual, coefficient=coefficients[0])
    return torch.stack([contribution.loss_elements(output[:, j], residual[:, j],
                        coefficient=value) for j, value in enumerate(coefficients)], dim=1)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, LeadContributionDense):
        return contribution.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (loss_elements(output, target[take], model.coefficient_by_lead)*weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite per-lead contribution loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite per-lead contribution gradient")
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
    checks = contribution.verify_inference_contract(model, inputs, ds)
    if isinstance(model, LeadContributionDense):
        checks.update(coefficient_by_lead=list(model.coefficient_by_lead),
                      one_shared_model=True, inference_has_no_label_based_routing=True)
    return checks
