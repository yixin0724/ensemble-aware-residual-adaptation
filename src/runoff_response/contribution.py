"""Conditional supervision with direct expected-excess or total-point targets.

The output parameterization and inference arithmetic remain those of C.
Expected contributions p*mu, not conditional amplitudes mu, have all-day
squared-error targets. This module does not modify the frozen C or staged APIs.
"""
import math
import numbers

import numpy as np
import torch

from . import conditional, dense, dense_history
from .dense import predict, training_targets


def validate_auxiliary(auxiliary, coefficient):
    if auxiliary not in ("contribution", "point"):
        raise ValueError("Expected contribution or point auxiliary targets")
    if (isinstance(coefficient, bool) or not isinstance(coefficient, numbers.Real)
            or not math.isfinite(coefficient) or coefficient < 0):
        raise ValueError("Auxiliary coefficient must be finite and nonnegative")
    return auxiliary, float(coefficient)


class ContributionDenseConditional(dense.DenseConditional):
    def __init__(self, auxiliary="contribution", coefficient=1., kind="conditional", **kwargs):
        if kind != "conditional":
            raise ValueError("Contribution supervision retains the conditional parameterization")
        self.auxiliary, self.coefficient = validate_auxiliary(auxiliary, coefficient)
        super().__init__(kind=kind, **kwargs)

    def specification(self):
        return {**super().specification(), "family": "contribution_dense",
                "information": "forecast", "auxiliary": self.auxiliary,
                "coefficient": self.coefficient}


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "contribution_dense":
        return dense_history.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history":
        raise ValueError("Contribution model requires the dense history backbone")
    if spec.pop("information", "forecast") != "forecast":
        raise ValueError("This implementation declares forecast information")
    if "initial_forget_bias" in spec:
        raise ValueError("The dense encoder does not have forget gates")
    return ContributionDenseConditional(**spec)


def contribution_elements(output, residual):
    """All-day positive/negative expected-excess squared errors, summed by sign."""
    _, probability, magnitude, _ = conditional.decode(output)
    positive = probability[..., 1] * magnitude[..., 0]
    negative = probability[..., 2] * magnitude[..., 1]
    a_positive = (residual - 1.).clamp_min(0.)
    a_negative = (-residual - 1.).clamp_min(0.)
    return (positive - a_positive).square() + (negative - a_negative).square()


def loss_elements(output, residual, auxiliary="contribution", coefficient=1.):
    """Normalized C plus an auxiliary squared risk; coefficient zero is exact C.

    At coefficient one the point branch uses exactly the R28 constant-half
    operation order. The contribution branch uses the same scaling but keeps
    the two expected-excess errors separate before summation.
    """
    auxiliary, coefficient = validate_auxiliary(auxiliary, coefficient)
    component = conditional.loss_elements(output, residual, "conditional")
    if coefficient == 0.:
        return component
    extra = (conditional.loss_elements(output, residual, "product_mse")
             if auxiliary == "point" else contribution_elements(output, residual))
    alpha = coefficient / (1. + coefficient)
    return (1. - alpha) * component + alpha * extra


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, ContributionDenseConditional):
        return dense_history.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (loss_elements(output, target[take], model.auxiliary, model.coefficient)
                * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite contribution-supervision loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite contribution-supervision gradient")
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
    checks = dense_history.verify_inference_contract(model, inputs, ds)
    if isinstance(model, ContributionDenseConditional):
        checks.update(auxiliary=model.auxiliary, coefficient=model.coefficient,
                      expected_contributions_not_conditional_amplitudes=True)
    return checks
