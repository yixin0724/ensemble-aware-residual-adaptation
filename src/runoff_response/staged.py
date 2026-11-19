"""A finite transition from component supervision to standardized point MSE.

The architecture, labels, optimizer and inference arithmetic are unchanged.
Only the loss coefficient depends on the completed training epoch, stored in
the model state. Pure point training does not identify the internal factors.
"""
import math
import numbers

import numpy as np
import torch

from . import conditional, dense, dense_history
from .dense import predict, training_targets


def validate_schedule(schedule):
    schedule = dict(schedule)
    mode = schedule.get("mode")
    if mode == "constant" and set(schedule) == {"mode", "point_weight"}:
        value = schedule["point_weight"]
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("point_weight must be finite and in [0, 1]")
        return dict(mode=mode, point_weight=float(value))
    if mode == "linear" and set(schedule) == {"mode", "warmup_epochs", "point_epoch"}:
        start, end = schedule["warmup_epochs"], schedule["point_epoch"]
        if (any(isinstance(x, bool) or not isinstance(x, int) for x in (start, end))
                or start < 0 or end <= start):
            raise ValueError("Require integer 0 <= warmup_epochs < point_epoch")
        return dict(mode=mode, warmup_epochs=start, point_epoch=end)
    raise ValueError("Unknown or incomplete loss schedule")


def point_weight(schedule, epoch):
    """Coefficient for the one-based epoch that is about to run."""
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError("epoch must be a positive integer")
    schedule = validate_schedule(schedule)
    if schedule["mode"] == "constant":
        return schedule["point_weight"]
    start, end = schedule["warmup_epochs"], schedule["point_epoch"]
    return min(1., max(0., (epoch-start)/(end-start)))


class StagedDenseConditional(dense.DenseConditional):
    def __init__(self, schedule, kind="conditional", **kwargs):
        if kind != "conditional":
            raise ValueError("The staged family requires the conditional parameterization")
        normalized = validate_schedule(schedule)
        super().__init__(kind=kind, **kwargs)
        self.schedule = normalized
        self.register_buffer("completed_epochs", torch.tensor(0, dtype=torch.int64))

    def specification(self):
        return {**super().specification(), "family": "staged_dense",
                "information": "forecast", "schedule": dict(self.schedule)}


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "staged_dense":
        return dense_history.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history":
        raise ValueError("Staged model requires the dense history backbone")
    if spec.pop("information", "forecast") != "forecast":
        raise ValueError("This staged implementation declares forecast inputs")
    if "initial_forget_bias" in spec:
        raise ValueError("No forget gate exists in this backbone")
    return StagedDenseConditional(**spec)


def loss_elements(output, residual, alpha):
    """The exact old arithmetic at either endpoint, before nonnegative Q."""
    alpha = validate_schedule(dict(mode="constant", point_weight=alpha))["point_weight"]
    if alpha == 0.:
        return conditional.loss_elements(output, residual, "conditional")
    if alpha == 1.:
        return conditional.loss_elements(output, residual, "product_mse")
    component = conditional.loss_elements(output, residual, "conditional")
    point = conditional.loss_elements(output, residual, "product_mse")
    return (1.-alpha)*component + alpha*point


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, StagedDenseConditional):
        return dense_history.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    epoch = int(model.completed_epochs.item()) + 1
    alpha = point_weight(model.schedule, epoch)
    model.train()
    order = rng.permutation(len(target))
    total, component_total, point_total = 0., 0., 0.
    clipped, batches, maximum_norm = 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (loss_elements(output, target[take], alpha)*weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite staged loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite staged gradient")
        optimizer.step()
        with torch.no_grad():
            component_total += float((conditional.loss_elements(output, target[take], "conditional")
                                      *weight[take, None]).mean()) * len(take)
            point_total += float((conditional.loss_elements(output, target[take], "product_mse")
                                  *weight[take, None]).mean()) * len(take)
        total += float(loss.detach()) * len(take)
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    # A partial epoch is never represented as a completed curriculum step.
    model.completed_epochs.fill_(epoch)
    return dict(loss=total/len(target), component_loss=component_total/len(target),
                point_loss=point_total/len(target), loss_epoch=epoch, point_weight=alpha,
                clipped_batches=clipped, batches=batches, maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    checks = dense_history.verify_inference_contract(model, inputs, ds)
    if isinstance(model, StagedDenseConditional):
        epoch = int(model.completed_epochs.item())
        if epoch < 0:
            raise ValueError("Invalid completed epoch state")
        checks.update(schedule=dict(model.schedule), completed_epochs=epoch,
                      factors_are_not_claimed_calibrated=True)
    return checks
