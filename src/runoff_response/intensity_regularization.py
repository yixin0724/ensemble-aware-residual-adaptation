"""Soft complete-response priors for coherent forecast-intensity changes.

The pairwise squared-hinge prior follows Sill and Abu-Mostafa (NIPS 1996).
Here a pair preserves the shape of an issued precipitation profile and all
historical information. It is a regional training regularizer, not a physical
law, globally monotone architecture, or guarantee after mature feedback.
"""
import math
import numbers

import numpy as np
import torch

from . import conditional, dense


FAMILY = "intensity_regularized_dense"
PENALTIES = ("monotone", "smooth")


def validate(alpha, coefficient, penalty):
    if (isinstance(alpha, bool) or not isinstance(alpha, numbers.Real)
            or not math.isfinite(alpha) or alpha <= 1):
        raise ValueError("The precipitation multiplier must be finite and above one")
    if (isinstance(coefficient, bool) or not isinstance(coefficient, numbers.Real)
            or not math.isfinite(coefficient) or coefficient < 0):
        raise ValueError("The penalty coefficient must be finite and nonnegative")
    if penalty not in PENALTIES:
        raise ValueError("Unknown intensity penalty")
    return float(alpha), float(coefficient), penalty


class IntensityInputs:
    def __init__(self, *args, intensity_alpha=1.25, intensity_coefficient=1.,
                 intensity_penalty="monotone", **kwargs):
        self.intensity_alpha, self.intensity_coefficient, self.intensity_penalty = validate(
            intensity_alpha, intensity_coefficient, intensity_penalty)
        super().__init__(*args, **kwargs)

    def specification(self):
        original = super().specification()
        return {**original, "family": FAMILY,
                "response_family": "conditional" if isinstance(self, conditional.ConditionalResponseModel) else "response",
                "intensity_alpha": self.intensity_alpha,
                "intensity_coefficient": self.intensity_coefficient,
                "intensity_penalty": self.intensity_penalty}


class IntensityConditional(IntensityInputs, dense.DenseConditional):
    pass


class IntensityResponse(IntensityInputs, dense.DenseResponse):
    pass


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != FAMILY:
        return dense.build_model(spec)
    spec.pop("family")
    family = spec.pop("response_family")
    if (spec.pop("backbone", "dense_history") != "dense_history"
            or spec.pop("information", "forecast") != "forecast"):
        raise ValueError("This regularizer uses the original forecast dense backbone")
    if family == "conditional" and spec.get("kind") in ("conditional", "product_mse"):
        return IntensityConditional(**spec)
    if (family == "response" and spec.get("kind") in ("plain_huber", "plain_mse")
            and spec.get("architecture", "shared") == "shared"):
        return IntensityResponse(**spec)
    raise ValueError("Use a supported original scalar or conditional response head")


def ordinary_inputs(inputs):
    """Two optional final tensors are training-only coherent weather pairs."""
    if len(inputs) not in (6, 8):
        raise ValueError("Expected six forecast inputs, optionally plus two training paths")
    return inputs[:6]


def paired_outputs(model, inputs):
    """Compute history once so both weather paths share the same dropout.

    These are the same supported head concatenations as the original forward.
    Their gradients meet at one shared history tensor. There is no target or
    counterfactual label in the changed forward, and no additional parameters.
    """
    if not isinstance(model, IntensityInputs) or len(inputs) != 8:
        raise ValueError("A supported intensity model and two paired paths are required")
    sequence, state, season, path1, path7, base, changed1, changed7 = inputs
    if sequence.ndim != 3 or sequence.shape[1] != model.context_length:
        raise ValueError("The original history window must be retained")
    if changed1.shape != path1.shape or changed7.shape != path7.shape:
        raise ValueError("Each changed weather path must preserve its original dimensions")
    hidden = model.encoder(sequence)[1][0][-1]
    history = torch.cat((hidden, state), dim=1)

    def heads(weather):
        values = []
        for j, path in enumerate(weather):
            features = torch.cat((history, season[:, j], base[:, j], path), dim=1)
            if isinstance(model, conditional.ConditionalResponseModel):
                value = torch.cat((model.center_heads[j](features), model.tail_heads[j](features)), dim=-1)
            else:
                value = model.heads[j](features)
            values.append(value)
        return torch.stack(values, dim=1)

    return heads((path1, path7)), heads((changed1, changed7))


def point_response(model, output):
    return conditional.components(model, output).sum(dim=-1)


def penalty_elements(before, after, *, alpha, penalty):
    validate(alpha, 1., penalty)
    if before.shape != after.shape:
        raise ValueError("Paired complete response shapes differ")
    derivative = (after-before)/(alpha-1.)
    return torch.relu(-derivative).square() if penalty == "monotone" else derivative.square()


def predict(model, inputs, ds, batch=256):
    return dense.predict(model, ordinary_inputs(inputs), ds, batch)


def training_targets(ds, model):
    return dense.training_targets(ds, model)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, IntensityInputs) or model.intensity_coefficient == 0:
        # Preserve the exact old arithmetic, dropout progression and optimizer.
        return dense.train_epoch(model, optimizer, ordinary_inputs(inputs), target, weight, rng, guard)
    if len(inputs) != 8:
        raise ValueError("Positive regularization needs coherent paired training paths")
    model.train()
    order = rng.permutation(len(target))
    total, task_total, penalty_total, clipped, batches, maximum_norm = 0., 0., 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        raw, changed = paired_outputs(model, [x[take] for x in inputs])
        task = conditional.model_loss(model, raw, target[take])
        extra = penalty_elements(point_response(model, raw), point_response(model, changed),
                                 alpha=model.intensity_alpha, penalty=model.intensity_penalty)
        row_weight = weight[take, None]
        task_loss = (task*row_weight).mean()
        penalty_loss = (extra*row_weight).mean()
        loss = task_loss+model.intensity_coefficient*penalty_loss
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite intensity-regularized loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite intensity-regularized gradient")
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach())*len(take)
        task_total += float(task_loss.detach())*len(take)
        penalty_total += float(penalty_loss.detach())*len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), task_loss=task_total/len(target),
                penalty_loss_before_coefficient=penalty_total/len(target),
                clipped_batches=clipped, batches=batches, maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    original = ordinary_inputs(inputs)
    result = dense.verify_inference_contract(model, original, ds)
    if len(inputs) == 8:
        altered = [*original, torch.full_like(inputs[6], float("nan")),
                   torch.full_like(inputs[7], float("inf"))]
        np.testing.assert_array_equal(predict(model, inputs, ds), predict(model, altered, ds))
    if isinstance(model, IntensityInputs):
        result.update(intensity_penalty=model.intensity_penalty,
                      intensity_coefficient=model.intensity_coefficient,
                      training_only_pair=True, global_monotonicity_guarantee=False)
    return result
