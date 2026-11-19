"""Change the weather-adaptation risk without changing the source function.

The point risks match the existing output-aligned R/Z controls. Source training
identity remains intact; the mature local-readout objective is not changed.
"""
import numpy as np
import torch

from . import scaled_components as scaled
from . import weather_feature_adaptation as previous

OBJECTIVES = ("projected_R", "projected_Z")
DIMENSIONS = previous.DIMENSIONS
matched_offsets = previous.matched_offsets


class WeatherObjectiveAdaptation(previous.WeatherFeatureAdaptation):
    def __init__(self, core, *, adaptation_objective, mode="full", offsets):
        if adaptation_objective not in OBJECTIVES or mode != "full":
            raise ValueError("Declare one of the two full-input projected point risks")
        super().__init__(core, mode=mode, offsets=offsets)
        self.adaptation_objective = adaptation_objective

    def specification(self):
        return dict(super().specification(), family="weather_objective_adaptation",
                    adaptation_objective=self.adaptation_objective)


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "weather_objective_adaptation":
        return previous.build_model(spec)
    spec.pop("family")
    return WeatherObjectiveAdaptation(previous.original.build_model(spec.pop("core")), **spec)


def training_targets(ds, model):
    if not isinstance(model, WeatherObjectiveAdaptation):
        raise TypeError("The separate adaptation objective must be explicit")
    residual = (ds["y"] - ds["base"]) / ds["scale"]
    lower = -ds["base"] / ds["scale"]
    return torch.tensor(np.stack((residual, lower), axis=-1), dtype=torch.float32)


def loss_elements(model, raw, target, scales):
    if not isinstance(model, WeatherObjectiveAdaptation):
        raise TypeError("Do not silently substitute the source training risk")
    if target.ndim != 3 or tuple(target.shape[1:]) != (2, 2):
        raise ValueError("Expected per-lead R target and known lower=-B/s")
    residual, lower = target.unbind(dim=-1)
    tau = model.threshold(scales)
    correction = tau * scaled.normalized_prediction(model.core, raw)
    # Match OutputAlignedConditional, including the derivative at equality.
    projected = torch.where(correction < lower, lower, correction)
    error = projected - residual
    if model.adaptation_objective == "projected_Z":
        error = error / tau
    return error.square()


predict = previous.predict
verify_inference_contract = previous.verify_inference_contract


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    """Retain the frozen-source trainer, with only its risk changed explicitly."""
    model.train()
    parameters = list(model.transforms.parameters())
    if {id(p) for group in optimizer.param_groups for p in group["params"]} != {id(p) for p in parameters}:
        raise ValueError("Only weather-transform parameters may be optimized")
    order = rng.permutation(len(target))
    total, clipped, batches, maximum = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        sample = [x[take] for x in inputs]
        optimizer.zero_grad(set_to_none=True)
        raw = model(*sample)
        loss = (loss_elements(model, raw, target[take], sample[-1]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite weather-objective risk")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite weather-objective gradient")
        clipped += int(norm > 1.)
        maximum = max(maximum, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total / len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum, trainable_parameters=912,
                original_source_core_frozen=True, adaptation_objective=model.adaptation_objective)
