"""Q-supervised affine weather features with a completely fixed source core.

This is an ordinary input-adaptation control, informed by the BiasCast dynamic
embedding experiment, not a reproduction of its architecture or a new primitive.
The two initializations have identical information and affine function classes.
"""
import numpy as np
import torch
from torch import nn

from . import output_aligned_components as original
from . import scaled_components as scaled

MODES = ("full", "matched")
DIMENSIONS = (14, 26)


def matched_offsets(scalers):
    result = []
    for key, dimension in zip(("path1", "path7"), DIMENSIONS):
        mean = np.asarray(scalers[key]["mean"], dtype=np.float64)
        std = np.asarray(scalers[key]["std"], dtype=np.float64)
        if mean.shape != (dimension,) or std.shape != (dimension,) or not (std > 0).all():
            raise ValueError("Use the original finite forecast scalers")
        columns = [4, 5, dimension - 2, dimension - 1]
        offset = np.zeros(dimension, dtype=np.float32)
        offset[columns] = (-mean[columns] / std[columns]).astype(np.float32)
        if not np.isfinite(offset).all():
            raise ValueError("Nonfinite source-format constants")
        result.append(offset.tolist())
    return result


class WeatherFeatureAdaptation(scaled.ScaleInputs, nn.Module):
    """Preserve the explicit scale interface and call each actual head once."""

    def __init__(self, core, *, mode, offsets):
        nn.Module.__init__(self)
        if not isinstance(core, scaled.ScaledConditional) or mode not in MODES:
            raise ValueError("Use a fitted scaled component/point core and declared initialization")
        if len(offsets) != 2:
            raise ValueError("Two lead-specific constant vectors are required")
        self.core, self.mode = core, mode
        self.normalizer, self.scale_risk = core.normalizer, core.scale_risk
        self.context_length = core.context_length
        self.offsets = [[float(v) for v in row] for row in offsets]
        self.core.requires_grad_(False)
        self.core.eval()
        # Do not consume the existing F-stage initialization RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.transforms = nn.ModuleList([nn.Linear(d, d) for d in DIMENSIONS])
            for layer in self.transforms:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        for j, d in enumerate(DIMENSIONS):
            columns = [4, 5, d - 2, d - 1]
            offset = torch.tensor(offsets[j], dtype=torch.float32)
            if offset.shape != (d,) or not bool(torch.isfinite(offset).all()):
                raise ValueError("Invalid source-format constant vector")
            remaining = [k for k in range(d) if k not in columns]
            if bool((offset[remaining] != 0).any()):
                raise ValueError("Only the four declared columns may have a source-format constant")
            mask = torch.ones(d)
            if mode == "matched":
                mask[columns] = 0.
            else:
                offset = torch.zeros(d)
            self.register_buffer(f"mask_{j}", mask)
            self.register_buffer(f"offset_{j}", offset)
        self._epoch = 0

    @property
    def encoder(self):
        return self.core.encoder

    @property
    def center_heads(self):
        return self.core.center_heads

    @property
    def tail_heads(self):
        return self.core.tail_heads

    def threshold(self, scales):
        return self.core.threshold(scales)

    def train(self, mode=True):
        nn.Module.train(self, mode)
        self.core.eval()
        return self

    def set_epoch(self, epoch):
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("A nonnegative F epoch is required")
        self._epoch = epoch
        self.train(self.training)

    def transform_weather(self, path1, path7):
        values = []
        for j, (x, dimension) in enumerate(zip((path1, path7), DIMENSIONS)):
            if x.ndim != 2 or x.shape[1] != dimension:
                raise ValueError("Keep each lead's original weather feature dimension")
            values.append(x * getattr(self, f"mask_{j}") + getattr(self, f"offset_{j}")
                          + self.transforms[j](x))
        return values

    def forward(self, sequence, state, season, path1, path7, base_state, scales):
        weather = self.transform_weather(path1, path7)
        # A has no trainable parameters, but autograd must pass through A to T.
        # No encoder cache is used in this version; the original forward remains.
        return self.core(sequence, state, season, *weather, base_state, scales)

    def specification(self):
        return dict(family="weather_feature_adaptation", core=self.core.specification(),
                    mode=self.mode, offsets=self.offsets)

    def parameter_counts(self):
        params = list(self.named_parameters())
        if len(params) != len({id(p) for _, p in params}):
            raise AssertionError("A parameter was registered twice")
        total = sum(p.numel() for p in self.core.parameters())
        history = sum(p.numel() for p in self.encoder.parameters())
        return dict(total=sum(p.numel() for _, p in params),
                    currently_trainable=sum(p.numel() for _, p in params if p.requires_grad),
                    frozen_core=total, frozen_encoder=history, frozen_response=total - history,
                    weather_transform=sum(p.numel() for p in self.transforms.parameters()))


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "weather_feature_adaptation":
        return original.build_model(spec)
    spec.pop("family")
    return WeatherFeatureAdaptation(original.build_model(spec.pop("core")), **spec)


def training_targets(ds, model):
    return original.training_targets(ds, model.core)


def loss_elements(model, raw, target, scales):
    return original.loss_elements(model.core, raw, target, scales)


def predict(model, inputs, ds, batch=256):
    model.eval()
    pieces = []
    with torch.inference_mode():
        for start in range(0, len(ds["base"]), batch):
            sample = [x[start:start + batch] for x in inputs]
            raw = model(*sample)
            z = scaled.normalized_prediction(model.core, raw).numpy().astype(np.float64)
            tau = model.threshold(sample[-1]).numpy().astype(np.float64)
            pieces.append(z * tau)
    result = np.maximum(ds["base"] + ds["scale"] * np.concatenate(pieces), 0.)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite weather-feature prediction")
    return result


def verify_inference_contract(model, inputs, ds):
    model.eval()
    sample = [x[:128].clone() for x in inputs]
    with torch.inference_mode():
        original_raw = model(*sample)
        altered = [x.clone() for x in sample]
        altered[2][:, 1] += 19.
        altered[4] *= -9.
        altered[5][:, 1] += 13.
        altered[6][:, 1] *= 7.
        torch.testing.assert_close(original_raw[:, 0], model(*altered)[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(model.threshold(sample[-1])[:, 0],
                                   model.threshold(altered[-1])[:, 0], rtol=0, atol=0)
    small = {k: v[:128] for k, v in ds.items()}
    first = predict(model, sample, small)
    other = dict(small, y=np.full_like(small["y"], np.nan), q90=np.full_like(small["q90"], -99.))
    np.testing.assert_array_equal(first, predict(model, sample, other))
    if any(p.requires_grad or p.grad is not None for p in model.core.parameters()):
        raise AssertionError("A source parameter entered the training path")
    if any(module.training for module in model.core.modules()):
        raise AssertionError("A frozen source module left eval mode")
    return dict(d1_private_inputs_and_scales_isolated=True, labels_and_q90_not_used=True,
                forecast_only_signature=True, explicit_scale_interface=True,
                whole_source_eval=True, whole_source_gradient_free=True,
                original_encoder_forward=True, physical_rainfall_correction_not_claimed=True)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    parameters = list(model.transforms.parameters())
    allowed = {id(p) for p in parameters}
    if {id(p) for group in optimizer.param_groups for p in group["params"]} != allowed:
        raise ValueError("Only the weather adapter may receive AdamW updates")
    order = rng.permutation(len(target))
    total, clipped, batches, maximum = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        sample = [x[take] for x in inputs]
        optimizer.zero_grad(set_to_none=True)
        raw = model(*sample)
        loss = (loss_elements(model, raw, target[take], sample[-1]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite weather-adaptation objective")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite weather-adaptation gradient")
        clipped += int(norm > 1.)
        maximum = max(maximum, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total / len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum, trainable_parameters=912,
                original_source_core_frozen=True)
