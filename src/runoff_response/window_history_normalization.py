"""Experimental masked window normalization with retained absolute statistics.

This adapts the input-representation idea of RevIN/Non-stationary Transformers.
It does not apply their output inverse transform: this project's inputs contain
standardized log Q/P and temperature, whereas its target is original-unit Q.
The existing base forecast, residual target, loss and decoding are preserved.
"""
import math

import torch
from torch import nn

from . import dense
from .dense import predict, train_epoch, training_targets


MODES = ("statistics", "center", "standard", "none")


def window_features(sequence, mode="standard", scale_floor=.1):
    """Return transformed history and mean/log1p(scale)/valid-fraction features.

All statistics use only each row's supplied historical observations. Missing
values are excluded, while an observed zero is retained. Statistics have no
gradient, matching an input preprocessing operation rather than learned labels.
"""
    if mode not in MODES[:-1]:
        raise ValueError("Expected statistics, center or standard representation")
    if isinstance(scale_floor, bool) or not math.isfinite(scale_floor) or scale_floor <= 0:
        raise ValueError("A finite positive historical scale floor is required")
    if sequence.ndim != 3 or sequence.shape[-1] != 6 or sequence.shape[1] < 1:
        raise ValueError("Expected a nonempty history of three values and three observed masks")
    values, mask = sequence[..., :3], sequence[..., 3:]
    if not bool(((mask == 0.) | (mask == 1.)).all()):
        raise ValueError("Historical observed masks must be binary")
    valid = mask.bool()
    if not bool(torch.isfinite(values[valid]).all()):
        raise ValueError("Valid historical values must be finite")
    safe = torch.where(valid, values, torch.zeros_like(values))
    with torch.no_grad():
        count = mask.sum(dim=1, keepdim=True)
        mean = safe.sum(dim=1, keepdim=True)/count.clamp_min(1.)
        variance = (((safe-mean).square())*mask).sum(dim=1, keepdim=True)/count.clamp_min(1.)
        scale = variance.sqrt().clamp_min(scale_floor)
        fraction = count/sequence.shape[1]
        statistics = torch.cat((mean[:, 0], torch.log1p(scale[:, 0]), fraction[:, 0]), dim=-1)
        if not bool(torch.isfinite(statistics).all()):
            raise FloatingPointError("Nonfinite window statistics")
    if mode == "statistics":
        transformed = safe
    else:
        transformed = torch.where(valid, safe-mean, torch.zeros_like(safe))
        if mode == "standard":
            transformed = transformed/scale
    return torch.cat((transformed, mask), dim=-1), statistics


class WindowInputs:
    def __init__(self, *args, normalization="standard", scale_floor=.1, **kwargs):
        if normalization not in MODES:
            raise ValueError("Unknown historical normalization")
        if isinstance(scale_floor, bool) or not math.isfinite(scale_floor) or scale_floor <= 0:
            raise ValueError("A finite positive historical scale floor is required")
        super().__init__(*args, **kwargs)
        self.normalization, self.scale_floor = normalization, float(scale_floor)
        if normalization != "none":
            count = 4 if hasattr(self, "center_heads") else 2
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed()+40502)
                self.statistics_readouts = nn.ModuleList([
                    nn.Linear(9, self.widths[0], bias=False) for _ in range(count)])
                for layer in self.statistics_readouts:
                    nn.init.zeros_(layer.weight)

    def _readout(self, head, features, statistics, index):
        # An ordinary first-layer concatenation of the retained statistics.
        value = head[0](features) + self.statistics_readouts[index](statistics)
        for layer in head[1:]:
            value = layer(value)
        return value

    def forward(self, sequence, state, season, path1, path7, base_state):
        if self.normalization == "none":
            return super().forward(sequence, state, season, path1, path7, base_state)
        history_sequence, statistics = window_features(sequence, self.normalization, self.scale_floor)
        hidden = self.encoder(history_sequence)[1][0][-1]
        history = torch.cat((hidden, state), dim=1)
        output = []
        for j, weather in enumerate((path1, path7)):
            features = torch.cat((history, season[:, j], base_state[:, j], weather), dim=1)
            if hasattr(self, "center_heads"):
                center = self._readout(self.center_heads[j], features, statistics, j)
                tail = self._readout(self.tail_heads[j], features, statistics, j+2)
                output.append(torch.cat((center, tail), dim=-1))
            else:
                output.append(self._readout(self.heads[j], features, statistics, j))
        return torch.stack(output, dim=1)

    def specification(self):
        spec = super().specification()
        return {**spec, "family": "window_"+spec.get("family", "response"),
                "normalization": self.normalization, "scale_floor": self.scale_floor,
                "information": "forecast"}


class WindowConditional(WindowInputs, dense.DenseConditional):
    pass


class WindowPoint(WindowInputs, dense.DenseResponse):
    pass


class WindowDensity(WindowInputs, dense.DenseMeanDistribution):
    pass


def build_model(specification):
    spec = dict(specification)
    classes = dict(window_conditional=WindowConditional, window_response=WindowPoint,
                   window_mean_distribution=WindowDensity)
    if spec.get("family") not in classes:
        return dense.build_model(spec)
    cls = classes[spec.pop("family")]
    if spec.pop("backbone", "dense_history") != "dense_history" or spec.pop("information", "forecast") != "forecast":
        raise ValueError("Expected the historical dense backbone and issued forecast information")
    if cls is WindowPoint and spec.get("architecture", "shared") != "shared":
        raise ValueError("The ordinary control uses the shared point head")
    return cls(**spec)


def verify_inference_contract(model, inputs, ds):
    checks = dense.verify_inference_contract(model, inputs, ds)
    if isinstance(model, WindowInputs):
        checks.update(normalization=model.normalization, scale_floor=model.scale_floor,
                      statistics_use_labels=False, output_inverse_log_transform=False)
    return checks
