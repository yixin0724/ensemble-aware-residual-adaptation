"""Weather-only first-layer residual with the original intercept subspace.

This module widens the placement of an existing adaptation primitive. It is not
a physical precipitation correction. Its initial forward retains the exact
selected affine-weather computation, including the explicit frozen scales.
"""
import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import weather_objective_adaptation as previous


class WeatherDelta(nn.Module):
    def __init__(self, dimension, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2 * width, dimension))
        # Preserve U b rather than adding an unconstrained 192-dimensional bias.
        self.bias = nn.Parameter(torch.zeros(dimension))

    def forward(self, weather, source_columns):
        return F.linear(weather, self.weight) + F.linear(self.bias, source_columns)


class WeatherDirectProjection(previous.WeatherObjectiveAdaptation):
    def __init__(self, core, *, adaptation_objective, mode="full", offsets):
        super().__init__(core, adaptation_objective=adaptation_objective, mode=mode, offsets=offsets)
        self.anchors = self.transforms
        self.anchors.requires_grad_(False)
        self.anchors.eval()
        width = self.core.widths[0]
        self.transforms = nn.ModuleList([WeatherDelta(d, width) for d in previous.DIMENSIONS])

    @classmethod
    def from_affine(cls, affine):
        if type(affine) is not previous.WeatherObjectiveAdaptation or affine.mode != "full":
            raise TypeError("Use one of the frozen full-input source/point objective checkpoints")
        result = cls(copy.deepcopy(affine.core), adaptation_objective=affine.adaptation_objective,
                     mode=affine.mode, offsets=affine.offsets)
        result.anchors.load_state_dict(affine.transforms.state_dict())
        result.eval()
        return result

    def source_columns(self, lead):
        d = previous.DIMENSIONS[lead]
        return torch.cat((self.center_heads[lead][0].weight[:, -d:],
                          self.tail_heads[lead][0].weight[:, -d:]), dim=0).detach()

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "anchors"):
            self.anchors.eval()
        return self

    def preactivations(self, sequence, state, season, path1, path7, base_state, scales):
        self.threshold(scales)
        log_scale = torch.log(scales.detach())
        hidden = self.encoder(sequence)[1][0][-1]
        history = torch.cat((hidden, state), dim=1)
        results = []
        for j, weather in enumerate((path1, path7)):
            # Exactly the old full-affine evaluation order at delta=0.
            initial = weather * getattr(self, f"mask_{j}") + getattr(self, f"offset_{j}")
            initial = initial + self.anchors[j](weather)
            x = torch.cat((history, season[:, j], base_state[:, j], initial), dim=1)
            delta = self.transforms[j](weather, self.source_columns(j))
            center = self.center_heads[j][0](x) + self.core.scale_readouts[j](log_scale[:, j])
            tail = self.tail_heads[j][0](x) + self.core.scale_readouts[j + 2](log_scale[:, j])
            width = self.core.widths[0]
            results.append((center + delta[:, :width], tail + delta[:, width:]))
        return results

    def forward(self, sequence, state, season, path1, path7, base_state, scales):
        pairs = self.preactivations(sequence, state, season, path1, path7, base_state, scales)
        return self.forward_from_preactivations(pairs)

    def forward_from_preactivations(self, pairs):
        outputs = []
        for j, (center, tail) in enumerate(pairs):
            for layer in self.center_heads[j][1:]:
                center = layer(center)
            for layer in self.tail_heads[j][1:]:
                tail = layer(tail)
            outputs.append(torch.cat((center, tail), dim=-1))
        return torch.stack(outputs, dim=1)

    def specification(self):
        return dict(family="weather_direct_projection", core=self.core.specification(),
                    mode=self.mode, offsets=self.offsets, adaptation_objective=self.adaptation_objective)

    def parameter_counts(self):
        return dict(frozen_source=sum(p.numel() for p in self.core.parameters()),
                    frozen_affine_anchor=sum(p.numel() for p in self.anchors.parameters()),
                    weather_coefficients=sum(x.weight.numel() for x in self.transforms),
                    same_subspace_intercepts=sum(x.bias.numel() for x in self.transforms),
                    trainable=sum(p.numel() for p in self.parameters() if p.requires_grad))


def build_model(specification):
    spec = dict(specification)
    if spec.pop("family") != "weather_direct_projection":
        raise ValueError("Expected weather-only direct-projection residual")
    return WeatherDirectProjection(previous.previous.original.build_model(spec.pop("core")), **spec)


def column_basis(columns, relative_tolerance=1e-10):
    u = np.asarray(columns, dtype=np.float64)
    left, singular, _ = np.linalg.svd(u, full_matrices=False)
    if not np.isfinite(singular).all() or singular[0] <= 0:
        raise ValueError("The actual source weather matrix must be finite and nonzero")
    rank = int(np.sum(singular > singular[0] * relative_tolerance))
    return left[:, :rank], dict(relative_tolerance=relative_tolerance, rank=rank,
        singular_values=singular.tolist(),
        ranks_by_tolerance={str(t): int(np.sum(singular > singular[0] * t)) for t in (1e-10, 1e-8, 1e-6)})


training_targets = previous.training_targets
loss_elements = previous.loss_elements
predict = previous.predict
verify_inference_contract = previous.verify_inference_contract
