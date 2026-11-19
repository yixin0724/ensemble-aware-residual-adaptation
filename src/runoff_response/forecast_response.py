"""Experimental history-conditioned aggregation of issued precipitation prefixes.

These are ordered feature kernels, not identified physical routing or water
storage. The original standardized raw/log precipitation pair and summary are
used. A free context MLP is a functional, slightly larger ordinary control.
No numerical study has been completed merely by adding this implementation.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import dense, occurrence_cost
from .dense import predict, train_epoch, training_targets


REPRESENTATIONS = ("global_kernel", "state_kernel", "context_mlp")


class PrefixFeatures(nn.Module):
    """A shared map across the two legal prefix lengths, with separate masks."""
    def __init__(self, representation="state_kernel", kernels=8):
        super().__init__()
        if representation not in REPRESENTATIONS:
            raise ValueError("Unknown precipitation representation")
        if kernels != 8:
            raise ValueError("This first explicit construction uses eight kernels")
        self.representation, self.kernels = representation, kernels
        self.context_width = 116
        if representation == "context_mlp":
            self.mapping = nn.Sequential(nn.Linear(116 + 20 + 10, 32), nn.SiLU(), nn.Linear(32, 16))
        else:
            # Two fixed shape families, each with four initial response scales.
            self.log_tau = nn.Parameter(torch.log(torch.tensor([.5, 2., 8., 32.] * 2)))
            self.register_buffer("shape", torch.tensor([1.] * 4 + [2.] * 4))
            if representation == "state_kernel":
                self.modulator = nn.Sequential(nn.Linear(116, 32), nn.SiLU(), nn.Linear(32, 8))
                nn.init.zeros_(self.modulator[-1].weight)
                nn.init.zeros_(self.modulator[-1].bias)

    def kernel_weights(self, context, length):
        if self.representation == "context_mlp":
            raise ValueError("The ordinary MLP has no kernel weights")
        delta = 2 * torch.tanh(self.modulator(context)) if self.representation == "state_kernel" else 0.
        log_tau = self.log_tau.unsqueeze(0) + delta
        tau = torch.exp(log_tau.clamp(math.log(.1), math.log(256.)))
        # Half-step offset avoids a singular log at the final issued position.
        lag = torch.arange(length-1, -1, -1, dtype=context.dtype, device=context.device) + .5
        log_weight = (self.shape[None, :, None]-1.) * torch.log(lag)[None, None, :] - lag[None, None, :] / tau[:, :, None]
        return torch.softmax(log_weight, dim=-1).expand(len(context), -1, -1)

    def forward(self, context, weather):
        if context.ndim != 2 or context.shape[1] != self.context_width:
            raise ValueError("Expected 116 historical/state/calendar/base context features")
        if weather.ndim != 2 or weather.shape[1] not in (14, 26) or len(weather) != len(context):
            raise ValueError("Expected a four- or ten-position precipitation prefix")
        length = (weather.shape[1]-6)//2
        pairs = weather[:, 6:].reshape(len(weather), length, 2)
        if self.representation == "context_mlp":
            padded = F.pad(pairs, (0, 0, 0, 10-length)).flatten(1)
            mask = torch.arange(10, device=weather.device)[None] < length
            mask = mask.to(weather.dtype).expand(len(weather), -1)
            encoded = self.mapping(torch.cat((context, padded, mask), dim=-1))
        else:
            weights = self.kernel_weights(context, length)
            encoded = torch.einsum("nkt,ntc->nkc", weights, pairs).flatten(1)
        return torch.cat((weather[:, :6], encoded), dim=1)


class ForecastInputs:
    def __init__(self, *args, weather_representation="state_kernel", weather_kernels=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.weather_representation, self.weather_kernels = weather_representation, weather_kernels
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+40401)
            self.precipitation_features = PrefixFeatures(weather_representation, weather_kernels)
        # The common replacement head layers have the same initialization for
        # all representations; no inactive parameters are added for matching.
        groups = (list(self.center_heads) + list(self.tail_heads)
                  if hasattr(self, "center_heads") else list(self.heads))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+40402)
            for head in groups:
                head[0] = nn.Linear(116 + 22, self.widths[0])

    def forward(self, sequence, state, season, path1, path7, base_state):
        hidden = self.encoder(sequence)[1][0][-1]
        results = []
        for j, weather in enumerate((path1, path7)):
            context = torch.cat((hidden, state, season[:, j], base_state[:, j]), dim=1)
            features = torch.cat((context, self.precipitation_features(context, weather)), dim=1)
            if hasattr(self, "center_heads"):
                results.append(torch.cat((self.center_heads[j](features), self.tail_heads[j](features)), dim=-1))
            else:
                results.append(self.heads[j](features))
        return torch.stack(results, dim=1)

    def specification(self):
        spec = super().specification()
        return {**spec, "family": "prefix_"+spec.get("family", "response"),
                "weather_representation": self.weather_representation,
                "weather_kernels": self.weather_kernels, "information": "forecast"}


class ForecastConditional(ForecastInputs, dense.DenseConditional):
    pass


class ForecastPoint(ForecastInputs, dense.DenseResponse):
    pass


class ForecastDensity(ForecastInputs, dense.DenseMeanDistribution):
    pass


def build_model(specification):
    spec = dict(specification)
    classes = dict(prefix_conditional=ForecastConditional, prefix_response=ForecastPoint,
                   prefix_mean_distribution=ForecastDensity)
    if spec.get("family") not in classes:
        return occurrence_cost.build_model(spec)
    cls = classes[spec.pop("family")]
    if spec.pop("backbone", "dense_history") != "dense_history" or spec.pop("information", "forecast") != "forecast":
        raise ValueError("Expected dense historical inputs and issued forecast information")
    if cls is ForecastPoint and spec.get("architecture", "shared") != "shared":
        raise ValueError("This construction uses the shared point head")
    return cls(**spec)


def verify_inference_contract(model, inputs, ds):
    checks = dense.verify_inference_contract(model, inputs, ds)
    if isinstance(model, ForecastInputs):
        checks.update(weather_representation=model.weather_representation,
                      weather_kernels=model.weather_kernels, physical_routing_claim=False)
    return checks
