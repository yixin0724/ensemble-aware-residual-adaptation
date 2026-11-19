# SPDX-License-Identifier: Apache-2.0
# Reference implementation: Copyright 2026 The Google Research Authors.
# Task adaptation: PyTorch endpoint forecasts with separate permitted weather views.
# Project additions: Copyright 2026 The Ensemble-Aware Residual Adaptation contributors.
# See NOTICE for the fixed reference source and adaptation details.
"""TiDE-style direct-Q forecasting with two separately permitted endpoints.

This is a task adaptation of Das et al. (arXiv:2304.08424v5), not a reproduction
of its benchmark results. It retains a raw-Q linear path, positional covariate
projection, a global dense encoder/decoder, and temporal covariate readout.
Unused intervening target outputs are not instantiated. Only the historical
and weather projections share parameters between the two endpoints.
"""
import math

import numpy as np
import torch
from torch import nn

from .dense import DenseResidual


class TemporalReadout(nn.Module):
    """Residual scalar readout; deliberately no scalar LayerNorm."""

    def __init__(self, width, hidden, dropout):
        super().__init__()
        self.first = nn.Linear(width, hidden)
        self.second = nn.Linear(hidden, 1)
        self.skip = nn.Linear(width, 1)
        self.dropout = nn.Dropout(dropout)

    def capture(self, value):
        preactivation = self.first(value)
        features = torch.relu(preactivation)
        prediction = self.dropout(self.second(features)) + self.skip(value)
        return prediction, preactivation, features


class Endpoint(nn.Module):
    def __init__(self, prefix, context, projection, hidden, decoder, temporal, dropout):
        super().__init__()
        self.prefix = prefix
        # State includes historical summaries, missingness, and static attributes.
        inputs = context + context * projection + prefix * projection + 77 + 4 + 3 + 6
        self.encoder = nn.Sequential(
            DenseResidual(inputs, hidden, hidden, dropout, True),
            DenseResidual(hidden, hidden, hidden, dropout, True),
        )
        self.decoder = DenseResidual(hidden, hidden, decoder, dropout, True)
        self.temporal = TemporalReadout(decoder + projection, temporal, dropout)
        self.linear = nn.Linear(context, 1)

    def capture(self, raw_history, historical_features, weather_features, state, season, base_state, summary):
        value = torch.cat((raw_history, historical_features.flatten(1),
                           weather_features.flatten(1), state, season, base_state, summary), -1)
        decoding = self.decoder(self.encoder(value))
        earlier = torch.cat((decoding, weather_features[:, -1]), -1)
        nonlinear, preactivation, features = self.temporal.capture(earlier)
        result = nonlinear + self.linear(raw_history)
        return result, earlier, preactivation, features


class TiDEEndpoints(nn.Module):
    """Predict Q/s; basin loss scales are fixed, positive, and pre-evaluation."""

    def __init__(self, sequence_mean, sequence_std, context=128, projection=4,
                 hidden=128, decoder=16, temporal=32, dropout=.1):
        super().__init__()
        for value in (context, projection, hidden, decoder, temporal):
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError("Positive non-scalar latent widths are required")
        if context != 128 or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("Keep the explicit 128-day task contract")
        if len(sequence_mean) != 3 or len(sequence_std) != 3:
            raise ValueError("Frozen Q/P/T sequence scalers required")
        if not np.isfinite(sequence_mean).all() or not np.isfinite(sequence_std).all() or min(sequence_std) <= 0:
            raise ValueError("Invalid sequence scaler")
        self.config = dict(sequence_mean=list(sequence_mean), sequence_std=list(sequence_std),
                           context=context, projection=projection, hidden=hidden,
                           decoder=decoder, temporal=temporal, dropout=float(dropout))
        self.register_buffer("q_mean", torch.tensor(float(sequence_mean[0]), dtype=torch.float64))
        self.register_buffer("q_std", torch.tensor(float(sequence_std[0]), dtype=torch.float64))
        self.history_projection = DenseResidual(6, 32, projection, dropout, True)
        self.weather_projection = DenseResidual(2, 32, projection, dropout, True)
        self.endpoints = nn.ModuleList([
            Endpoint(prefix, context, projection, hidden, decoder, temporal, dropout)
            for prefix in (4, 10)
        ])

    def specification(self):
        return dict(family="tide_direct_q_endpoints_v1", **self.config)

    def original_q(self, sequence):
        value = torch.expm1(sequence[..., 0].to(torch.float64) * self.q_std + self.q_mean)
        # Zero is a missing-value fill only; the valid-Q flag remains an input.
        return torch.where(sequence[..., 3] > .5, value.clamp_min(0), 0.)

    def capture(self, sequence, state, season, path1, path7, base_state, scale):
        if sequence.ndim != 3 or tuple(sequence.shape[1:]) != (128, 6):
            raise ValueError("Expected 128 historical positions and six channels")
        n = sequence.shape[0]
        for value, shape in ((state, (n, 77)), (season, (n, 2, 4)),
                             (path1, (n, 14)), (path7, (n, 26)),
                             (base_state, (n, 2, 3)), (scale, (n, 2))):
            if tuple(value.shape) != shape:
                raise ValueError(f"Unexpected direct-Q input shape: {tuple(value.shape)}")
        q = self.original_q(sequence)
        historical = self.history_projection(sequence)
        outputs, earlier, preactivations, features = [], [], [], []
        for j, (endpoint, path) in enumerate(zip(self.endpoints, (path1, path7))):
            # No concatenation or normalization of the other endpoint's path.
            projected = self.weather_projection(path[:, 6:].reshape(n, endpoint.prefix, 2))
            result, previous, preactivation, hidden = endpoint.capture(
                (q / scale[:, j, None].to(torch.float64)).to(torch.float32), historical,
                projected, state, season[:, j], base_state[:, j], path[:, :6])
            outputs.append(result.squeeze(-1))
            earlier.append(previous[:, None])
            preactivations.append(preactivation[:, None])
            features.append(hidden[:, None])
        return dict(raw=torch.stack(outputs, 1), earlier=torch.stack(earlier, 1),
                    preactivation=torch.stack(preactivations, 1), features=torch.stack(features, 1))

    def forward(self, *inputs):
        return self.capture(*inputs)["raw"]


def build_model(specification):
    spec = dict(specification)
    if spec.pop("family") != "tide_direct_q_endpoints_v1":
        raise ValueError("Wrong direct-Q model specification")
    return TiDEEndpoints(**spec)


def decode_q(raw, scale):
    raw, scale = np.asarray(raw, np.float64), np.asarray(scale, np.float64)
    if raw.shape != scale.shape or not np.isfinite(raw).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Finite Q/s predictions and positive frozen scales required")
    return np.maximum(scale * raw, 0.)
