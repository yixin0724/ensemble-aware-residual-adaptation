# SPDX-License-Identifier: Apache-2.0
# Reference implementation: Copyright 2026 The Google Research Authors.
# Task adaptation: PyTorch residual history blocks with lead-specific runoff heads.
# Project additions: Copyright 2026 The Ensemble-Aware Residual Adaptation contributors.
# See NOTICE for the fixed reference source and adaptation details.
"""TiDE-inspired dense history encoding with the existing response heads.

Only the residual MLP encoder is adapted from the TiDE architectural idea.
This is not a reproduction of TiDE's full covariate encoder/temporal decoder.
See docs/dense-backbone.md for attribution and the exact differences.
"""
import math

import torch
from torch import nn

from . import contextual, mean_distribution
from .mean_distribution import predict, train_epoch, training_targets


class DenseResidual(nn.Module):
    """Linear-ReLU-linear/dropout path plus a learned linear skip."""

    def __init__(self, inputs, hidden, outputs, dropout=0.1, layer_norm=True):
        super().__init__()
        self.first = nn.Linear(inputs, hidden)
        self.second = nn.Linear(hidden, outputs)
        self.skip = nn.Linear(inputs, outputs)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(outputs) if layer_norm else nn.Identity()

    def forward(self, x):
        return self.norm(self.dropout(self.second(torch.relu(self.first(x)))) + self.skip(x))


class DenseHistoryEncoder(nn.Module):
    """A fixed-window dense map; LSTM-shaped return only for head compatibility."""

    def __init__(self, context_length=128, dense_hidden=128, dense_dropout=0.1,
                 dense_layer_norm=True):
        super().__init__()
        for value in (context_length, dense_hidden):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('History length and hidden width must be positive integers')
        if isinstance(dense_dropout, bool) or not math.isfinite(dense_dropout) or not 0 <= dense_dropout < 1:
            raise ValueError('dropout must be finite and in [0, 1)')
        if not isinstance(dense_layer_norm, bool):
            raise ValueError('dense_layer_norm must be boolean')
        self.context_length = context_length
        self.blocks = nn.Sequential(
            DenseResidual(context_length * 6, dense_hidden, 32, dense_dropout, dense_layer_norm),
            DenseResidual(32, dense_hidden, 32, dense_dropout, dense_layer_norm),
        )

    def embedding(self, sequence):
        if sequence.ndim != 3 or tuple(sequence.shape[1:]) != (self.context_length, 6):
            raise ValueError(f'Expected (batch, {self.context_length}, 6) history')
        return self.blocks(sequence.flatten(1))

    def forward(self, sequence):
        hidden = self.embedding(sequence).unsqueeze(0)
        return None, (hidden, None)


class DenseInputs:
    def __init__(self, *args, dense_hidden=128, dense_dropout=0.1, dense_layer_norm=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.dense_hidden = dense_hidden
        self.dense_dropout = float(dense_dropout)
        self.dense_layer_norm = dense_layer_norm
        self.initial_forget_bias = None
        # Give every head family the same initial dense encoder for a given seed.
        # Retain each established head's RNG order and all of its initialization.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed())
            self.encoder = DenseHistoryEncoder(self.context_length, dense_hidden,
                                               dense_dropout, dense_layer_norm)

    def specification(self):
        spec = super().specification()
        spec.pop('initial_forget_bias', None)
        return dict(**spec, backbone='dense_history', dense_hidden=self.dense_hidden,
                    dense_dropout=self.dense_dropout, dense_layer_norm=self.dense_layer_norm)


class DenseConditional(DenseInputs, contextual.ContextConditional):
    pass


class DenseResponse(DenseInputs, contextual.ContextResponse):
    pass


class DenseMeanDistribution(DenseInputs, mean_distribution.MeanDistributionResponse):
    pass


def build_model(specification):
    spec = dict(specification)
    if spec.pop('backbone', 'dense_history') != 'dense_history':
        raise ValueError('Expected the dense history backbone')
    if spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('Expected the declared forecast information condition')
    if 'initial_forget_bias' in spec:
        raise ValueError('Forget gates do not exist in the dense backbone')
    family = spec.pop('family', 'response')
    classes = dict(conditional=DenseConditional, response=DenseResponse,
                   mean_distribution=DenseMeanDistribution)
    if family not in classes:
        raise ValueError(family)
    if family == 'response' and spec.get('architecture', 'shared') != 'shared':
        raise ValueError('This dense study supports a shared history encoder')
    return classes[family](**spec)


def verify_inference_contract(model, inputs, ds):
    checks = mean_distribution.verify_inference_contract(model, inputs, ds)
    checks.pop('initial_forget_bias', None)
    return {**checks, 'backbone': 'dense_history', 'context_length': model.context_length,
            'no_recurrent_state': True}
