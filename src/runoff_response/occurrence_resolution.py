"""Experimental within-center supervision of the occurrence representation.

The deployed parameterization remains exactly C. An auxiliary training head
can distinguish ordinary residuals instead of seeing only the coarse 'none'
event label. Auxiliary targets are existing regression/classification ideas;
their usefulness here is an empirical hypothesis, not an established mechanism.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import conditional, contribution, dense, distributional_residual as histogram


class OccurrenceResolution(dense.DenseConditional):
    def __init__(self, aux_encoding='histogram', aux_location='tail', coefficient=.25,
                 bins=17, kind='conditional', **kwargs):
        if aux_encoding not in ('histogram', 'scalar') or aux_location not in ('tail', 'center'):
            raise ValueError('Unknown auxiliary task/location')
        if isinstance(coefficient, bool) or not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError('coefficient must be finite and nonnegative')
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 3 or bins % 2 != 1:
            raise ValueError('Use an odd number of support points')
        if kind != 'conditional':
            raise ValueError('The primary objective and deployed decoder remain C')
        super().__init__(kind=kind, **kwargs)
        self.aux_encoding, self.aux_location = aux_encoding, aux_location
        self.coefficient, self.bins = float(coefficient), bins
        # Creating training-only layers must not change C's weights or the RNG
        # state used by its dropout. Coefficient zero can replay C exactly.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed() + 381)
            channels = bins if aux_encoding == 'histogram' else 1
            self.auxiliary_heads = nn.ModuleList([nn.Linear(self.widths[-1], channels) for _ in range(2)])
            for head in self.auxiliary_heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def specification(self):
        return dict(super().specification(), family='occurrence_resolution',
                    aux_encoding=self.aux_encoding, aux_location=self.aux_location,
                    coefficient=self.coefficient, bins=self.bins)

    def forward(self, sequence, state, season, path1, path7, base_state):
        if sequence.shape[1] != self.context_length:
            raise ValueError('Historical context differs from the saved specification')
        hidden = self.encoder(sequence)[1][0][-1]
        history = torch.cat((hidden, state), dim=1)
        outputs = []
        for j, weather in enumerate((path1, path7)):
            x = torch.cat((history, season[:, j], base_state[:, j], weather), dim=1)
            ch = self.center_heads[j][:-1](x)
            th = self.tail_heads[j][:-1](x)
            primary = torch.cat((self.center_heads[j][-1](ch), self.tail_heads[j][-1](th)), dim=-1)
            if self.training and self.coefficient > 0:
                ordinary = self.auxiliary_heads[j](th if self.aux_location == 'tail' else ch)
                primary = torch.cat((primary, ordinary), dim=-1)
            outputs.append(primary)
        return torch.stack(outputs, dim=1)


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') != 'occurrence_resolution':
        return histogram.build_model(spec)
    spec.pop('family')
    if spec.pop('backbone', 'dense_history') != 'dense_history' or spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('This experiment declares the dense encoder and forecast information')
    return OccurrenceResolution(**spec)


def loss_elements(model, output, residual):
    primary = conditional.loss_elements(output[..., :6], residual, 'conditional')
    if model.coefficient == 0:
        return primary
    ordinary = residual.abs() <= 1.
    if model.aux_encoding == 'histogram':
        target = histogram.two_hot(residual, 1., model.bins)
        extra = -(target * F.log_softmax(output[..., 6:], -1)).sum(-1)
    else:
        extra = (torch.tanh(output[..., 6]) - residual.clamp(-1., 1.)).square()
    # Only central observations supervise the auxiliary within-center task.
    # All-date reduction, no inverse-frequency normalization or future routing.
    return primary + model.coefficient * ordinary * extra


def training_targets(ds, model):
    return histogram.training_targets(ds, model)


def predict(model, inputs, ds, batch=256):
    if isinstance(model, OccurrenceResolution):
        return contribution.predict(model, inputs, ds, batch)
    return histogram.predict(model, inputs, ds, batch)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, OccurrenceResolution):
        return histogram.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (loss_elements(model, output, target[take]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite auxiliary occurrence loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite auxiliary occurrence gradient')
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
    if not isinstance(model, OccurrenceResolution):
        return histogram.verify_inference_contract(model, inputs, ds)
    checks = contribution.verify_inference_contract(model, inputs, ds)
    model.eval()
    with torch.inference_mode():
        actual = model(*[x[:8] for x in inputs])
    if actual.shape[-1] != 6:
        raise AssertionError('Training-only outputs were retained during deployment')
    return dict(checks, auxiliary_removed_at_inference=True, aux_encoding=model.aux_encoding,
                aux_location=model.aux_location, coefficient=model.coefficient)
