"""Soft endpoint membership and weighted excess means for signed residuals.

The endpoint probabilities represent coding mass, not exceedance probability.
Histogram labels and weighted conditional regression are established tools.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import contribution, marginal_histogram as marginal
from .contribution import training_targets


class BoundaryMembership(marginal.MarginalHistogram):
    def __init__(self, bins=17, objective='distribution', **kwargs):
        if objective not in ('distribution', 'point'):
            raise ValueError('Use component or matched total point supervision')
        super().__init__(bins=bins, objective=objective, **kwargs)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(torch.initial_seed() + 383)
            for head in self.tail_heads:
                old = head[-1]
                head[-1] = nn.Linear(old.in_features, 2)
                head[-1].weight.copy_(old.weight[3:5])
                head[-1].bias.copy_(old.bias[3:5])

    def specification(self):
        return dict(super().specification(), family='boundary_membership')


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') != 'boundary_membership':
        return contribution.build_model(spec)
    spec.pop('family')
    if spec.pop('backbone', 'dense_history') != 'dense_history' or spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('Use the declared dense history/forecast information')
    return BoundaryMembership(**spec)


def decode(model, output):
    k = model.bins
    logq = F.log_softmax(output[..., :k], -1)
    q = logq.exp()
    half = k // 2
    z = marginal.histogram.grid(1., k, device=output.device, dtype=output.dtype)[half+1:]
    center = ((q[..., half+1:] - q[..., :half].flip(-1)) * z).sum(-1)
    amplitude = F.softplus(output[..., k:k+2])
    total = center + q[..., -1] * amplitude[..., 0] - q[..., 0] * amplitude[..., 1]
    return center, logq, amplitude, total


def loss_elements(model, output, residual):
    _, logq, amplitude, total = decode(model, output)
    if model.objective == 'point':
        return (total - residual).square()
    target = marginal.histogram.two_hot(residual, 1., model.bins)
    positive = (residual - 1.).clamp_min(0.)
    negative = (-residual - 1.).clamp_min(0.)
    magnitude = (target[..., -1] * (amplitude[..., 0] - positive).square()
                 + target[..., 0] * (amplitude[..., 1] - negative).square())
    return -(target * logq).sum(-1) + magnitude


def predict(model, inputs, ds, batch=256):
    if not isinstance(model, BoundaryMembership):
        return contribution.predict(model, inputs, ds, batch)
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds['base']), batch):
            output = model(*[x[start:start+batch] for x in inputs])
            values.append(decode(model, output)[-1].numpy().astype(np.float64))
    prediction = np.maximum(ds['base'] + ds['scale'] * np.concatenate(values), 0.)
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite boundary-membership forecast')
    return prediction


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, BoundaryMembership):
        return contribution.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        loss = (loss_elements(model, model(*[x[take] for x in inputs]), target[take])
                * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite boundary-membership loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite boundary-membership gradient')
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    if not isinstance(model, BoundaryMembership):
        return contribution.verify_inference_contract(model, inputs, ds)
    sample = [x[:128].clone() for x in inputs]
    model.eval()
    with torch.inference_mode():
        before = model(*sample)
        changed = [x.clone() for x in sample]
        changed[2][:, 1] += 19.
        changed[4] *= -9.
        changed[5][:, 1] += 13.
        if not torch.equal(before[:, 0], model(*changed)[:, 0]):
            raise AssertionError('D+1 reads D+7-only information')
    small = {k: v[:128] for k, v in ds.items()}
    labels_removed = {k: v for k, v in small.items() if k not in ('y', 'q90')}
    if not np.array_equal(predict(model, sample, small), predict(model, sample, labels_removed)):
        raise AssertionError('Inference reads future labels')
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True,
        context_length=model.context_length, objective=model.objective,
        endpoint_semantics='expected two-hot membership, not exceedance probability')
