"""Experimental categorical residual learning with explicit signed tail means.

Histogram cross entropy and two-hot interpolation are existing methods (Imani
and White, ICML 2018; Farebrother et al., ICML 2024). This experimental module
combines them with the project's signed excess targets. Optional absorbing
nearest-neighbor smoothing preserves each encoded target's first moment.
No empirical or novelty claim follows from that algebraic property alone.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import contribution, dense
from .models import make_head


def grid(radius, bins, *, device=None, dtype=torch.float32):
    return torch.linspace(-radius, radius, bins, device=device, dtype=dtype)


def two_hot(residual, radius, bins):
    """Barycentric weights: the left weight is (right - y) / interval width."""
    position = ((residual.clamp(-radius, radius) + radius) * ((bins - 1) / (2 * radius)))
    left = position.floor().long().clamp(0, bins - 1)
    right = (left + 1).clamp_max(bins - 1)
    fraction = (position - left).clamp(0, 1)
    target = residual.new_zeros((*residual.shape, bins))
    target.scatter_add_(-1, left.unsqueeze(-1), (1 - fraction).unsqueeze(-1))
    target.scatter_add_(-1, right.unsqueeze(-1), fraction.unsqueeze(-1))
    return target


def martingale_smooth(target, steps):
    """Interior: 1/4 left, 1/2 stay, 1/4 right; endpoints are absorbing.

    For an equally spaced support, this stochastic kernel preserves the mean.
    Endpoints must not reflect or renormalize an ordinary Gaussian kernel.
    """
    for _ in range(steps):
        interior = target[..., 1:-1]
        result = torch.zeros_like(target)
        result[..., 0] = target[..., 0]
        result[..., -1] = target[..., -1]
        result[..., 1:-1] += .5 * interior
        result[..., :-2] += .25 * interior
        result[..., 2:] += .25 * interior
        target = result
    return target


def histogram_targets(residual, radius, bins, smoothing, smoothing_steps=2, sigma_ratio=.75):
    if smoothing in ('twohot', 'martingale'):
        target = two_hot(residual, radius, bins)
        return martingale_smooth(target, smoothing_steps) if smoothing == 'martingale' else target
    if smoothing != 'gauss':
        raise ValueError(smoothing)
    # Histogram bins are centered at the same points as the two-hot support.
    # The Gaussian is normalized over the finite edge range; its discretized
    # mean is not asserted to equal the original target near boundaries.
    centers = grid(radius, bins, device=residual.device, dtype=torch.float64)
    width = 2 * radius / (bins - 1)
    edges = torch.cat((centers - width / 2, centers[-1:] + width / 2))
    z = (edges - residual.double().clamp(-radius, radius).unsqueeze(-1)) / (sigma_ratio * width)
    cdf = .5 * (1 + torch.erf(z / math.sqrt(2)))
    target = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0)
    return (target / target.sum(-1, keepdim=True)).to(residual.dtype)


class CategoricalResidual(dense.DenseConditional):
    def __init__(self, bins=17, radius=1., smoothing='martingale', smoothing_steps=2,
                 objective='distribution', tail_completion=True, sigma_ratio=.75,
                 widths=(96, 32), **kwargs):
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 3 or bins % 2 != 1:
            raise ValueError('Use an odd number of support points >= 3')
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError('radius must be positive')
        if smoothing not in ('twohot', 'martingale', 'gauss') or objective not in ('distribution', 'point'):
            raise ValueError('Unknown target encoding or objective')
        if isinstance(smoothing_steps, bool) or not isinstance(smoothing_steps, int) or smoothing_steps < 0:
            raise ValueError('smoothing_steps must be a nonnegative integer')
        if not isinstance(tail_completion, bool) or not math.isfinite(sigma_ratio) or sigma_ratio <= 0:
            raise ValueError('Invalid tail or smoothing setting')
        super().__init__(kind='conditional', widths=widths, **kwargs)
        self.bins, self.radius = bins, float(radius)
        self.smoothing, self.smoothing_steps = smoothing, smoothing_steps
        self.objective, self.tail_completion, self.sigma_ratio = objective, tail_completion, float(sigma_ratio)
        # Two MLPs retain the C head layout. The output dimension changes only.
        self.center_heads = nn.ModuleList([make_head(w, bins, widths) for w in (14, 26)])
        self.tail_heads = nn.ModuleList([make_head(w, 4, widths) for w in (14, 26)])
        with torch.no_grad():
            for center, tail in zip(self.center_heads, self.tail_heads):
                center[-1].bias.fill_(math.log(.95 / bins))
                tail[-1].bias[:2].fill_(math.log(.025))
                tail[-1].bias[2:].fill_(math.log(math.expm1(1.)))

    def specification(self):
        spec = super().specification()
        spec.pop('kind')
        return {**spec, 'family': 'categorical_residual', 'bins': self.bins, 'radius': self.radius,
                'smoothing': self.smoothing, 'smoothing_steps': self.smoothing_steps,
                'objective': self.objective, 'tail_completion': self.tail_completion,
                'sigma_ratio': self.sigma_ratio}


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') != 'categorical_residual':
        return contribution.build_model(spec)
    spec.pop('family')
    if spec.pop('backbone', 'dense_history') != 'dense_history':
        raise ValueError('Categorical residual study uses the declared dense encoder')
    if spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('This experiment declares forecast input')
    return CategoricalResidual(**spec)


def decode(model, output):
    k = model.bins
    if model.tail_completion:
        logp = F.log_softmax(output[..., :k + 2], dim=-1)
    else:
        logp = F.log_softmax(output[..., :k], dim=-1)
    p = logp.exp()
    mu = F.softplus(output[..., k + 2:k + 4])
    # Symmetric differences give exactly zero at the common initial state.
    half = k // 2
    positive = grid(model.radius, k, device=output.device, dtype=output.dtype)[half + 1:]
    center = ((p[..., half + 1:k] - p[..., :half].flip(-1)) * positive).sum(-1)
    total = center
    if model.tail_completion:
        total = total + p[..., k] * (model.radius + mu[..., 0]) - p[..., k + 1] * (model.radius + mu[..., 1])
    return total, logp, mu


def encoded_targets(model, residual):
    body = histogram_targets(residual, model.radius, model.bins, model.smoothing,
                             model.smoothing_steps, model.sigma_ratio)
    if not model.tail_completion:
        return body
    positive, negative = residual > model.radius, residual < -model.radius
    central = ~(positive | negative)
    return torch.cat((body * central.unsqueeze(-1), positive.unsqueeze(-1), negative.unsqueeze(-1)), dim=-1)


def loss_elements(model, output, residual):
    total, logp, mu = decode(model, output)
    if model.objective == 'point':
        return (total - residual).square()
    target = encoded_targets(model, residual)
    loss = -(target * logp).sum(-1)
    if model.tail_completion:
        positive, negative = residual > model.radius, residual < -model.radius
        # All-date reduction; conditional amplitudes receive no zero targets on
        # non-event dates. No inverse-frequency event reweighting is applied.
        loss = loss + positive * (mu[..., 0] - (residual - model.radius)).square()
        loss = loss + negative * (mu[..., 1] - (-residual - model.radius)).square()
    return loss


def training_targets(ds, model):
    return contribution.training_targets(ds, model)


def predict(model, inputs, ds, batch=256):
    if not isinstance(model, CategoricalResidual):
        return contribution.predict(model, inputs, ds, batch)
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds['base']), batch):
            output = model(*[x[start:start + batch] for x in inputs])
            values.append(decode(model, output)[0].numpy().astype(np.float64))
    result = np.maximum(ds['base'] + ds['scale'] * np.concatenate(values), 0.)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite categorical residual forecast')
    return result


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, CategoricalResidual):
        return contribution.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (loss_elements(model, output, target[take]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite distributional residual loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite distributional residual gradient')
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
    if not isinstance(model, CategoricalResidual):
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
            raise AssertionError('D+1 reads D+7-only input')
    small = {k: v[:128] for k, v in ds.items()}
    first = predict(model, sample, small)
    without_labels = {k: v for k, v in small.items() if k not in ('y', 'q90')}
    if not np.array_equal(first, predict(model, sample, without_labels)):
        raise AssertionError('Inference reads target labels')
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True,
                context_length=model.context_length, smoothing=model.smoothing,
                tail_completion=model.tail_completion, objective=model.objective)
