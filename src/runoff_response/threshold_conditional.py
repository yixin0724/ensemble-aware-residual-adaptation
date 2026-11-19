"""Explicit threshold sensitivity of C in the original runoff-residual units.

This is a hyperparameter/attribution study of C, not a newly invented method.
The center and amplitude squared errors retain the original residual units;
changing the threshold does not silently renormalize those loss terms.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from . import conditional, contribution, dense


class ThresholdConditional(dense.DenseConditional):
    def __init__(self, threshold=1., kind='conditional', **kwargs):
        if isinstance(threshold, bool) or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError('Threshold must be finite and positive')
        if kind not in ('conditional', 'product_mse'):
            raise ValueError('Use C or its identical-parameterization point control')
        super().__init__(kind=kind, **kwargs)
        self.threshold = float(threshold)

    def specification(self):
        return dict(super().specification(), family='threshold_conditional', threshold=self.threshold)


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') != 'threshold_conditional':
        return contribution.build_model(spec)
    spec.pop('family')
    if spec.pop('backbone', 'dense_history') != 'dense_history' or spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('The threshold study uses the declared dense forecast condition')
    return ThresholdConditional(**spec)


def loss_elements(model, output, residual):
    if model.threshold == 1.:
        return conditional.loss_elements(output, residual, model.kind)
    t = model.threshold
    center, probability, magnitude, tail = conditional.decode(output)
    center = t * center
    if model.kind == 'product_mse':
        return (center + tail - residual).square()
    positive, negative = residual > t, residual < -t
    label = positive.long() + 2 * negative.long()
    occurrence = -F.log_softmax(output[..., 1:4], -1).gather(-1, label[..., None]).squeeze(-1)
    amplitude = (positive * (magnitude[..., 0] - (residual - t)).square()
                 + negative * (magnitude[..., 1] - (-residual - t)).square())
    return (center - residual.clamp(-t, t)).square() + occurrence + amplitude


def training_targets(ds, model):
    return contribution.training_targets(ds, model)


def predict(model, inputs, ds, batch=256):
    if not isinstance(model, ThresholdConditional) or model.threshold == 1.:
        return contribution.predict(model, inputs, ds, batch)
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds['base']), batch):
            raw = model(*[x[start:start + batch] for x in inputs])
            center, _, _, tail = conditional.decode(raw)
            values.append((model.threshold * center + tail).numpy().astype(np.float64))
    result = np.maximum(ds['base'] + ds['scale'] * np.concatenate(values), 0.)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite threshold forecast')
    return result


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, ThresholdConditional) or model.threshold == 1.:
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
            raise FloatingPointError('Nonfinite threshold loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite threshold gradient')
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
    if not isinstance(model, ThresholdConditional):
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
            raise AssertionError('Short lead reads long-lead-only input')
    small = {k: v[:128] for k, v in ds.items()}
    unlabeled = {k: v for k, v in small.items() if k not in ('y', 'q90')}
    if not np.array_equal(predict(model, sample, small), predict(model, sample, unlabeled)):
        raise AssertionError('Prediction depends on targets')
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True,
                context_length=model.context_length, threshold=model.threshold)
