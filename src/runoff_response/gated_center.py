"""Event-conditional center means with matched marginal-center/point controls.

The full-expectation and grouped-mean construction is established statistical
modeling. This module tests a residual-learning adaptation, not a new identity.
"""
import numpy as np
import torch
from torch.nn import functional as F
from . import conditional, contribution, dense
from .contribution import training_targets


class GatedCenter(dense.DenseConditional):
    def __init__(self, objective='conditional', kind='conditional', **kwargs):
        if kind != 'conditional' or objective not in ('conditional', 'marginal', 'point'):
            raise ValueError('Use the declared gated-center objectives')
        super().__init__(kind=kind, **kwargs)
        self.objective = objective

    def specification(self):
        return dict(super().specification(), family='gated_center', objective=self.objective)


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') != 'gated_center':
        return contribution.build_model(spec)
    spec.pop('family')
    if spec.pop('backbone', 'dense_history') != 'dense_history' or spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('Use the declared dense forecast condition')
    return GatedCenter(**spec)


def decode(output):
    center, p, amplitude, tail = conditional.decode(output)
    marginal = p[..., 0] * center + p[..., 1] - p[..., 2]
    return center, p, amplitude, marginal, marginal + tail


def loss_elements(model, output, residual):
    m0, _, amplitude, marginal, total = decode(output)
    if model.objective == 'point':
        return (total - residual).square()
    positive, negative = residual > 1., residual < -1.
    label = positive.long() + 2 * negative.long()
    event = -F.log_softmax(output[..., 1:4], -1).gather(-1, label[..., None]).squeeze(-1)
    magnitude = (positive * (amplitude[..., 0] - (residual - 1.)).square()
                 + negative * (amplitude[..., 1] - (-residual - 1.)).square())
    if model.objective == 'conditional':
        center_loss = (~(positive | negative)) * (m0 - residual).square()
    else:
        center_loss = (marginal - residual.clamp(-1., 1.)).square()
    return center_loss + event + magnitude


def predict(model, inputs, ds, batch=256):
    if not isinstance(model, GatedCenter):
        return contribution.predict(model, inputs, ds, batch)
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds['base']), batch):
            raw = model(*[x[start:start + batch] for x in inputs])
            values.append(decode(raw)[-1].numpy().astype(np.float64))
    prediction = np.maximum(ds['base'] + ds['scale'] * np.concatenate(values), 0.)
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite gated-center prediction')
    return prediction


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, GatedCenter):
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
            raise FloatingPointError('Nonfinite gated-center loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite gated-center gradient')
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
    if not isinstance(model, GatedCenter):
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
            raise AssertionError('Short lead reads long-lead-only inputs')
    small = {k: v[:128] for k, v in ds.items()}
    without_labels = {k: v for k, v in small.items() if k not in ('y', 'q90')}
    if not np.array_equal(predict(model, sample, small), predict(model, sample, without_labels)):
        raise AssertionError('Prediction uses observed target labels')
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True,
                context_length=model.context_length, objective=model.objective,
                all_predicted_components_evaluated_without_observed_regime=True)
