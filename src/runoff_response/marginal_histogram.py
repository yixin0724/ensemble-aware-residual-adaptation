"""Histogram supervision of C's marginal clipped center, with matched controls.

The signed occurrence/amplitude branches retain C's parameterization and
labels. Histogram regression and two-hot interpolation are established ideas;
this module tests their placement in the residual decomposition.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import contribution, dense, distributional_residual as histogram
from .contribution import training_targets


class MarginalHistogram(dense.DenseConditional):
    def __init__(self, bins=17, objective='distribution', kind='conditional', **kwargs):
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 3 or bins % 2 != 1:
            raise ValueError('Use an odd number of central support points >= 3')
        if kind != 'conditional' or objective not in ('distribution', 'center_point', 'point'):
            raise ValueError('Unknown marginal-center objective')
        super().__init__(kind=kind, **kwargs)
        self.bins, self.objective = bins, objective
        # Retain every original encoder, hidden layer and tail parameter. Only
        # the center's final linear readout changes; preserve the dropout RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed() + 382)
            for head in self.center_heads:
                head[-1] = nn.Linear(head[-1].in_features, bins)
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)

    def specification(self):
        return dict(super().specification(), family='marginal_histogram', bins=self.bins,
                    objective=self.objective)


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') != 'marginal_histogram':
        return contribution.build_model(spec)
    spec.pop('family')
    if spec.pop('backbone', 'dense_history') != 'dense_history' or spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('This study uses the dense encoder and declared forecast information')
    return MarginalHistogram(**spec)


def decode(model, output):
    k = model.bins
    logq = F.log_softmax(output[..., :k], -1)
    q = logq.exp()
    half = k // 2
    z = histogram.grid(1., k, device=output.device, dtype=output.dtype)[half + 1:]
    center = ((q[..., half + 1:] - q[..., :half].flip(-1)) * z).sum(-1)
    logp = F.log_softmax(output[..., k:k + 3], -1)
    p = torch.softmax(output[..., k:k + 3], -1)
    amplitude = F.softplus(output[..., k + 3:k + 5])
    total = center + p[..., 1] * amplitude[..., 0] - p[..., 2] * amplitude[..., 1]
    return center, logq, logp, amplitude, total


def loss_elements(model, output, residual):
    center, logq, logp, amplitude, total = decode(model, output)
    if model.objective == 'point':
        return (total - residual).square()
    positive, negative = residual > 1., residual < -1.
    label = positive.long() + 2 * negative.long()
    event = -logp.gather(-1, label[..., None]).squeeze(-1)
    magnitude = (positive * (amplitude[..., 0] - (residual - 1.)).square()
                 + negative * (amplitude[..., 1] - (-residual - 1.)).square())
    if model.objective == 'distribution':
        target = histogram.two_hot(residual, 1., model.bins)
        center_loss = -(target * logq).sum(-1)
    else:
        center_loss = (center - residual.clamp(-1., 1.)).square()
    return center_loss + event + magnitude


def predict(model, inputs, ds, batch=256):
    if not isinstance(model, MarginalHistogram):
        return contribution.predict(model, inputs, ds, batch)
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds['base']), batch):
            output = model(*[x[start:start + batch] for x in inputs])
            values.append(decode(model, output)[-1].numpy().astype(np.float64))
    prediction = np.maximum(ds['base'] + ds['scale'] * np.concatenate(values), 0.)
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite marginal-center prediction')
    return prediction


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, MarginalHistogram):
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
            raise FloatingPointError('Nonfinite marginal-center loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite marginal-center gradient')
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
    if not isinstance(model, MarginalHistogram):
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
    without_labels = {k: v for k, v in small.items() if k not in ('y', 'q90')}
    if not np.array_equal(predict(model, sample, small), predict(model, sample, without_labels)):
        raise AssertionError('Inference reads target labels')
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True,
                context_length=model.context_length, objective=model.objective,
                center_labels_on_all_dates=True, center_and_event_probabilities_normalized_separately=True)
