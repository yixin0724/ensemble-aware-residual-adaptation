"""Importance-corrected row sampling for existing multiscale regressors.

The inverse-probability identity and output-gradient proxy are inspired by
Katharopoulos & Fleuret, ICML 2018. This is a global epoch-level adaptation,
not their online presampling algorithm or a claimed new sampling identity.
"""
import hashlib
import math
import time
import numpy as np
import torch

from . import conditional, dense, multiscale_history

POLICIES = ('uniform', 'absolute_loss', 'output_gradient')


def probabilities(score, uniform_fraction=.5):
    score = np.asarray(score, dtype=np.float64)
    if (score.ndim != 1 or not len(score) or not np.isfinite(score).all()
            or np.any(score < 0)):
        raise ValueError('A nonempty finite nonnegative row-score vector is required')
    if not math.isfinite(uniform_fraction) or not 0 < uniform_fraction <= 1:
        raise ValueError('A positive uniform fraction no greater than one is required')
    n = len(score)
    # Rescale before summing to avoid overflow without changing probabilities.
    peak = float(score.max())
    if peak == 0 or uniform_fraction == 1:
        return np.full(n, 1. / n)
    relative = score / peak
    result = uniform_fraction / n + (1 - uniform_fraction) * relative / relative.sum()
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise FloatingPointError('Invalid sampling probabilities')
    return result


def inverse_probability(p, take):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError('Positive finite probabilities are required')
    if not np.isclose(p.sum(), 1., atol=1e-12, rtol=1e-12):
        raise ValueError('Sampling probabilities must sum to one')
    take = np.asarray(take)
    if not np.issubdtype(take.dtype, np.integer) or np.any(take < 0) or np.any(take >= len(p)):
        raise ValueError('Sampling indexes are out of range')
    return 1. / (len(p) * p[take])


class SamplingPolicy:
    def __init__(self, *args, sampling='uniform', uniform_fraction=.5, **kwargs):
        if sampling not in POLICIES:
            raise ValueError('Unknown sampling policy')
        if not math.isfinite(uniform_fraction) or not 0 < uniform_fraction <= 1:
            raise ValueError('Invalid uniform mixture fraction')
        super().__init__(*args, **kwargs)
        self.sampling = sampling
        self.uniform_fraction = float(uniform_fraction)

    def specification(self):
        result = super().specification()
        result.update(base_family=result.get('family', 'response'), family='importance_sampling',
                      sampling=self.sampling, uniform_fraction=self.uniform_fraction)
        return result


class ConditionalSampler(SamplingPolicy, multiscale_history.MultiscaleConditional):
    pass


class OrdinarySampler(SamplingPolicy, multiscale_history.MultiscaleResponse):
    pass


def build_model(specification):
    spec = dict(specification)
    if spec.pop('family', None) != 'importance_sampling':
        raise ValueError('Expected the importance_sampling family')
    family = spec.pop('base_family')
    if spec.pop('backbone', 'multiscale_history') != 'multiscale_history':
        raise ValueError('This study uses multiscale historical inputs')
    if spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('Expected forecast information')
    if family == 'conditional' and spec.get('kind') in ('conditional', 'product_mse'):
        return ConditionalSampler(**spec)
    if family == 'response' and spec.get('kind') in ('plain_mse', 'plain_huber'):
        return OrdinarySampler(**spec)
    raise ValueError('Unsupported underlying model and objective')


def row_objective(model, output, target, weight):
    return conditional.model_loss(model, output, target).mean(dim=1) * weight


def row_scores(model, inputs, target, weight, guard=None, batch=1024):
    """Scores are computed at fixed parameters without consuming dropout RNG.

    Each output gradient corresponds to that row's original weighted loss.
    Probabilities and their gradients are never part of model backpropagation.
    """
    n = len(target)
    if weight.ndim != 1 or len(weight) != n or any(len(x) != n for x in inputs):
        raise ValueError('Rows of inputs, targets, and weights must match')
    if model.sampling == 'uniform':
        return np.ones(n, dtype=np.float64)
    was_training = model.training
    model.eval()
    scores = []
    try:
        for start in range(0, n, batch):
            end = min(start + batch, n)
            with torch.no_grad():
                output = model(*[x[start:end] for x in inputs])
            if model.sampling == 'absolute_loss':
                with torch.no_grad():
                    value = row_objective(model, output, target[start:end], weight[start:end]).abs()
            else:
                raw = output.detach().requires_grad_(True)
                objective = row_objective(model, raw, target[start:end], weight[start:end])
                gradient = torch.autograd.grad(objective.sum(), raw)[0]
                value = gradient.detach().double().flatten(1).norm(dim=1)
            scores.append(value.detach().cpu().numpy().astype(np.float64))
            if guard is not None:
                guard.check()
    finally:
        model.train(was_training)
    result = np.concatenate(scores)
    if not np.isfinite(result).all() or np.any(result < 0):
        raise FloatingPointError('Nonfinite importance scores')
    return result


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    n = len(target)
    begin = time.monotonic()
    score = row_scores(model, inputs, target, weight, guard)
    p = probabilities(score, model.uniform_fraction)
    scoring_seconds = time.monotonic() - begin
    take_all = rng.choice(n, size=n, replace=True, p=p)
    correction = inverse_probability(p, take_all)
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    begin = time.monotonic()
    for start in range(0, n, 128):
        indexes = take_all[start:start + 128]
        take = torch.as_tensor(indexes)
        factor = torch.as_tensor(correction[start:start + 128], dtype=weight.dtype)
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        losses = conditional.model_loss(model, output, target[take])
        loss = (losses * weight[take, None] * factor[:, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite importance-corrected loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite importance-corrected gradient')
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total / n, clipped_batches=clipped, batches=batches,
        maximum_gradient_norm=maximum_norm, scoring_seconds=scoring_seconds,
        update_seconds=time.monotonic() - begin, rows_scored=0 if model.sampling == 'uniform' else n,
        rows_drawn=n, distinct_rows_drawn=int(len(np.unique(take_all))),
        effective_sampling_rows=float(1. / np.sum(p * p)),
        maximum_probability=float(p.max()), minimum_probability=float(p.min()),
        minimum_draw_correction=float(correction.min()), maximum_draw_correction=float(correction.max()),
        probabilities_sha256=hashlib.sha256(p.tobytes()).hexdigest(),
        sample_indexes_sha256=hashlib.sha256(take_all.astype(np.int64).tobytes()).hexdigest())


predict = dense.predict
training_targets = dense.training_targets


def verify_inference_contract(model, inputs, ds):
    checks = dense.verify_inference_contract(model, inputs, ds)
    return dict(checks, sampling_used_only_in_training=True, sampling=model.sampling,
                uniform_fraction=model.uniform_fraction)
