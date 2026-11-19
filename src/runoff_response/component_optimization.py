"""PCGrad adaptation to shared C components, with direction/norm controls.

PCGrad is due to Yu et al., NeurIPS 2020, Algorithm 1. This module does
not change C's prediction model or claim a new gradient-projection algorithm.
"""
import numpy as np
import torch
from torch.nn import functional as F
from . import conditional, contribution, dense
from .contribution import predict, training_targets


class ComponentOptimization(dense.DenseConditional):
    def __init__(self, gradient_mode='pcgrad', kind='conditional', **kwargs):
        if kind != 'conditional' or gradient_mode not in ('original', 'pcgrad', 'direction', 'norm'):
            raise ValueError('Use C with a declared gradient mode')
        super().__init__(kind=kind, **kwargs)
        self.gradient_mode = gradient_mode
        # Does not consume the batch-order generator or torch/dropout randomness.
        self.projection_rng = np.random.default_rng(torch.initial_seed() ^ 2026103802)

    def specification(self):
        return dict(super().specification(), family='component_optimization', gradient_mode=self.gradient_mode)


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') != 'component_optimization':
        return contribution.build_model(spec)
    spec.pop('family')
    if spec.pop('backbone', 'dense_history') != 'dense_history' or spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('The declared dense forecast condition is required')
    return ComponentOptimization(**spec)


def component_elements(output, residual):
    center, _, amplitude, _ = conditional.decode(output)
    positive, negative = residual > 1., residual < -1.
    label = positive.long() + 2 * negative.long()
    event = -F.log_softmax(output[..., 1:4], -1).gather(-1, label[..., None]).squeeze(-1)
    magnitude = (positive * (amplitude[..., 0] - (residual - 1.)).square()
                 + negative * (amplitude[..., 1] - (-residual - 1.)).square())
    return (center - residual.clamp(-1., 1.)).square(), event, magnitude


def project_vectors(vectors, rng):
    """Project mutable copies against the other ORIGINAL task gradients."""
    original = torch.stack(vectors)
    projected = original.clone()
    norm2 = original.square().sum(-1)
    projections = 0
    for i in range(len(vectors)):
        others = rng.permutation([j for j in range(len(vectors)) if j != i])
        for j in others:
            dot = projected[i] @ original[j]
            if bool(dot < 0) and bool(norm2[j] > 0):
                projected[i] -= dot / norm2[j] * original[j]
                projections += 1
    return projected.sum(0), projections


def controlled_vector(original, projected, mode):
    if mode == 'pcgrad':
        return projected, False
    before, after = original.norm(), projected.norm()
    if bool(before == 0) or bool(after == 0):
        return original, True
    if mode == 'direction':
        return projected * (before / after), False
    if mode == 'norm':
        return original * (after / before), False
    raise ValueError(mode)


def shared_blocks(model):
    named = list(model.named_parameters())
    encoder = [p for n, p in named if n.startswith('encoder.')]
    blocks = [('encoder', encoder, (0, 1, 2))]
    for lead, head in enumerate(model.tail_heads):
        private = {id(p) for p in head[-1].parameters()}
        parameters = [p for p in head.parameters() if id(p) not in private]
        blocks.append((f'tail_hidden_{lead}', parameters, (1, 2)))
    return blocks


def backward_and_adjust(model, parts, total):
    if model.gradient_mode == 'original':
        total.backward()
        return dict(projected_blocks=0, projections=0, zero_norm_controls=0)
    blocks = shared_blocks(model)
    parameters = [p for _, ps, _ in blocks for p in ps]
    if len({id(p) for p in parameters}) != len(parameters):
        raise ValueError('Projection blocks overlap')
    gradients = [torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True) for loss in parts]
    # Preserve the exact ordinary gradient on every private parameter and every
    # unmodified shared block, rather than reconstructing them by adding tasks.
    total.backward()
    offset = 0
    stats = dict(projected_blocks=0, projections=0, zero_norm_controls=0)
    for _, ps, tasks in blocks:
        vectors = [torch.cat([(torch.zeros_like(p) if gradients[t][offset + j] is None
                               else gradients[t][offset + j]).reshape(-1)
                              for j, p in enumerate(ps)]) for t in tasks]
        projected, count = project_vectors(vectors, model.projection_rng)
        if count:
            original = torch.cat([p.grad.reshape(-1) for p in ps])
            result, zero = controlled_vector(original, projected, model.gradient_mode)
            if not bool(torch.isfinite(result).all()):
                raise FloatingPointError('Nonfinite projected gradient')
            cursor = 0
            for p in ps:
                p.grad.copy_(result[cursor:cursor + p.numel()].reshape_as(p))
                cursor += p.numel()
            stats['projected_blocks'] += 1
            stats['projections'] += count
            stats['zero_norm_controls'] += int(zero)
        offset += len(ps)
    return stats


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, ComponentOptimization) or model.gradient_mode == 'original':
        return contribution.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total_value, clipped, batches, maximum_norm = 0., 0, 0, 0.
    stats = dict(projected_blocks=0, projections=0, zero_norm_controls=0)
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        optimizer.zero_grad(set_to_none=True)
        raw = model(*[x[take] for x in inputs])
        residual, w = target[take], weight[take, None]
        parts = [(part * w).mean() for part in component_elements(raw, residual)]
        loss = (conditional.loss_elements(raw, residual, 'conditional') * w).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite C loss')
        detail = backward_and_adjust(model, parts, loss)
        for key in stats:
            stats[key] += detail[key]
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite adjusted gradient norm')
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total_value += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total_value / len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum_norm, **stats)


def verify_inference_contract(model, inputs, ds):
    result = contribution.verify_inference_contract(model, inputs, ds)
    if isinstance(model, ComponentOptimization):
        result.update(gradient_mode=model.gradient_mode, deployment_is_original_C=True,
                      projection_randomness_used_during_inference=False)
    return result
