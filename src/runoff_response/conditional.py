"""Signed excess responses: occurrence times conditional magnitude, added to a center."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models import ResponseModel, loss_elements as ordinary_loss, make_head, training_targets as ordinary_targets

KINDS = ('conditional', 'product_split', 'product_mse', 'product_huber')


class ConditionalResponseModel(nn.Module):
    def __init__(self, kind, widths=(96, 32)):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind, self.widths = kind, tuple(widths)
        self.encoder = nn.LSTM(6, 32, batch_first=True)
        self.center_heads = nn.ModuleList([make_head(w, 1, widths) for w in (14, 26)])
        self.tail_heads = nn.ModuleList([make_head(w, 5, widths) for w in (14, 26)])
        with torch.no_grad():
            for head in self.tail_heads:
                head[-1].bias[:3] = torch.tensor([math.log(.95), math.log(.025), math.log(.025)])
                head[-1].bias[3:] = math.log(math.expm1(1.))

    def forward(self, sequence, state, season, path1, path7, base_state):
        hidden = self.encoder(sequence)[1][0][-1]
        history = torch.cat((hidden, state), dim=1)
        output = []
        for j, weather in enumerate((path1, path7)):
            x = torch.cat((history, season[:, j], base_state[:, j], weather), dim=1)
            output.append(torch.cat((self.center_heads[j](x), self.tail_heads[j](x)), dim=-1))
        return torch.stack(output, dim=1)

    def specification(self):
        return dict(family='conditional', kind=self.kind, widths=list(self.widths))


def decode(output):
    """Return center, probabilities (none,+,-), positive amplitudes, and signed expectation."""
    center = torch.tanh(output[..., 0])
    probability = torch.softmax(output[..., 1:4], dim=-1)
    magnitude = F.softplus(output[..., 4:6])
    tail = probability[..., 1] * magnitude[..., 0] - probability[..., 2] * magnitude[..., 1]
    return center, probability, magnitude, tail


def loss_elements(output, residual, kind):
    center, probability, magnitude, tail = decode(output)
    if kind == 'product_huber':
        return F.smooth_l1_loss(center + tail, residual, beta=1., reduction='none')
    if kind == 'product_mse':
        return (center + tail - residual).square()
    target_center = residual.clamp(-1., 1.)
    if kind == 'product_split':
        return (center-target_center).square() + (tail-(residual-target_center)).square()
    if kind != 'conditional':
        raise ValueError(kind)
    positive, negative = residual > 1., residual < -1.
    label = positive.long() + 2 * negative.long()
    log_probability = F.log_softmax(output[..., 1:4], dim=-1)
    occurrence = -log_probability.gather(-1, label[..., None]).squeeze(-1)
    amplitude = (positive * (magnitude[..., 0]-(residual-1.)).square()
                 + negative * (magnitude[..., 1]-(-residual-1.)).square())
    return (center-target_center).square() + occurrence + amplitude


def build_model(specification):
    spec = dict(specification)
    family = spec.pop('family', 'response')
    if family == 'conditional':
        return ConditionalResponseModel(**spec)
    if family == 'response':
        return ResponseModel(**spec)
    raise ValueError(family)


def model_specification(model):
    return {'family': 'conditional' if isinstance(model, ConditionalResponseModel) else 'response', **model.specification()}


def components(model, output):
    if isinstance(model, ConditionalResponseModel):
        center, _, _, tail = decode(output)
        return torch.stack((center, tail), dim=-1)
    return output


def training_targets(ds, model):
    if isinstance(model, ConditionalResponseModel):
        return torch.tensor((ds['y']-ds['base'])/ds['scale'], dtype=torch.float32)
    return ordinary_targets(ds, model.kind)


def model_loss(model, output, target):
    return loss_elements(output, target, model.kind) if isinstance(model, ConditionalResponseModel) else ordinary_loss(output, target, model.kind)


def predict(model, inputs, ds, batch=256):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds['base']), batch):
            raw = model(*[x[start:start+batch] for x in inputs])
            values.append(components(model, raw).sum(dim=-1).numpy().astype(np.float64))
    prediction = np.maximum(ds['base'] + ds['scale']*np.concatenate(values), 0.)
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite runoff prediction')
    return prediction


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (model_loss(model, output, target[take]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite gradient')
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=clipped, batches=batches, maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    sample = [x[:128].clone() for x in inputs]
    model.eval()
    with torch.inference_mode():
        before = model(*sample)
        changed = [x.clone() for x in sample]
        changed[2][:, 1] += 19.
        changed[4] *= -9.
        changed[5][:, 1] += 13.
        if not torch.equal(before[:, 0], model(*changed)[:, 0]):
            raise AssertionError('D+1 uses D+7-only input')
    small = {k: v[:128] for k, v in ds.items()}
    first = predict(model, sample, small)
    changed_ds = {**small, 'y': np.full_like(small['y'], 12345.), 'q90': np.full_like(small['q90'], -9.)}
    if not np.array_equal(first, predict(model, sample, changed_ds)):
        raise AssertionError('Inference depends on labels')
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True)
