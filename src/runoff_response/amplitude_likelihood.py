"""Conditional amplitude and ordinary residual regression with beta-NLL.

Variance weighting with stopped gradients follows Seitzer et al., ICLR 2022,
https://openreview.net/forum?id=aPOpXlnV1T . It is not a new loss function.
The signed construction retains the existing observed-event supervision.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import conditional, dense, multiscale_history


def beta_gaussian_elements(mean, variance, target, beta):
    """Twice Gaussian beta-NLL; unit variance gives the original squared term.

    This value is a training surrogate, not a comparable evaluation score.
    At beta=1 only the mean-output derivative is the MSE derivative; the
    variance branch may still affect shared parameters and gradient clipping.
    """
    if not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError('beta must be between zero and one')
    if not bool(torch.isfinite(variance).all()) or bool((variance <= 0).any()):
        raise ValueError('Finite positive variances are required')
    return variance.detach().pow(beta) * ((mean - target).square() / variance + variance.log())


def signed_loss(output, residual, beta, variance_floor=1e-3):
    center, _, magnitude, _ = conditional.decode(output[..., :6])
    positive, negative = residual > 1., residual < -1.
    label = positive.long() + 2 * negative.long()
    occurrence = -F.log_softmax(output[..., 1:4], dim=-1).gather(-1, label[..., None]).squeeze(-1)
    target = torch.stack((residual - 1., -residual - 1.), dim=-1)
    variance = F.softplus(output[..., 6:8]) + variance_floor
    amplitude = (torch.stack((positive, negative), dim=-1)
                 * beta_gaussian_elements(magnitude, variance, target, beta)).sum(dim=-1)
    return (center - residual.clamp(-1., 1.)).square() + occurrence + amplitude


class VarianceOutputs:
    def __init__(self, *args, beta=.5, variance_floor=1e-3, **kwargs):
        if not math.isfinite(beta) or not 0 <= beta <= 1:
            raise ValueError('beta must be between zero and one')
        if not math.isfinite(variance_floor) or not 0 < variance_floor < 1:
            raise ValueError('variance_floor must be between zero and one')
        super().__init__(*args, **kwargs)
        self.beta, self.variance_floor = float(beta), float(variance_floor)
        self.component_parameterization = isinstance(self, conditional.ConditionalResponseModel)
        self.signed_amplitudes = self.component_parameterization and self.kind == 'conditional'
        if self.component_parameterization and self.kind not in ('conditional', 'product_mse'):
            raise ValueError('Expected signed supervision or its total-output control')
        if not self.component_parameterization and self.kind != 'plain_mse':
            raise ValueError('Expected an ordinary single residual mean')
        with torch.random.fork_rng(devices=[]):
            self.variance_heads = nn.ModuleList([
                nn.Linear(self.widths[-1], 2 if self.signed_amplitudes else 1) for _ in range(2)])
            for head in self.variance_heads:
                nn.init.zeros_(head.weight)
                nn.init.constant_(head.bias, math.log(math.expm1(1. - self.variance_floor)))

    def forward(self, sequence, state, season, path1, path7, base_state):
        encoded = self.encoder.embedding(sequence)
        multiscale = isinstance(self, multiscale_history.MultiscaleInputs)
        common = self.fusion_layer(encoded.flatten(1)) if multiscale else encoded
        values = []
        for j, weather in enumerate((path1, path7)):
            hidden = self.history_for_lead(encoded, state, season[:, j], weather, base_state[:, j], j, common)[0] if multiscale else common
            x = torch.cat((hidden, state, season[:, j], base_state[:, j], weather), dim=1)
            if self.component_parameterization:
                z = self.tail_heads[j][:-1](x)
                raw = torch.cat((self.center_heads[j](x), self.tail_heads[j][-1](z)), dim=-1)
            else:
                z = self.heads[j][:-1](x)
                raw = self.heads[j][-1](z)
            values.append(torch.cat((raw, self.variance_heads[j](z)), dim=-1))
        return torch.stack(values, dim=1)

    def specification(self):
        result = super().specification()
        result.update(family='amplitude_likelihood', beta=self.beta, variance_floor=self.variance_floor,
                      target_structure='signed' if self.signed_amplitudes else
                          'product' if self.component_parameterization else 'ordinary')
        return result


class SignedDense(VarianceOutputs, dense.DenseConditional):
    pass


class OrdinaryDense(VarianceOutputs, dense.DenseResponse):
    pass


class SignedMultiscale(VarianceOutputs, multiscale_history.MultiscaleConditional):
    pass


class OrdinaryMultiscale(VarianceOutputs, multiscale_history.MultiscaleResponse):
    pass


def build_model(specification):
    spec = dict(specification)
    if spec.pop('family', None) != 'amplitude_likelihood':
        raise ValueError('Expected amplitude_likelihood family')
    structure = spec.pop('target_structure')
    backbone = spec.pop('backbone', 'dense_history')
    if spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('Only the declared forecast information is supported')
    classes = {('signed', 'dense_history'): SignedDense, ('ordinary', 'dense_history'): OrdinaryDense,
               ('signed', 'multiscale_history'): SignedMultiscale, ('ordinary', 'multiscale_history'): OrdinaryMultiscale,
               ('product', 'dense_history'): SignedDense, ('product', 'multiscale_history'): SignedMultiscale}
    if (structure, backbone) not in classes:
        raise ValueError((structure, backbone))
    if spec.get('kind') != {'signed': 'conditional', 'product': 'product_mse', 'ordinary': 'plain_mse'}[structure]:
        raise ValueError('Target structure and original point parameterization differ')
    return classes[structure, backbone](**spec)


def point_residual(model, output):
    if model.component_parameterization:
        center, _, _, tail = conditional.decode(output[..., :6])
        return center + tail
    return output[..., 0]


def loss_elements(model, output, target):
    if model.signed_amplitudes:
        return signed_loss(output, target, model.beta, model.variance_floor)
    variance = F.softplus(output[..., 6 if model.component_parameterization else 1]) + model.variance_floor
    return beta_gaussian_elements(point_residual(model, output), variance, target, model.beta)


def predict(model, inputs, ds, batch=256):
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(ds['base']), batch):
            raw = model(*[x[start:start + batch] for x in inputs])
            parts.append(point_residual(model, raw).numpy().astype(np.float64))
    result = np.maximum(ds['base'] + ds['scale'] * np.concatenate(parts), 0.)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite heteroscedastic point forecast')
    return result


def training_targets(ds, model):
    return torch.tensor((ds['y'] - ds['base']) / ds['scale'], dtype=torch.float32)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (loss_elements(model, output, target[take]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite amplitude likelihood loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite amplitude likelihood gradient')
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total / len(target), clipped_batches=clipped, batches=batches, maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    model.eval()
    small = [x[:128].clone() for x in inputs]
    with torch.inference_mode():
        before = model(*small)
        altered = [x.clone() for x in small]
        altered[2][:, 1] += 19.
        altered[4] *= -9.
        altered[5][:, 1] += 13.
        if not torch.equal(before[:, 0], model(*altered)[:, 0]):
            raise AssertionError('D+1 reads D+7-only inputs')
    sample = {k: v[:128] for k, v in ds.items()}
    pred = predict(model, small, sample)
    without_targets = {k: v for k, v in sample.items() if k not in ('y', 'q90')}
    np.testing.assert_array_equal(pred, predict(model, small, without_targets))
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True,
                target_structure='signed' if model.signed_amplitudes else
                    'product' if model.component_parameterization else 'ordinary', beta=model.beta)
