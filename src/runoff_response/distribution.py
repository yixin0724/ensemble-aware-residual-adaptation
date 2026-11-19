"""Ordinary mixture-density controls for the mean residual above a fixed base.

These are task-adapted GMM/CMAL controls, not the authors' training program.
Gaussian sigma is a standard deviation. Asymmetric Laplace location is not
its mean. Likelihood arithmetic is float64; model parameters stay float32.
"""
import math
import numbers

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import initialization
from .contextual import ContextInputs
from .initialization import InitialForgetBias
from .models import make_head


class DensityResponse(nn.Module):
    def __init__(self, density='gmm', components=10, widths=(192, 32),
                 target_noise=0., epsilon=1e-5):
        super().__init__()
        if density not in ('gmm', 'cmal'):
            raise ValueError(density)
        if isinstance(components, bool) or not isinstance(components, int) or components < 1:
            raise ValueError('components must be a positive integer')
        if (isinstance(target_noise, bool) or not isinstance(target_noise, numbers.Real)
                or not math.isfinite(target_noise) or target_noise < 0):
            raise ValueError('target_noise must be finite and nonnegative')
        if not math.isfinite(epsilon) or not 0 < epsilon < .25:
            raise ValueError('epsilon must be in (0, .25)')
        self.density, self.components = density, components
        self.widths, self.target_noise = tuple(widths), float(target_noise)
        self.epsilon = float(epsilon)
        self.encoder = nn.LSTM(6, 32, batch_first=True)
        self.channels = components * (3 if density == 'gmm' else 4)
        self.heads = nn.ModuleList([make_head(w, self.channels, self.widths) for w in (14, 26)])
        scales = torch.logspace(math.log10(.25), math.log10(4.), components, dtype=torch.float64)
        # Zero output weights/locations and uniform weights make initial point Q exactly B.
        initial_scale = torch.log(scales-self.epsilon) if density == 'gmm' else torch.log(torch.expm1(2*(scales-self.epsilon)))/2
        with torch.no_grad():
            for head in self.heads:
                head[-1].bias[components:2*components].copy_(initial_scale)

    def forward(self, sequence, state, season, path1, path7, base_state):
        hidden = self.encoder(sequence)[1][0][-1]
        history = torch.cat((hidden, state), dim=1)
        return torch.stack([
            self.heads[j](torch.cat((history, season[:, j], base_state[:, j], weather), dim=1))
            for j, weather in enumerate((path1, path7))
        ], dim=1)

    def specification(self):
        return dict(family='distribution', density=self.density, components=self.components,
                    widths=list(self.widths), target_noise=self.target_noise, epsilon=self.epsilon)


class DistributionResponse(InitialForgetBias, ContextInputs, DensityResponse):
    pass


def build_model(specification):
    spec = dict(specification)
    if spec.get('family', 'response') != 'distribution':
        return initialization.build_model(spec)
    spec.pop('family')
    if spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('Distribution controls require the declared forecast condition')
    return DistributionResponse(**spec)


def distribution_parameters(output, density, components, epsilon=1e-5):
    """Return normalized weights and density parameters in float64.

    Do not clip learned logits or silently replace a nonfinite distribution.
    The caller must stop and investigate if numerical limits are exceeded.
    """
    fields = 3 if density == 'gmm' else 4 if density == 'cmal' else 0
    if not fields or output.shape[-1] != components*fields:
        raise ValueError('Density output shape does not match its specification')
    if not bool(torch.isfinite(output).all()):
        raise FloatingPointError('Nonfinite mixture logits')
    parts = output.double().split(components, dim=-1)
    location = parts[0]
    log_probability = F.log_softmax(parts[-1], dim=-1)
    probability = log_probability.exp()
    scale = torch.exp(parts[1])+epsilon if density == 'gmm' else F.softplus(parts[1], beta=2)+epsilon
    if not bool(torch.isfinite(scale).all()):
        raise FloatingPointError('Nonfinite mixture scale')
    values = dict(location=location, scale=scale, probability=probability, log_probability=log_probability)
    if density == 'cmal':
        values['tau'] = epsilon+(1-2*epsilon)*torch.sigmoid(parts[2])
    return values


def mixture_mean(output, density, components, epsilon=1e-5):
    p = distribution_parameters(output, density, components, epsilon)
    means = p['location']
    if density == 'cmal':
        tau = p['tau']
        means = means+p['scale']*(1-2*tau)/(tau*(1-tau))
    return (p['probability']*means).sum(dim=-1)


def loss_elements(output, residual, density, components, epsilon=1e-5):
    p = distribution_parameters(output, density, components, epsilon)
    error = residual.double().unsqueeze(-1)-p['location']
    if density == 'gmm':
        log_density = -.5*math.log(2*math.pi)-torch.log(p['scale'])-.5*(error/p['scale']).square()
    else:
        tau = p['tau']
        rho = torch.where(error >= 0, tau*error, (tau-1)*error)
        log_density = torch.log(tau)+torch.log1p(-tau)-torch.log(p['scale'])-rho/p['scale']
    score = -torch.logsumexp(p['log_probability']+log_density, dim=-1)
    return score.to(output.dtype)


def training_targets(ds, model):
    if not isinstance(model, DensityResponse):
        return initialization.training_targets(ds, model)
    return torch.tensor(np.stack(((ds['y']-ds['base'])/ds['scale'], ds['y']/ds['scale']), axis=-1), dtype=torch.float32)


def noisy_target(target, relative_noise):
    residual = target[..., 0]
    if relative_noise:
        residual = residual+relative_noise*target[..., 1]*torch.randn_like(residual)
    return residual


def predict(model, inputs, ds, batch=256):
    if not isinstance(model, DensityResponse):
        return initialization.predict(model, inputs, ds, batch)
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds['base']), batch):
            raw = model(*[x[start:start+batch] for x in inputs])
            values.append(mixture_mean(raw, model.density, model.components, model.epsilon).numpy())
    result = np.maximum(ds['base']+ds['scale']*np.concatenate(values), 0.)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite density-mean runoff prediction')
    return result


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, DensityResponse):
        return initialization.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        residual = noisy_target(target[take], model.target_noise)
        loss = (loss_elements(output, residual, model.density, model.components, model.epsilon)*weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite mixture negative log likelihood')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite mixture gradient')
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach())*len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=clipped, batches=batches, maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    if not isinstance(model, DensityResponse):
        return initialization.verify_inference_contract(model, inputs, ds)
    sample = [x[:128].clone() for x in inputs]
    model.eval()
    with torch.inference_mode():
        before = model(*sample)
        changed = [x.clone() for x in sample]
        changed[2][:, 1] += 19.
        changed[4] *= -9.
        changed[5][:, 1] += 13.
        if not torch.equal(before[:, 0], model(*changed)[:, 0]):
            raise AssertionError('D+1 density reads D+7-only inputs')
    small = {k: v[:128] for k, v in ds.items()}
    first = predict(model, sample, small)
    without_targets = {k: v for k, v in small.items() if k not in ('y', 'q90')}
    if not np.array_equal(first, predict(model, sample, without_targets)):
        raise AssertionError('Density inference reads target labels')
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True,
                context_length=model.context_length, initial_forget_bias=model.initial_forget_bias,
                density=model.density, components=model.components)
