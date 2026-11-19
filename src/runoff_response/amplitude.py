"""Mean-consistent positive event-amplitude scores with unchanged point decoding.

Patton b=1 is a Bregman score, not a Poisson distribution assumption. Scores
are evaluated in float64; logits, parameters, and point inference stay float32.
For z < -36, log(softplus(z)) uses its z limit (error < 1.2e-16). This avoids
underflow without placing an explicit lower bound on predicted amplitudes.
"""
import numpy as np
import torch
from torch.nn import functional as F

from . import conditional, history
from .conditional import predict, training_targets
from .history import HistoricalInputs, verify_inference_contract


class AmplitudeResponse(conditional.ConditionalResponseModel):
    def __init__(self, score='patton1', widths=(96, 32)):
        if score not in ('mse', 'patton1'):
            raise ValueError(score)
        super().__init__('conditional', widths)
        self.amplitude_score = score

    def specification(self):
        return dict(family='amplitude', score=self.amplitude_score, widths=list(self.widths))


class HistoricalAmplitude(HistoricalInputs, AmplitudeResponse):
    pass


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') != 'amplitude':
        return history.build_model(spec)
    spec.pop('family')
    information = spec.pop('information', 'forecast')
    if information not in ('forecast', 'history'):
        raise ValueError(information)
    return (HistoricalAmplitude if information == 'history' else AmplitudeResponse)(**spec)


def log_softplus(value):
    """Stable float64 log link; the inactive branch never evaluates log(0)."""
    value = value.to(torch.float64)
    regular = torch.log(F.softplus(value.clamp_min(-36.)))
    return torch.where(value < -36., value, regular)


def positive_deviance(logits, target, active):
    """2*[a log(a/mu)-a+mu] only on events; inactive arguments are safe first.

    Roundoff can produce values within double precision of zero. We do not
    clamp scores or gradients. The score is cast back to the model dtype after
    stable evaluation; no log is taken of a non-event zero target.
    """
    safe_target = torch.where(active, target, torch.ones_like(target)).to(torch.float64)
    safe_logits = torch.where(active, logits, torch.zeros_like(logits)).to(torch.float64)
    magnitude = F.softplus(safe_logits)
    score = 2 * (safe_target * (torch.log(safe_target)-log_softplus(safe_logits))
                 - safe_target + magnitude)
    return torch.where(active, score, torch.zeros_like(score)).to(logits.dtype)


def loss_elements(output, residual, score):
    if score == 'mse':
        # Exact reference path, including its float32 operation order.
        return conditional.loss_elements(output, residual, 'conditional')
    if score != 'patton1':
        raise ValueError(score)
    positive, negative = residual > 1., residual < -1.
    label = positive.long() + 2*negative.long()
    log_probability = F.log_softmax(output[..., 1:4], dim=-1)
    occurrence = -log_probability.gather(-1, label[..., None]).squeeze(-1)
    active = torch.stack((positive, negative), dim=-1)
    target = torch.stack((residual-1., -residual-1.), dim=-1)
    amplitude = positive_deviance(output[..., 4:6], target, active).sum(dim=-1)
    center = (torch.tanh(output[..., 0])-residual.clamp(-1., 1.)).square()
    return center + occurrence + amplitude


def model_loss(model, output, target):
    if isinstance(model, AmplitudeResponse):
        return loss_elements(output, target, model.amplitude_score)
    return conditional.model_loss(model, output, target)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    """Keep the frozen engine's order, weights, clipping, and resource checks."""
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (model_loss(model, output, target[take])*weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite gradient')
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach())*len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum_norm)
