"""Shared or independent component representations; all targets predict Q corrections."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

COMPONENT_LOSSES = ('split', 'equal_halves', 'raw_flow')
LOSSES = (*COMPONENT_LOSSES, 'sum_mse', 'sum_huber', 'plain_mse', 'plain_huber')


def make_head(weather, channels, widths=(96, 32)):
    first, second = widths
    head = nn.Sequential(nn.Linear(77 + 32 + 4 + 3 + weather, first), nn.SiLU(),
                         nn.Linear(first, second), nn.SiLU(), nn.Linear(second, channels))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class ResponseModel(nn.Module):
    def __init__(self, kind, architecture='shared', widths=(96, 32)):
        super().__init__()
        if kind not in LOSSES or architecture not in ('shared', 'separate_heads', 'dual_encoder'):
            raise ValueError((kind, architecture))
        self.kind, self.architecture = kind, architecture
        self.widths = tuple(widths)
        self.channels = 1 if kind.startswith('plain_') else 2
        if architecture != 'shared' and self.channels != 2:
            raise ValueError('Independent components require two outputs')
        if architecture == 'dual_encoder':
            self.encoders = nn.ModuleList([nn.LSTM(6, 32, batch_first=True) for _ in range(2)])
        else:
            self.encoder = nn.LSTM(6, 32, batch_first=True)
        if architecture == 'shared':
            # Registration and RNG order deliberately match the round-nine implementation.
            self.heads = nn.ModuleList([make_head(w, self.channels, widths) for w in (14, 26)])
        else:
            self.branches = nn.ModuleList([
                nn.ModuleList([make_head(w, 1, widths) for w in (14, 26)]) for _ in range(2)
            ])

    def forward(self, sequence, state, season, path1, path7, base_state):
        weather = (path1, path7)
        if self.architecture == 'dual_encoder':
            hidden = [encoder(sequence)[1][0][-1] for encoder in self.encoders]
        else:
            encoded = self.encoder(sequence)[1][0][-1]
            hidden = [encoded] * self.channels
        history = [torch.cat((h, state), dim=1) for h in hidden]
        if self.architecture == 'shared':
            return torch.stack([
                self.heads[j](torch.cat((history[0], season[:, j], base_state[:, j], weather[j]), dim=1))
                for j in (0, 1)
            ], dim=1)
        return torch.stack([
            torch.cat([
                self.branches[c][j](torch.cat((history[c], season[:, j], base_state[:, j], weather[j]), dim=1))
                for c in (0, 1)
            ], dim=-1) for j in (0, 1)
        ], dim=1)

    def specification(self):
        return dict(kind=self.kind, architecture=self.architecture, widths=list(self.widths))


def tensors(ds, sequence):
    return [torch.from_numpy(v) for v in (sequence, ds['state'], ds['season'], ds['path1'], ds['path7'], ds['base_state'])]


def training_targets(ds, kind):
    r = torch.tensor((ds['y'] - ds['base']) / ds['scale'], dtype=torch.float32)
    if kind == 'split':
        center = r.clamp(-1., 1.)
    elif kind == 'equal_halves':
        center = r / 2.
    elif kind == 'raw_flow':
        center = torch.tensor((np.minimum(ds['y'], ds['q90']) - np.minimum(ds['base'], ds['q90'])) / ds['scale'], dtype=torch.float32)
    else:
        return r
    return torch.stack((center, r - center), dim=-1)


def loss_elements(output, target, kind):
    if kind in COMPONENT_LOSSES:
        return ((output - target)**2).sum(dim=-1)
    if kind.endswith('huber'):
        return F.smooth_l1_loss(output.sum(dim=-1), target, beta=1., reduction='none')
    return (output.sum(dim=-1) - target)**2


def predict(model, inputs, ds, batch=256):
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(ds['base']), batch):
            value = model(*[x[start:start + batch] for x in inputs]).sum(dim=-1)
            output.append(value.numpy().astype(np.float64))
    prediction = np.maximum(ds['base'] + ds['scale'] * np.concatenate(output), 0.)
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite runoff prediction')
    return prediction


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, max_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (loss_elements(output, target[take], model.kind) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite gradient')
        clipped += int(norm > 1.)
        max_norm = max(max_norm, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total / len(target), clipped_batches=clipped, batches=batches, maximum_gradient_norm=max_norm)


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
            raise AssertionError('D+1 reads D+7-only inputs')
    small = {k: v[:128] for k, v in ds.items()}
    first = predict(model, sample, small)
    changed_ds = {**small, 'y': np.full_like(small['y'], 12345.), 'q90': np.full_like(small['q90'], -9.)}
    if not np.array_equal(first, predict(model, sample, changed_ds)):
        raise AssertionError('Prediction reads labels or target flow regimes')
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True)
