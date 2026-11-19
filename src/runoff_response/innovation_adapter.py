"""Contextual transport of mature forecast errors, with ordinary matched controls."""
import numpy as np
import torch
from torch import nn

from .error_memory import feature_names, MEMBERS, LEADS, HALF_LIVES

KINDS = ('offset_context', 'offset_memory', 'gate_base', 'gate_joint', 'gate_factorized', 'gate_same')


def context_features(ds, predictions, target):
    if target not in (0, 1):
        raise ValueError('Unknown target')
    # Do not attach the other current head: its weather prefix may be longer.
    x = np.column_stack((ds['state'], ds['season'][:, target], ds['path1' if target==0 else 'path7'],
                         ds['base_state'][:, target], ds['base'][:, target]/ds['scale'][:, target],
                         predictions[:, target]/ds['scale'][:, target, None]))
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite current context')
    return x


def memory_indices(target, same_only=False):
    names = feature_names()
    if not same_only:
        return np.arange(len(names))
    head = f'h{LEADS[target]}'
    return np.array([i for i, name in enumerate(names) if head in name.split('_')])


def candidate_bank(predictions, scale, memory, target, same_only=False):
    """Return normalized nonnegative candidates, with no target values involved."""
    names = feature_names()
    horizons = (target,) if same_only else (target, 1-target)
    kernels = [np.zeros((len(memory), 4))]
    labels = ['none']
    for j in horizons:
        for statistic in ('latest', *[f'mean_t{t}' for t in HALF_LIVES]):
            cols = [names.index(f'{statistic}_h{LEADS[j]}_{m}') for m in MEMBERS]
            e = memory[:, cols]
            for sign, label in ((1., 'subtract'), (-1., 'add')):
                kernels.append(sign*e)
                labels.append(f'{label}_{statistic}_h{LEADS[j]}')
    errors = np.stack(kernels, axis=2)
    current = predictions[:, target]/scale[:, target, None]
    return np.maximum(current[:, :, None]-errors, 0.), labels


def input_features(context, memory, target, kind):
    if kind not in KINDS:
        raise ValueError(kind)
    if kind == 'offset_context':
        return context
    return np.column_stack((context, memory[:, memory_indices(target, kind=='gate_same')]))


def fit_scaler(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.
    return dict(mean=mean, std=std)


def apply_scaler(x, scaler):
    values = ((x-scaler['mean'])/scaler['std']).astype(np.float32)
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite normalized input')
    return values


def split_masks(issue, target_date):
    issue = np.asarray(issue, dtype='datetime64[D]')
    target_date = np.asarray(target_date, dtype='datetime64[D]')
    if not np.array_equal(target_date, issue[:, None]+np.array([1, 7]).astype('timedelta64[D]')):
        raise ValueError('Targets differ from the declared lead dates')
    mature = target_date.max(axis=1)+np.timedelta64(2, 'D')
    train = (issue >= np.datetime64('2005-01-02')) & (mature <= np.datetime64('2008-01-02'))
    selection = (issue >= np.datetime64('2008-01-02')) & (mature <= np.datetime64('2009-01-02'))
    later = (issue >= np.datetime64('2009-01-02')) & (target_date.max(axis=1) <= np.datetime64('2014-12-31'))
    if np.any(train & selection) or np.any(selection & later) or np.any(train & later):
        raise AssertionError('Overlapping roles')
    return dict(train=train, selection=selection, refit=train | selection, later=later)


def probabilities(rules):
    expert = np.full(4, .02/3)
    expert[2] = .98
    rule = np.ones(1) if rules==1 else np.r_[.98, np.full(rules-1, .02/(rules-1))]
    return expert, rule


class InnovationAdapter(nn.Module):
    def __init__(self, width, kind, rules=17, hidden=64):
        super().__init__()
        if kind not in KINDS or rules not in (9, 17):
            raise ValueError('Invalid adapter specification')
        self.kind, self.rules = kind, rules
        self.trunk = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        outputs = 1 if kind.startswith('offset') else (4 if kind=='gate_base' else
                  4*rules if kind=='gate_joint' else 4+rules)
        self.head = nn.Linear(hidden, outputs)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        expert, rule = probabilities(rules)
        if not kind.startswith('offset'):
            if kind=='gate_base':
                bias = np.log(expert)
            elif kind=='gate_joint':
                bias = np.log(expert[:, None]*rule[None]).reshape(-1)
            else:
                bias = np.r_[np.log(expert), np.log(rule)]
            with torch.no_grad():
                self.head.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))

    def forward(self, x, candidates, return_weights=False):
        z = self.head(self.trunk(x))
        if self.kind.startswith('offset'):
            out = candidates[:, 2, 0]+z[:, 0]
            return (out, None) if return_weights else out
        if self.kind=='gate_base':
            weights = torch.softmax(z, dim=1)
            out = (weights*candidates[:, :, 0]).sum(dim=1)
        elif self.kind=='gate_joint':
            weights = torch.softmax(z, dim=1).reshape(-1, 4, self.rules)
            out = (weights*candidates).sum(dim=(1, 2))
        else:
            expert = torch.softmax(z[:, :4], dim=1)
            rule = torch.softmax(z[:, 4:], dim=1)
            weights = expert[:, :, None]*rule[:, None, :]
            out = (weights*candidates).sum(dim=(1, 2))
        return (out, weights) if return_weights else out


def optimizer(model, learning_rate, weight_decay):
    matrices = [p for p in model.parameters() if p.ndim > 1]
    biases = [p for p in model.parameters() if p.ndim == 1]
    return torch.optim.AdamW([dict(params=matrices, weight_decay=weight_decay),
                              dict(params=biases, weight_decay=0.)], lr=learning_rate)
