"""Conditional forecast updates around an explicitly fitted basin-level pool.

Pool fitting, input construction, objective weighting and update shrinkage are
ordinary modeling choices. The experimental question concerns incremental
value from the mature-error candidate representation under matched controls.
"""
import itertools
import numpy as np
import torch
from torch import nn

from .feedback_risk import simplex_risk
from .innovation_adapter import memory_indices

KINDS = ('pool_gate', 'pool_joint', 'pool_factorized', 'pool_same',
         'pool_offset_context', 'pool_offset_memory', 'cmal_factorized',
         'pool_signed', 'pool_factorized_source')
STRENGTHS = (0., .1, .25, .5, .75, 1.)
PRIOR_FLOOR = 1e-4
RIDGES = (0., .001, .01, .1, 1., 10., 100.)


def configurations():
    return [dict(kind=k, learning_rate=lr, weight_decay=wd, epochs=96,
                 batch_size=512, hidden=64, name=f'{k}_lr{lr:g}_wd{wd:g}')
            for k, lr, wd in itertools.product(KINDS, (.001, .0003), (.0001, .01))]


def prior_configurations():
    result = [dict(toward='equal', strength=0., name='local')]
    result += [dict(toward=t, strength=s, name=f'{t}_{s:g}')
               for t, s in itertools.product(('equal', 'pooled', 'cmal'), (.1, .25, .5, 1.))]
    return result


def fit_prior(predictions, y, scale, site, mask, sites=44):
    """Fit offline parameters on mask only; these are not past online features."""
    s = np.asarray(site)[mask]
    e = (np.asarray(predictions)[mask]-np.asarray(y)[mask, None])/np.asarray(scale)[mask, None]
    count = np.bincount(s, minlength=sites)
    if np.any(count == 0):
        raise ValueError('Every basin needs fitting observations')
    g = np.zeros((sites, 4, 4), dtype=float)
    np.add.at(g, s, e[:, :, None]*e[:, None, :])
    g /= count[:, None, None]
    local = simplex_risk(g)
    pooled = simplex_risk(g.mean(axis=0, keepdims=True))[0]
    return dict(local=local, pooled=pooled, normalized_mse_matrices=g, count=count)


def shrink_prior(fitted, configuration):
    local = fitted['local']
    toward = configuration['toward']
    target = (np.full(4, .25) if toward == 'equal' else fitted['pooled'] if toward == 'pooled'
              else np.eye(4)[2] if toward == 'cmal' else None)
    if target is None or not 0 <= configuration['strength'] <= 1:
        raise ValueError('Unknown prior shrinkage')
    w = (1-configuration['strength'])*local+configuration['strength']*target
    return (1-PRIOR_FLOOR)*w+PRIOR_FLOOR/4


def pool_predictions(predictions, site, weights):
    return np.einsum('bi,bi->b', predictions, weights[site])


def extra_features(predictions, scale, site, weights):
    return np.column_stack((weights[site], pool_predictions(predictions, site, weights)/scale))


def objective_weights(y, anchor, scale, site, mask, mode='relative', sites=44):
    s = site[mask]
    count = np.bincount(s, minlength=sites)
    if np.any(count == 0):
        raise ValueError('Every basin needs fitting observations')
    error = ((anchor[mask]-y[mask])/scale[mask])**2
    risk = np.bincount(s, weights=error, minlength=sites)/count
    factor = np.ones(sites) if mode == 'source' else 1/np.maximum(risk, 1e-4)
    if mode not in ('source', 'relative'):
        raise ValueError('Unknown training objective')
    weights = len(s)/sites/count[s]*factor[s]
    weights /= weights.mean()
    return weights.astype(np.float32), dict(basin_risk=risk, basin_factor=factor, count=count)


def mix_update(anchor, proposal, strength):
    if not 0 <= strength <= 1:
        raise ValueError('Invalid update strength')
    if strength == 0:
        return np.asarray(anchor).copy()
    return np.maximum(np.asarray(anchor)+strength*(np.asarray(proposal)-anchor), 0.)


def memory_columns(target, kind):
    if kind == 'pool_offset_context':
        return np.array([], dtype=int)
    return memory_indices(target, kind == 'pool_same')


class PriorInnovation(nn.Module):
    def __init__(self, width, kind, rules=17, hidden=64):
        super().__init__()
        if kind not in KINDS or rules not in (9, 17):
            raise ValueError('Invalid model specification')
        self.kind, self.rules = kind, rules
        outputs = 1 if 'offset' in kind else 4 if kind == 'pool_gate' else 4*rules if kind == 'pool_joint' else 4+rules
        self.trunk = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Linear(hidden, outputs)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        rule = np.r_[.98, np.full(rules-1, .02/(rules-1))]
        self.register_buffer('rule_prior', torch.tensor(rule, dtype=torch.float32))
        self.register_buffer('cmal_prior', torch.tensor([.02/3, .02/3, .98, .02/3], dtype=torch.float32))

    def forward(self, x, candidates, prior, anchor, return_weights=False):
        z = self.head(self.trunk(x))
        if 'offset' in self.kind:
            q = anchor+z[:, 0]
            return (q, None) if return_weights else q
        p = self.cmal_prior[None].expand(len(x), -1) if self.kind == 'cmal_factorized' else prior
        if self.kind == 'pool_gate':
            weights = torch.softmax(torch.log(p)+z, dim=1)
            q = (weights*candidates[:, :, 0]).sum(dim=1)
        elif self.kind == 'pool_joint':
            base = torch.log(p[:, :, None]*self.rule_prior[None, None, :]).flatten(1)
            weights = torch.softmax(base+z, dim=1).reshape(-1, 4, self.rules)
            q = (weights*candidates).sum(dim=(1, 2))
        else:
            experts = torch.softmax(torch.log(p)+z[:, :4], dim=1)
            rules = torch.softmax(torch.log(self.rule_prior)[None]+z[:, 4:], dim=1)
            weights = experts[:, :, None]*rules[:, None, :]
            q = (weights*candidates).sum(dim=(1, 2))
        return (q, weights) if return_weights else q


def fit_affine(prediction, y, scale, site, mask, ridge, sites=44):
    """Ordinary per-basin affine deviation from the same fitted pool."""
    coef = np.empty((sites, 2))
    for b in range(sites):
        ix = mask & (site == b)
        x = np.column_stack((prediction[ix]/scale[ix], np.ones(ix.sum())))
        residual = (y[ix]-prediction[ix])/scale[ix]
        if ridge == 0:
            coef[b] = np.linalg.lstsq(x, residual, rcond=None)[0]
        else:
            coef[b] = np.linalg.solve(x.T@x/len(x)+ridge*np.eye(2), x.T@residual/len(x))
    return coef


def affine_proposal(prediction, scale, site, coefficient):
    return prediction+coefficient[site, 0]*prediction+coefficient[site, 1]*scale
