"""Ordinary histogram-boosting controls using the existing forecast information.

This module supplies features and point targets, not a new boosting algorithm.
It never uses evaluation labels to construct an input or an inference rule.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .context_data import expand_sequence

CHANNELS = ('q', 'p', 't', 'q_available', 'p_available', 't_available')
TARGETS = ('residual', 'direct', 'poisson')
REPRESENTATIONS = ('compact', 'full')


def features(ds, bank, target, representation, indices=None):
    if target not in (0, 1) or representation not in REPRESENTATIONS:
        raise ValueError('Unknown lead or representation')
    keys = ('context', 'issue', 'site_index', 'state', 'season', 'path1', 'path7',
            'base_state', 'base', 'scale')
    view = {k: ds[k] if indices is None else ds[k][indices] for k in keys}
    sequence = expand_sequence(view, bank)
    if sequence.shape[1:] != (128, 6):
        raise ValueError('These controls require the declared 128-day history')
    parts = [view['state'], view['season'][:, target],
             view['path1' if target == 0 else 'path7'], view['base_state'][:, target],
             (view['base'][:, target] / view['scale'][:, target])[:, None]]
    names = [f'state_{i}' for i in range(77)] + [f'season_{i}' for i in range(4)]
    names += [f'path_{i}' for i in range(parts[2].shape[1])]
    names += [f'base_state_{i}' for i in range(3)] + ['base_divided_by_training_scale']
    if representation == 'full':
        parts.append(sequence.reshape(len(sequence), -1))
        names += [f'history_lag{lag}_{channel}' for lag in range(127, -1, -1) for channel in CHANNELS]
    else:
        parts.append(sequence[:, -16:].reshape(len(sequence), -1))
        names += [f'history_lag{lag}_{channel}' for lag in range(15, -1, -1) for channel in CHANNELS]
        for stop, start in ((32, 16), (64, 32), (128, 64)):
            block = sequence[:, -stop:-start]
            parts += [block.mean(axis=1), block[:, :, :3].max(axis=1)]
            names += [f'history_lag{start}_{stop-1}_mean_{c}' for c in CHANNELS]
            names += [f'history_lag{start}_{stop-1}_max_{c}' for c in CHANNELS[:3]]
    # Allocate the final native input once; avoid a second float64 validation copy.
    result = np.empty((len(sequence), len(names)), dtype=np.float64)
    offset = 0
    for part in parts:
        result[:, offset:offset+part.shape[1]] = part
        offset += part.shape[1]
    if offset != len(names) or not np.isfinite(result).all():
        raise ValueError('Invalid forecast inputs')
    return result, names


def response(ds, target, objective):
    if objective not in TARGETS:
        raise ValueError(objective)
    y = ds['y'][:, target] / ds['scale'][:, target]
    if objective == 'residual':
        y = y - ds['base'][:, target] / ds['scale'][:, target]
    if not np.isfinite(y).all() or (objective == 'poisson' and (y.min() < 0 or y.sum() <= 0)):
        raise ValueError('Invalid response for the declared loss')
    return np.asarray(y, dtype=np.float64)


def decode(z, ds, target, objective, indices=None):
    scale = ds['scale'][:, target] if indices is None else ds['scale'][indices, target]
    base = ds['base'][:, target] if indices is None else ds['base'][indices, target]
    q = scale * z + (base if objective == 'residual' else 0)
    q = np.maximum(q, 0)
    if not np.isfinite(q).all():
        raise FloatingPointError('Nonfinite point forecast')
    return q


def build(objective, leaves, iterations=400):
    if objective not in TARGETS or leaves not in (15, 31):
        raise ValueError('Undeclared model')
    return HistGradientBoostingRegressor(
        loss='poisson' if objective == 'poisson' else 'squared_error',
        learning_rate=.05, max_iter=iterations, max_leaf_nodes=leaves,
        min_samples_leaf=40, l2_regularization=1., max_bins=127,
        max_features=1., early_stopping=False, random_state=20261028,
        categorical_features=None)


def predict_at(model, x, iteration):
    if not 1 <= iteration <= model.n_iter_:
        raise ValueError('Requested stage outside the fitted model')
    if iteration == model.n_iter_:
        return model.predict(x)
    for count, value in enumerate(model.staged_predict(x), 1):
        if count == iteration:
            return value
    raise RuntimeError('Missing requested prediction stage')


def score_one(ds, prediction, target):
    error = prediction - ds['y'][:, target]
    counts = np.bincount(ds['site_index'])
    sums = np.bincount(ds['site_index'], weights=error**2)
    keep = counts > 0
    return float(.5*np.log(np.maximum(sums[keep]/counts[keep], 1e-20)).mean())
