"""Dimension-general version of the existing fixed-size convex pool.

The objective, trace scaling, numerical ridge, support enumeration and tie
rule follow feedback_risk.simplex_risk and prior_innovation.fit_prior. Those
immutable historical implementations remain unchanged. This is an execution
generalization for declared pools, not a new forecasting method.
"""
import itertools
import numpy as np


def simplex_risk(matrix, prior=None, ridge=0.):
    """Solve batches of two- to eight-member quadratic simplex problems."""
    g = np.asarray(matrix, dtype=float)
    if g.ndim != 3 or g.shape[1] != g.shape[2] or not 2 <= g.shape[1] <= 8:
        raise ValueError('Expected a batch of two- to eight-model risk matrices')
    if not np.isfinite(g).all() or not np.isfinite(ridge) or ridge < 0:
        raise ValueError('Finite risks and a nonnegative finite ridge are required')
    n, k, _ = g.shape
    scale = np.maximum(np.trace(g, axis1=1, axis2=2) / k, 1e-12)
    g = (g + g.transpose(0, 2, 1)) / 2 / scale[:, None, None]
    g = g + (ridge + 1e-10) * np.eye(k)[None]
    if prior is None:
        prior = np.full((n, k), 1 / k)
    if prior.shape != (n, k):
        raise ValueError('Prior dimensions differ')
    b = ridge * prior
    best = np.full(n, np.inf)
    answer = np.zeros((n, k))
    for size in range(1, k + 1):
        for support in itertools.combinations(range(k), size):
            ix = np.array(support)
            block = g[:, ix][:, :, ix]
            rhs = np.stack((b[:, ix], np.ones((n, size))), axis=-1)
            solved = np.linalg.solve(block, rhs)
            v, u = solved[:, :, 0], solved[:, :, 1]
            candidate = v - ((v.sum(axis=1) - 1) / u.sum(axis=1))[:, None] * u
            valid = np.min(candidate, axis=1) >= -1e-9
            w = np.zeros((n, k))
            w[:, ix] = np.maximum(candidate, 0)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-30)
            risk = np.einsum('bi,bij,bj->b', w, g, w) - 2 * np.einsum('bi,bi->b', b, w)
            take = valid & (risk < best)
            answer[take] = w[take]
            best[take] = risk[take]
    if not np.isfinite(answer).all() or not np.allclose(answer.sum(axis=1), 1., atol=1e-10):
        raise FloatingPointError('Convex risk solve failed')
    return answer


def fit_prior(predictions, y, scale, site, mask, sites=44):
    """Use masked rows only; retain the original equal-basin risk objective."""
    p = np.asarray(predictions)
    if p.ndim != 2 or not 2 <= p.shape[1] <= 8:
        raise ValueError('Expected row by two- to eight-member predictions')
    s = np.asarray(site)[mask]
    e = (p[mask] - np.asarray(y)[mask, None]) / np.asarray(scale)[mask, None]
    count = np.bincount(s, minlength=sites)
    if np.any(count == 0):
        raise ValueError('Every basin needs fitting observations')
    k = p.shape[1]
    g = np.zeros((sites, k, k), dtype=float)
    np.add.at(g, s, e[:, :, None] * e[:, None, :])
    g /= count[:, None, None]
    local = simplex_risk(g)
    pooled = simplex_risk(g.mean(axis=0, keepdims=True))[0]
    return dict(local=local, pooled=pooled, normalized_mse_matrices=g, count=count)
