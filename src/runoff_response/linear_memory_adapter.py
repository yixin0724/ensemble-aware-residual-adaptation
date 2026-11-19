"""Ordinary ridge error correction and forecast-state interactions."""
import numpy as np

KINDS = ('ridge_context', 'ridge_memory', 'ridge_interaction')
ALPHAS = (.0001, .001, .01, .1, 1., 10.)
STRENGTHS = (0., .1, .25, .5, 1.)


def design(context, memory, kind):
    """Inputs have already been standardized using the original fitting dates."""
    context = np.asarray(context)
    memory = np.asarray(memory)
    if context.ndim != 2 or context.shape[1] < 4 or memory.shape != (len(context), 66) or kind not in KINDS:
        raise ValueError('Invalid context, memory or family')
    if kind == 'ridge_context':
        out = context.copy()
    else:
        parts = [context, memory]
        if kind == 'ridge_interaction':
            # The final four context columns are current same-lead expert forecasts.
            parts.append((memory[:, :32, None]*context[:, None, -4:]).reshape(len(context), -1))
        out = np.column_stack(parts)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite design')
    return out.astype(np.float32)


def basin_weights(site, basins):
    site = np.asarray(site)
    count = np.bincount(site, minlength=basins)
    if len(count) != basins or np.any(count == 0):
        raise ValueError('Missing fitting basin')
    return len(site)/(basins*count[site])


def ridge_solutions(x, target, weight, alphas=ALPHAS):
    """Minimize weighted mean squared error + alpha*||coefficient||^2.

    The intercept is free. One symmetric eigendecomposition is reused for
    multiple positive regularizers, each giving its own fitted solution.
    """
    x = np.asarray(x, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    if x.ndim != 2 or target.shape != (len(x),) or weight.shape != target.shape:
        raise ValueError('Invalid regression dimensions')
    if not np.isfinite(x).all() or not np.isfinite(target).all() or np.any(weight <= 0):
        raise ValueError('Invalid regression values')
    if not np.isfinite(weight).all() or any(not np.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError('Regularizers and weights must be finite and positive')
    w = weight/weight.sum()
    mx, my = w@x, float(w@target)
    centered = x-mx
    gram = (centered.T*w)@centered
    rhs = centered.T@(w*(target-my))
    values, vectors = np.linalg.eigh((gram+gram.T)*.5)
    values = np.maximum(values, 0.)
    projected = vectors.T@rhs
    rows = []
    for alpha in alphas:
        coef = vectors@(projected/(values+alpha))
        rows.append(dict(alpha=float(alpha),coefficient=coef,intercept=float(my-mx@coef)))
    return rows


def corrected(anchor, scale, x, model, strength):
    if strength == 0:
        return np.asarray(anchor, dtype=np.float64).copy()
    residual = np.asarray(x)@model['coefficient']+model['intercept']
    return np.maximum(0., anchor+strength*scale*residual)
