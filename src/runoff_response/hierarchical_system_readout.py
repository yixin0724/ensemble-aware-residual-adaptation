"""Exact quadratic complete-residual reads with declared pooling and scales."""
import time
import numpy as np

from .system_response import groups

MODES = ("global", "local_common", "partial")


def prepare(features, ds, anchor, lead_index, fit_mask):
    started = time.monotonic()
    rows = groups(ds["site_index"], fit_mask)
    if any(len(ix) < 20 for ix in rows):
        raise ValueError("Every fitted basin needs mature support")
    means = np.stack([np.asarray(features[ix], np.float64).mean(axis=0) for ix in rows])
    mean = means.mean(axis=0)
    variance = np.mean([np.mean((np.asarray(features[ix], np.float64)-mean)**2, axis=0) for ix in rows], axis=0)
    std = np.sqrt(variance)
    active = std > 1e-6
    std = np.where(active, std, 1.0)
    grams, rhs, target_square = [], [], []
    for ix in rows:
        x = np.column_stack((np.ones(len(ix)), (features[ix]-mean)/std*active))
        y = (ds["y"][ix, lead_index]-anchor[ix]) / ds["scale"][ix, lead_index]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Only finite predictors and mature labels can fit the shared readout")
        grams.append(x.T @ x / len(ix))
        rhs.append(x.T @ y / len(ix))
        target_square.append(float(y @ y / len(ix)))
    grams, rhs = np.stack(grams), np.stack(rhs)
    eigenvalues, vectors = np.linalg.eigh((grams+grams.transpose(0, 2, 1))*0.5)
    if eigenvalues.min() < -1e-8:
        raise ArithmeticError("A design Gram matrix is not positive semidefinite")
    return dict(mean=mean, std=std, active=active, gram=grams, rhs=rhs,
        target_square=np.asarray(target_square), eigenvalues=np.maximum(eigenvalues, 0.0), vectors=vectors,
        basin_rows=np.asarray([len(ix) for ix in rows]), seconds=time.monotonic()-started)


def inverse_apply(prepared, rhs, penalty):
    v, e = prepared["vectors"], prepared["eigenvalues"]
    transformed = np.einsum("bdk,bd->bk", v, rhs)
    return np.einsum("bdk,bk->bd", v, transformed/(e+penalty))


def solve(prepared, mode, alpha):
    if mode not in MODES or alpha <= 0:
        raise ValueError("Declared pooling and positive ridge coefficient required")
    started = time.monotonic()
    gram, rhs = prepared["gram"], prepared["rhs"]
    b, width = rhs.shape
    identity = np.eye(width)
    shared = np.zeros(width)
    if mode == "global":
        shared = np.linalg.solve(gram.mean(axis=0)+alpha*identity, rhs.mean(axis=0))
        beta = np.broadcast_to(shared, rhs.shape).copy()
        equations = (gram.mean(axis=0)+alpha*identity) @ shared-rhs.mean(axis=0)
        penalty = alpha*float(shared @ shared)
    elif mode == "local_common":
        beta = inverse_apply(prepared, rhs, alpha)
        equations = np.einsum("bde,be->bd", gram, beta)+alpha*beta-rhs
        penalty = alpha*float(np.mean(np.sum(beta*beta, axis=1)))
    else:
        local_penalty = 10*alpha
        v, e = prepared["vectors"], prepared["eigenvalues"]
        # This expression avoids subtracting two large, almost equal matrices.
        weights = local_penalty*e/(e+local_penalty)
        schur = np.matmul(v*weights[:, None, :], v.transpose(0, 2, 1)).mean(axis=0)+alpha*identity
        mh = inverse_apply(prepared, rhs, local_penalty)
        shared = np.linalg.solve(schur, local_penalty*mh.mean(axis=0))
        beta = inverse_apply(prepared, rhs+local_penalty*shared, local_penalty)
        local_eq = np.einsum("bde,be->bd", gram, beta)+local_penalty*(beta-shared)-rhs
        global_eq = (alpha+local_penalty)*shared-local_penalty*beta.mean(axis=0)
        equations = np.r_[local_eq.ravel(), global_eq]
        penalty = alpha*float(shared @ shared)+local_penalty*float(np.mean(np.sum((beta-shared)**2, axis=1)))
    error = float(np.max(np.abs(equations))/max(1.0, np.max(np.abs(rhs))))
    if error > 1e-9 or not np.isfinite(beta).all():
        raise ArithmeticError("The shared or local quadratic normal equations failed")
    risks = np.einsum("bd,bde,be->b", beta, gram, beta)-2*np.sum(beta*rhs, axis=1)+prepared["target_square"]
    risk = float(risks.mean())
    if risk+penalty > prepared["target_square"].mean()+1e-8:
        raise AssertionError("A positive ridge solution should not worsen its zero objective")
    model = {key: prepared[key].copy() for key in ("mean", "std", "active")}
    model.update(coefficients=beta, shared=shared)
    return model, dict(mode=mode, alpha=alpha, local_to_shared_penalty_ratio=10 if mode == "partial" else None,
        equation_relative_max=error, risk=risk, zero_risk=float(prepared["target_square"].mean()),
        penalized_objective=risk+penalty, penalty=penalty, dimension=width-1, basin_rows=prepared["basin_rows"].tolist(),
        coefficient_count=width if mode == "global" else width*b+(width if mode == "partial" else 0),
        seconds=time.monotonic()-started)


def predict(model, features, ds, anchor, lead_index, support):
    q = np.full(len(ds["site_index"]), np.nan)
    for basin, ix in enumerate(groups(ds["site_index"], support)):
        if not len(ix):
            continue
        x = np.column_stack((np.ones(len(ix)),
            (features[ix]-model["mean"])/model["std"]*model["active"]))
        q[ix] = np.maximum(anchor[ix]+ds["scale"][ix, lead_index]*(x @ model["coefficients"][basin]), 0.0)
    return q
