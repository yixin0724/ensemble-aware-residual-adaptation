"""Small, frozen-feature response updates against an issued complete forecast.

This module does no data or checkpoint discovery. Callers supply explicit fit
rows, frozen issued background values, and per-lead caches. Publication paths
never inspect labels. The optional source projection is retained by the neural
reader; ordinary signed ridge controls project only the final complete flow.
"""
import math
import time

import numpy as np
import torch

from .conditional import decode

MIX = 0.25


def point(raw):
    center, _, _, tail = decode(raw)
    return center + tail


def groups(sites, mask):
    sites = np.asarray(sites)
    mask = np.asarray(mask)
    if sites.ndim != 1 or mask.shape != sites.shape or mask.dtype != bool:
        raise ValueError("Explicit aligned site indices and Boolean support required")
    count = int(sites.max()) + 1
    if not np.array_equal(np.unique(sites), np.arange(count)):
        raise ValueError("Preserve the complete contiguous basin set")
    return [np.flatnonzero(mask & (sites == b)) for b in range(count)]


def neural_statistics(cache, sites, fit_mask):
    rows = groups(sites, fit_mask)
    if any(len(ix) < 20 for ix in rows):
        raise ValueError("Do not silently drop a basin with insufficient fitting support")
    features = np.asarray(cache["features"])
    if features.ndim != 4 or features.shape[0] != 3 or features.shape[2:] != (2, 32):
        raise ValueError("Three actual sources and both 32-dimensional heads required")
    means, stds, active = [], [], []
    for ix in rows:
        f = features[:, ix].astype(np.float64)
        if not np.isfinite(f).all():
            raise ValueError("Nonfinite fitting representation")
        means.append(f.mean(axis=1))
        std = f.std(axis=1)
        active.append(std > 1e-6)
        stds.append(np.where(active[-1], std, 1.0))
    return dict(mean=np.stack(means), std=np.stack(stds), active=np.stack(active))


def pack(cache, ds, background, lead_index, support, statistics, *, with_labels=False):
    """Pad per-basin rows for small batched linear algebra, keeping an exact mask."""
    rowsets = groups(ds["site_index"], support)
    b = len(rowsets)
    length = max(map(len, rowsets))
    if not length:
        raise ValueError("Empty requested support")
    design = np.zeros((b, 3, 2, length, 33), np.float64)
    logits = np.zeros((b, 3, length, 6), np.float64)
    raw = np.zeros((b, 3, length), np.float64)
    base, scale, tau, anchor = [np.ones((b, length), np.float64) for _ in range(4)]
    weight = np.zeros((b, length), np.float64)
    target = np.zeros((b, length), np.float64) if with_labels else None
    indices = np.full((b, length), -1, np.int64)
    for basin, ix in enumerate(rowsets):
        n = len(ix)
        if not n:
            continue
        f = cache["features"][:, ix].astype(np.float64).transpose(0, 2, 1, 3)
        z = (f - statistics["mean"][basin, :, :, None]) / statistics["std"][basin, :, :, None]
        z *= statistics["active"][basin, :, :, None]
        design[basin, :, :, :n, 0] = 1.0
        design[basin, :, :, :n, 1:] = z
        logits[basin, :, :n] = cache["logits"][:, ix]
        raw[basin, :, :n] = cache["raw"][:, ix]
        base[basin, :n] = ds["base"][ix, lead_index]
        scale[basin, :n] = ds["scale"][ix, lead_index]
        tau[basin, :n] = cache["threshold"][ix]
        anchor[basin, :n] = background[ix, lead_index]
        weight[basin, :n] = 1.0 / n
        indices[basin, :n] = ix
        if with_labels:
            target[basin, :n] = ds["y"][ix, lead_index]
    arrays = dict(design=design, logits=logits, raw=raw, base=base, scale=scale,
                  tau=tau, anchor=anchor, weight=weight)
    if with_labels:
        arrays["target"] = target
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Nonfinite requested fit or publication data")
    if (scale <= 0).any() or (tau <= 0).any():
        raise ValueError("Strictly positive frozen scales required")
    tensors = {key: torch.from_numpy(value) for key, value in arrays.items()}
    tensors["reference_decoded"] = point(tensors["logits"]).detach()
    tensors["indices"] = indices
    return tensors


def forward(theta, batch):
    center = torch.einsum("bmtd,bmd->bmt", batch["design"][:, :, 0], theta[:, :, 0])
    tails = torch.einsum("bmtd,bmcd->bmtc", batch["design"][:, :, 1], theta[:, :, 1:])
    delta = torch.cat((center[..., None], tails), dim=-1)
    # Keeping the float32 source's actual original Z makes theta=0 exact.
    z = batch["raw"] + (point(batch["logits"] + delta) - batch["reference_decoded"])
    member = torch.clamp_min(batch["base"][:, None] + batch["scale"][:, None]
                             * (batch["tau"][:, None] * z), 0.0)
    source = member.mean(dim=1)
    complete = (1.0 - MIX) * batch["anchor"] + MIX * source
    return source, complete, member


def objective(theta, batch, target, alpha):
    if target not in ("single", "complete") or alpha < 0:
        raise ValueError("Explicit target and nonnegative displacement penalty required")
    source, complete, _ = forward(theta, batch)
    if target == "single":
        error = (source - batch["target"]) / batch["scale"]
    else:
        error = (complete - batch["target"]) / (MIX * batch["scale"])
    data_risk = (batch["weight"] * error.square()).sum(dim=1).mean()
    penalty = alpha * theta.square().sum() / theta.shape[0]
    return data_risk + penalty, data_risk, penalty


def fit_neural(cache, ds, background, lead_index, fit_mask, target, alpha, *,
               guard=None, max_iter=120, continuation=True, initial_state=None):
    start = time.monotonic()
    statistics = neural_statistics(cache, ds["site_index"], fit_mask)
    batch = pack(cache, ds, background, lead_index, fit_mask, statistics, with_labels=True)
    theta = torch.zeros((len(statistics["mean"]), 3, 6, 33), dtype=torch.float64, requires_grad=True)
    if initial_state is not None:
        with torch.no_grad():
            theta.copy_(torch.from_numpy(initial_state))
    optimizer = torch.optim.LBFGS([theta], lr=1.0, max_iter=max_iter,
        max_eval=math.ceil(max_iter * 1.5), tolerance_grad=1e-7, tolerance_change=1e-11,
        history_size=10, line_search_fn="strong_wolfe")
    trace = []

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss, risk, penalty = objective(theta, batch, target, alpha)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite complete-response objective")
        loss.backward()
        gradient = float(theta.grad.detach().abs().max())
        if not math.isfinite(gradient):
            raise FloatingPointError("Nonfinite complete-response gradient")
        trace.append(dict(evaluation=len(trace), loss=float(loss.detach()),
                          risk=float(risk.detach()), penalty=float(penalty.detach()),
                          gradient_inf=gradient))
        if guard is not None and len(trace) % 10 == 0:
            guard.check()
        return loss

    try:
        closure()
        initial = dict(trace[-1])
        optimizer.step(closure)
        closure()
        continued = continuation and trace[-1]["gradient_inf"] > 1e-5
        if continued:
            optimizer.step(closure)
            closure()
    except BaseException as exc:
        exc.partial_state = dict(theta=theta.detach().numpy().copy(), **statistics)
        exc.partial_trace = trace
        raise
    if trace[-1]["loss"] > initial["loss"] + 1e-9:
        raise ArithmeticError("The final optimization objective exceeds its zero origin")
    saved = dict(theta=theta.detach().numpy().copy(), **statistics)
    diagnostics = dict(target=target, alpha=float(alpha), lead_index=lead_index,
        fitting_rows=int(fit_mask.sum()), basin_rows=np.bincount(ds["site_index"][fit_mask]).tolist(),
        parameters=theta.numel(), initial=initial, final=trace[-1], trace=trace,
        iterations=int(optimizer.state[theta].get("n_iter", 0)), continued=bool(continued),
        maximum_iterations=max_iter*(2 if continued else 1),
        gradient_small=trace[-1]["gradient_inf"] <= 1e-5,
        displacement_l2=float(torch.linalg.vector_norm(theta.detach())),
        explicit_l2=True, optimizer="LBFGS strong_wolfe float64", seconds=time.monotonic()-start)
    return saved, diagnostics


def predict_neural(cache, ds, background, lead_index, support, state):
    # Only the fields passed below are publication inputs, deliberately no y.
    public = {key: ds[key] for key in ("site_index", "base", "scale")}
    batch = pack(cache, public, background, lead_index, support, state)
    theta = torch.from_numpy(state["theta"])
    result = np.full(len(ds["site_index"]), np.nan)
    source_values = np.full_like(result, np.nan)
    member_values = np.full((3, len(result)), np.nan)
    with torch.no_grad():
        source, complete, member = forward(theta, batch)
        ix = batch["indices"]
        valid = ix >= 0
        result[ix[valid]] = complete.numpy()[valid]
        source_values[ix[valid]] = source.numpy()[valid]
        for m in range(3):
            member_values[m, ix[valid]] = member.numpy()[:, m][valid]
    return result, source_values, member_values


def fit_ridge(features, ds, origin, factor, lead_index, fit_mask, alpha):
    """Equal-basin separate ridge, with all coefficients centered at zero."""
    started = time.monotonic()
    state, details = [], []
    for basin, rows in enumerate(groups(ds["site_index"], fit_mask)):
        x = np.asarray(features[rows], np.float64)
        mean, std = x.mean(axis=0), x.std(axis=0)
        active = std > 1e-6
        std = np.where(active, std, 1.0)
        design = np.column_stack((np.ones(len(rows)), (x-mean)/std*active))
        target = (ds["y"][rows, lead_index]-origin[rows]) / (factor*ds["scale"][rows, lead_index])
        if not np.isfinite(design).all() or not np.isfinite(target).all():
            raise ValueError("Only finite mature observations can fit the ordinary control")
        gram = design.T @ design / len(rows) + alpha*np.eye(design.shape[1])
        rhs = design.T @ target / len(rows)
        beta = np.linalg.solve(gram, rhs)
        error = float(np.max(np.abs(gram @ beta-rhs)) / max(1.0, np.max(np.abs(rhs))))
        if error > 1e-10:
            raise ArithmeticError("Ordinary ridge normal equations failed")
        state.append(dict(mean=mean, std=std, active=active, beta=beta))
        details.append(dict(site_index=basin, rows=len(rows), equation_error=error,
            risk=float(np.mean((design @ beta-target)**2)), zero_risk=float(np.mean(target**2))))
    arrays = {key: np.stack([s[key] for s in state]) for key in state[0]}
    return arrays, dict(alpha=alpha, factor=factor, lead_index=lead_index,
        fitting_rows=int(fit_mask.sum()), sites=details, seconds=time.monotonic()-started)


def predict_ridge(features, ds, origin, factor, lead_index, support, state):
    prediction = np.full(len(ds["site_index"]), np.nan)
    for b, rows in enumerate(groups(ds["site_index"], support)):
        if not len(rows):
            continue
        x = np.asarray(features[rows], np.float64)
        design = np.column_stack((np.ones(len(rows)),
            (x-state["mean"][b])/state["std"][b]*state["active"][b]))
        value = origin[rows] + factor*ds["scale"][rows, lead_index]*(design @ state["beta"][b])
        prediction[rows] = np.maximum(value, 0.0)
    return prediction
