"""Bounded same-basin empirical weather distributions and query-state propagation.

This is an ordinary block-scaled nearest-neighbour estimator, not DRF. Every
scenario keeps a complete physical path. The nonlinear runoff response uses
the query's history and frozen F-derived scales, then projects each Q before
averaging. No query observation or reference weather enters these operators.
"""
import numpy as np
import torch

from . import conditional
from .paired_reference import endpoint_path

CONDITIONS = ("history", "forecast_history")
KS = (16, 64)


def blocks(ds, scales, lead_index, condition):
    if condition not in CONDITIONS or lead_index not in (0, 1):
        raise ValueError("Declare one lead and one fixed conditioning rule")
    result = {"state": ds["state"], "season": ds["season"][:, lead_index],
              "base_state": ds["base_state"][:, lead_index]}
    if condition == "forecast_history":
        result["weather"] = ds[("path1", "path7")[lead_index]]
        if not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Positive legal forecast scales required")
        result["log_scale"] = np.log(np.asarray(scales, np.float64)[:, lead_index])
    if any(v.ndim != 2 or len(v) != len(ds["issue"]) or not np.isfinite(v).all()
           for v in result.values()):
        raise ValueError("Conditioning blocks must be aligned and finite")
    return result


def fit_blocks(training):
    statistics, parts = {}, []
    for name, values in training.items():
        x = np.asarray(values, np.float64)
        mean, std = x.mean(axis=0), x.std(axis=0, ddof=0)
        active = std > 1e-8
        count = int(active.sum())
        statistics[name] = dict(mean=mean.tolist(), std=std.tolist(), active=active.tolist(),
                                effective_dimensions=count)
        parts.append((x[:, active] - mean[active]) / std[active] / np.sqrt(max(count, 1)))
    value = np.concatenate(parts, axis=1)
    if not value.shape[1] or not np.isfinite(value).all():
        raise ValueError("No finite nonconstant training conditioning coordinates")
    return value, statistics


def transform_blocks(values, statistics):
    if values.keys() != statistics.keys():
        raise ValueError("Reuse exactly the fitted conditioning blocks")
    result = []
    for name, value in values.items():
        s = statistics[name]
        active = np.asarray(s["active"], bool)
        mean, std = np.asarray(s["mean"]), np.asarray(s["std"])
        result.append((np.asarray(value, np.float64)[:, active]-mean[active]) /
                      std[active] / np.sqrt(max(s["effective_dimensions"], 1)))
    result = np.concatenate(result, axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite transformed query")
    return result


def neighbours(train, train_scales, query, query_scales, valid, condition,
               lead_index, *, maximum=64, batch=64, guard=None):
    """Global training row indices, sorted by distance then issue/original row."""
    if maximum not in KS or batch < 1:
        raise ValueError("Use a declared finite support")
    if valid.dtype != bool or valid.shape != (len(train["issue"]), 2):
        raise ValueError("Explicit mature training support required")
    n = len(query["issue"])
    result = np.full((n, maximum), -1, np.int32)
    distance = np.full((n, maximum), np.nan, np.float64)
    tb = blocks(train, train_scales, lead_index, condition)
    qb = blocks(query, query_scales, lead_index, condition)
    records = []
    for station in np.unique(query["site_index"]):
        pool = np.flatnonzero((train["site_index"] == station) & valid[:, lead_index])
        pool = pool[np.lexsort((pool, train["issue"][pool].astype(np.int64)))]
        rows = np.flatnonzero((query["site_index"] == station) & query["input_available"][:, lead_index])
        if len(pool) < maximum:
            raise ValueError("Insufficient same-basin mature support; do not silently change K")
        x, stats = fit_blocks({k: v[pool] for k, v in tb.items()})
        q = transform_blocks({k: v[rows] for k, v in qb.items()}, stats)
        square = np.sum(x*x, axis=1)
        for start in range(0, len(rows), batch):
            z, take = q[start:start+batch], rows[start:start+batch]
            # The order is fixed before taking the smaller-K prefix.
            d = np.maximum(np.sum(z*z, axis=1)[:, None]+square[None, :]-2*(z@x.T), 0.)
            selected = np.argsort(d, axis=1, kind="stable")[:, :maximum]
            result[take] = pool[selected]
            distance[take] = np.take_along_axis(d, selected, axis=1)
            if guard is not None:
                guard.check()
        records.append(dict(site_index=int(station), pool_rows=len(pool), query_rows=len(rows),
                            earliest_issue=str(train["issue"][pool].min()),
                            latest_issue=str(train["issue"][pool].max()), statistics=stats))
    issued = query["input_available"][:, lead_index]
    if (result[issued] < 0).any() or (np.diff(distance[issued], axis=1) < -1e-12).any():
        raise AssertionError("Incomplete or unsorted finite support")
    if not np.all(result[~issued] == -1) or not np.isnan(distance[~issued]).all():
        raise AssertionError("Unissued rows acquired support")
    return result, distance, records


def contexts(model, inputs, *, batch=256, guard=None):
    """Encode each query history once, keeping exact query non-weather inputs."""
    if len(inputs) != 7 or any(p.requires_grad for p in model.parameters()) or model.training:
        raise ValueError("A frozen, evaluation-mode seven-input source is required")
    prefixes, logs, thresholds = [[], []], [], []
    with torch.inference_mode():
        for start in range(0, len(inputs[0]), batch):
            sample = [x[start:start+batch] for x in inputs]
            hidden = model.encoder(sample[0])[1][0][-1]
            history = torch.cat((hidden, sample[1]), dim=1)
            for j in (0, 1):
                prefixes[j].append(torch.cat((history, sample[2][:, j], sample[5][:, j]), dim=1))
            logs.append(torch.log(sample[-1].detach()))
            thresholds.append(model.threshold(sample[-1]))
            if guard is not None:
                guard.check()
    return dict(prefix=[torch.cat(x) for x in prefixes], log_scale=torch.cat(logs),
                threshold=torch.cat(thresholds))


def response(model, context, ds, lead_index, rows, encoded):
    """Return Q for each supplied scenario, never logits or historical outputs."""
    rows = np.asarray(rows, np.int64)
    weather = np.asarray(encoded)
    if weather.ndim == 2:
        weather = weather[:, None, :]
    n, k, width = weather.shape
    if n != len(rows) or width != (14, 26)[lead_index] or not k or not np.isfinite(weather).all():
        raise ValueError("Aligned coherent encoded paths required")
    with torch.inference_mode():
        ix = torch.from_numpy(rows)
        prefix = context["prefix"][lead_index][ix].repeat_interleave(k, dim=0)
        log_scale = context["log_scale"][ix, lead_index].repeat_interleave(k, dim=0)
        weather_tensor = torch.as_tensor(np.ascontiguousarray(weather.reshape(n*k, width)), dtype=torch.float32)
        x = torch.cat((prefix, weather_tensor), dim=1)
        center = model._head(model.center_heads[lead_index], x, log_scale, lead_index)
        tail = model._head(model.tail_heads[lead_index], x, log_scale, lead_index+2)
        raw = torch.cat((center, tail), dim=-1)
        u, _, _, excess = conditional.decode(raw)
        z = (u+excess).numpy().astype(np.float64).reshape(n, k)
        tau = context["threshold"][ix, lead_index].numpy().astype(np.float64)
    correction = tau[:, None]*z
    q = np.maximum(ds["base"][rows, lead_index, None]+ds["scale"][rows, lead_index, None]*correction, 0.)
    if not np.isfinite(q).all():
        raise FloatingPointError("Nonfinite scenario response")
    return q


def point_paths(model, context, ds, paths, *, batch=256, guard=None):
    result = np.full(ds["base"].shape, np.nan, np.float64)
    for j in (0, 1):
        available = np.flatnonzero(ds["input_available"][:, j])
        for start in range(0, len(available), batch):
            rows = available[start:start+batch]
            result[rows, j] = response(model, context, ds, j, rows, paths[j][rows])[:, 0]
            if guard is not None:
                guard.check()
    return result


def propagate(model, context, ds, library, neighbour_indices, scalers,
              *, ks=KS, batch=64, guard=None):
    if tuple(ks) != KS:
        raise ValueError("Keep the declared two prefix supports")
    result = {f"{operation}_k{k}": np.full(ds["base"].shape, np.nan, np.float64)
              for operation in ("mean", "integrated") for k in ks}
    for j, key in enumerate(("path1", "path7")):
        index = neighbour_indices[j]
        if index.shape != (len(ds["issue"]), max(ks)):
            raise ValueError("Reuse a complete bounded support for each lead")
        available = np.flatnonzero(ds["input_available"][:, j])
        for start in range(0, len(available), batch):
            rows = available[start:start+batch]
            ids = index[rows]
            if (ids < 0).any() or not np.all(library["site_index"][ids] == ds["site_index"][rows, None]):
                raise ValueError("A scenario used missing or cross-basin support")
            scenario_q = response(model, context, ds, j, rows, library["encoded_"+key][ids])
            for k in ks:
                physical_mean = library["physical_"+key][ids[:, :k]].mean(axis=1, dtype=np.float64)
                encoded_mean = endpoint_path(physical_mean, scalers[key])
                result[f"mean_k{k}"][rows, j] = response(model, context, ds, j, rows, encoded_mean)[:, 0]
                result[f"integrated_k{k}"][rows, j] = scenario_q[:, :k].mean(axis=1, dtype=np.float64)
            if guard is not None:
                guard.check()
    return result


def direct_flow(query, training_q, indices, k):
    if k not in KS or np.shape(training_q)[1:] != (2,):
        raise ValueError("Declared support and two mature training Q columns required")
    q = np.full(query["base"].shape, np.nan, np.float64)
    for j in (0, 1):
        rows = np.flatnonzero(query["input_available"][:, j])
        q[rows, j] = training_q[indices[j][rows, :k], j].mean(axis=1, dtype=np.float64)
    return q
