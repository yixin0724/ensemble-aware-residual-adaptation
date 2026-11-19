"""Mature-event replay with finite-population inclusion weights.

The existing uniform stream is delegated unchanged. The stratified stream
preserves its loss expectation for the same old pool and batch size, before
gradient clipping and AdamW. It does not assert an unbiased optimizer update.
"""
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch

from .basin_readout_v2 import BasinDelta, IndependentAdamW
from .nonlinear_readout import NonlinearBasinDelta, NonlinearReadoutSpec
from .nonlinear_readout import stream as uniform_stream
from .online_readout import channel_layout, elements, point
from .online_readout import stream as original_stream


@dataclass(frozen=True)
class EventReplaySpec(NonlinearReadoutSpec):
    sampling: str = "stratified"

    def __post_init__(self):
        super().__post_init__()
        if self.sampling not in ("uniform", "stratified"):
            raise ValueError("Unknown replay sampling")


def event_labels(residual):
    """Use the same float32 +/-1 event boundaries as component training."""
    value = np.asarray(residual, dtype=np.float32)
    if value.ndim != 1 or not np.isfinite(value).all():
        raise ValueError("Finite one-dimensional mature residuals required")
    return np.where(value > 1., 1, np.where(value < -1., 2, 0)).astype(np.int8)


def balanced_counts(counts, total):
    counts = np.asarray(counts, dtype=np.int64)
    if counts.shape != (3,) or np.any(counts < 0):
        raise ValueError("Three nonnegative event counts required")
    if total < np.count_nonzero(counts) or total > counts.sum():
        raise ValueError("Budget must cover each nonempty stratum")
    selected = np.zeros(3, dtype=np.int64)
    for _ in range(total):
        eligible = np.flatnonzero(selected < counts)
        group = eligible[np.argmin(selected[eligible])]
        selected[group] += 1
    return selected


def sample_replay(rng, eligible, residual, budget):
    """Sample old rows without replacement and return inclusion weights.

If the budget cannot cover each nonempty stratum, ordinary uniform sampling
retains all rows' nonzero inclusion probabilities. The study uses budget 16.
"""
    eligible = np.asarray(eligible, dtype=np.int64)
    labels = event_labels(residual)
    if eligible.ndim != 1 or eligible.shape != labels.shape:
        raise ValueError("Aligned eligible rows and mature residuals required")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("Nonnegative integer replay budget required")
    counts = np.bincount(labels, minlength=3)
    n = len(eligible)
    m = min(n, budget)
    if not m or m < np.count_nonzero(counts):
        positions = rng.choice(n, m, replace=False)
        return dict(rows=eligible[positions], weights=np.ones(m), counts=counts,
                    selected_counts=np.bincount(labels[positions], minlength=3), stratified=False)
    selected = balanced_counts(counts, m)
    parts, weights = [], []
    for group in range(3):
        if selected[group]:
            take = rng.choice(eligible[labels == group], int(selected[group]), replace=False)
            parts.append(take)
            weights.append(np.full(len(take), m * counts[group] / (n * selected[group]), dtype=float))
    return dict(rows=np.concatenate(parts), weights=np.concatenate(weights), counts=counts,
                selected_counts=selected, stratified=True)


def stream(ds, cache, family, spec, seed, guard=None):
    baseline = original_stream(ds, cache, family, None, seed)
    if spec is None:
        return baseline
    if not isinstance(spec, EventReplaySpec):
        raise TypeError("EventReplaySpec required")
    if spec.sampling == "uniform":
        ordinary = NonlinearReadoutSpec(spec.loss, spec.scope, spec.learning_rate,
            spec.weight_decay, spec.replay_days, spec.replay_rows, spec.adapt_hidden)
        return uniform_stream(ds, cache, family, ordinary, seed, guard)
    shape = cache["features"].shape
    layout = channel_layout(family)
    if spec.adapt_hidden:
        earlier = np.asarray(cache.get("earlier"))
        preactivation = np.asarray(cache.get("preactivation"))
        if earlier.ndim != 4 or earlier.shape[:3] != shape[:3] or earlier.shape[-1] < 1 or preactivation.shape != shape:
            raise ValueError("Aligned earlier features and preactivations required")
        if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (earlier, preactivation)):
            raise ValueError("Finite float32 nonlinear features required")
        weight_map = cache.get("output_weights", {})
        for j in (0, 1):
            for b, channels in enumerate(layout):
                weight = np.asarray(weight_map.get(f"{j}_{b}"))
                if weight.shape != (channels, shape[-1]) or weight.dtype != np.float32 or not np.isfinite(weight).all():
                    raise ValueError("Finite aligned output weights required")
        earlier, preactivation = torch.from_numpy(earlier), torch.from_numpy(preactivation)
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    target = np.asarray(ds["target_date"], dtype="datetime64[D]")
    sites = np.asarray(ds["site_index"], dtype=np.int64)
    basins, n = int(sites.max()) + 1, len(issue)
    features, logits = torch.from_numpy(cache["features"]), torch.from_numpy(cache["logits"])
    models, optimizers = [], []
    for j in range(2):
        if spec.adapt_hidden:
            model = NonlinearBasinDelta(basins, earlier.shape[-1], features.shape[-1],
                [weight_map[f"{j}_{b}"] for b in range(len(layout))])
        else:
            model = BasinDelta(basins, features.shape[-1], layout)
        models.append(model)
        optimizers.append(IndependentAdamW(model.parameters(), spec.learning_rate, spec.weight_decay))
    rngs = [[np.random.default_rng(seed + 31 * j + 673 * s) for s in range(basins)] for j in range(2)]
    generators = [torch.Generator().manual_seed(seed + 2179 + 31 * j) for j in range(2)]
    maturity = target + np.timedelta64(2, "D")
    release_orders = [np.argsort(maturity[:, j], kind="stable") for j in range(2)]
    order = np.argsort(issue, kind="stable")
    days, starts = np.unique(issue[order], return_index=True)
    stops = np.r_[starts[1:], n]
    pointers, calls, replays = [0, 0], [0, 0], [0, 0]
    clip_count, maximum_norm = [0, 0], [0., 0.]
    activity = np.zeros((basins, 2), dtype=int)
    pool_exposures = np.zeros((basins, 2, 3), dtype=np.int64)
    replay_exposures = np.zeros_like(pool_exposures)
    tiny_budget_fallbacks = [0, 0]
    hashes, weight_hashes = [hashlib.sha256(), hashlib.sha256()], [hashlib.sha256(), hashlib.sha256()]
    trace, prediction = [], np.empty((n, 2), dtype=float)

    def forward(j, rows):
        index = torch.from_numpy(sites[rows])
        if spec.adapt_hidden:
            return models[j](earlier[rows, j], preactivation[rows, j], features[rows, j], logits[rows, j], index)
        return models[j](features[rows, j], logits[rows, j], index)

    for day, start, stop in zip(days, starts, stops):
        rows = order[start:stop]
        for j in range(2):
            release = release_orders[j]
            end = int(np.searchsorted(maturity[release, j], day, side="right"))
            new = release[pointers[j]:end]
            if len(new):
                lower = int(np.searchsorted(maturity[release, j], day - np.timedelta64(spec.replay_days, "D"), side="left"))
                old = release[lower:pointers[j]]
                parts, inclusion_parts = [], []
                active = np.zeros(basins, bool)
                replay_count = 0
                for basin in np.unique(sites[new]):
                    active[basin] = True
                    eligible = old[sites[old] == basin]
                    if np.any(maturity[eligible, j] > day):
                        raise AssertionError("Unavailable label in event sampler")
                    residual_old = (ds["y"][eligible, j] - ds["base"][eligible, j]) / ds["scale"][eligible, j]
                    draw = sample_replay(rngs[j][basin], eligible, residual_old, spec.replay_rows)
                    fresh = new[sites[new] == basin]
                    parts.append(np.concatenate((fresh, draw["rows"])))
                    inclusion_parts.append(np.concatenate((np.ones(len(fresh)), draw["weights"])))
                    replay_count += len(draw["rows"])
                    pool_exposures[basin, j] += draw["counts"]
                    replay_exposures[basin, j] += draw["selected_counts"]
                    tiny_budget_fallbacks[j] += int(len(eligible) > 0 and not draw["stratified"])
                take = np.concatenate(parts)
                inclusion = np.concatenate(inclusion_parts)
                if np.any(maturity[take, j] > day) or np.any(issue[take] >= day):
                    raise AssertionError("Unavailable label in replay batch")
                observed = np.asarray(ds["y"])[take, j]
                if not np.isfinite(observed).all():
                    raise ValueError("Nonfinite mature observation")
                residual = torch.tensor((observed - ds["base"][take, j]) / ds["scale"][take, j], dtype=torch.float32)
                if spec.loss == "likelihood":
                    noise = torch.randn(residual.shape, generator=generators[j])
                    residual += .05 * torch.tensor(observed / ds["scale"][take, j], dtype=torch.float32) * noise
                count = np.bincount(sites[take], minlength=basins)
                weight = torch.tensor(inclusion / count[sites[take]], dtype=torch.float32)
                optimizer = optimizers[j]
                optimizer.zero_grad()
                loss = (elements(forward(j, take), residual, family, spec.loss) * weight).sum()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite event replay loss")
                loss.backward()
                norms = optimizer.step(active)[active]
                calls[j] += 1
                activity[active, j] += 1
                replays[j] += replay_count
                clip_count[j] += int((norms > 1.).sum())
                maximum_norm[j] = max(maximum_norm[j], float(norms.max()))
                header = np.asarray([int(day.astype(int)), len(new), replay_count], dtype="<i8").tobytes()
                hashes[j].update(header)
                hashes[j].update(np.asarray(take, dtype="<i8").tobytes())
                weight_hashes[j].update(header)
                weight_hashes[j].update(weight.numpy().astype("<f4").tobytes())
                with torch.no_grad():
                    squared = sum(float(p.square().sum()) for p in models[j].parameters())
                if not math.isfinite(squared):
                    raise FloatingPointError("Nonfinite readout displacement")
                trace.append(dict(day=str(day), lead=(1, 7)[j], active_basins=int(active.sum()),
                    new_rows=len(new), replay_rows=replay_count, latest_target=str(target[take, j].max()),
                    maximum_gradient_norm=float(norms.max()), total_displacement_l2=math.sqrt(squared)))
            pointers[j] = end
            if calls[j] == 0:
                value = cache["raw"][rows, j]
            else:
                with torch.inference_mode():
                    value = point(forward(j, rows), family).numpy().astype(float)
                untouched = activity[sites[rows], j] == 0
                value[untouched] = cache["raw"][rows[untouched], j]
            prediction[rows, j] = np.maximum(ds["base"][rows, j] + ds["scale"][rows, j] * value, 0.)
        if guard is not None:
            guard.check()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite runoff")
    state = {f"lead{lead}_{key}": value.detach().numpy().copy()
             for lead, model in zip((1, 7), models) for key, value in model.state_dict().items()}
    for j, lead in enumerate((1, 7)):
        np.testing.assert_array_equal(optimizers[j].count, activity[:, j])
        state[f"lead{lead}_adam_step"] = optimizers[j].count.copy()
        for k, (m, v) in enumerate(zip(optimizers[j].first, optimizers[j].second)):
            state[f"lead{lead}_adam_first_{k}"] = m.numpy().copy()
            state[f"lead{lead}_adam_second_{k}"] = v.numpy().copy()
    return dict(prediction=prediction, final_state=state, trace=trace, scope=spec.scope,
        nonlinear_hidden_adaptation=spec.adapt_hidden, sampling=spec.sampling,
        released_rows_by_lead=pointers, update_days_by_lead=calls, basin_update_days=activity.tolist(),
        replay_rows_by_lead=replays, clipped_model_steps=clip_count, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], weight_sha256=[h.hexdigest() for h in weight_hashes],
        pool_event_exposures=pool_exposures.tolist(), replay_event_exposures=replay_exposures.tolist(),
        tiny_budget_uniform_fallbacks=tiny_budget_fallbacks, delays_days=[3, 9],
        history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for m in models for p in m.parameters()))
