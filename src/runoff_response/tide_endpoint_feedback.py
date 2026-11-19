"""Ordinary delayed feedback for a direct-Q ReLU temporal readout.

The calendar, basin AdamW, replay sampling, and published-point calibration
come from the established ordinary feedback procedure. New arithmetic keeps
Q/s coordinates and the actual ReLU activation; historical B is not added to
a direct-Q output. All global paths and readout shortcuts remain frozen.
"""
import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F

from .basin_readout_v2 import IndependentAdamW
from .independent_feedback import validate_calendar
from .nonlinear_readout import NonlinearBasinDelta
from .scaled_nonlinear_readout import ScaledNonlinearSpec
from .tide_endpoint import decode_q


class ReLUBasinDelta(NonlinearBasinDelta):
    def forward(self, earlier, preactivation, features, original_logits, sites):
        parts = []
        for b, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            displacement = torch.bmm(self.hidden_weights[b][sites], earlier[:, b, :, None]).squeeze(-1)
            displacement = displacement + self.hidden_biases[b][sites]
            change = F.relu(preactivation[:, b] + displacement) - F.relu(preactivation[:, b])
            hidden = features[:, b] + change
            part = F.linear(change, getattr(self, f"original_weight_{b}"))
            part = part + torch.bmm(weight[sites], hidden[..., None]).squeeze(-1) + bias[sites]
            parts.append(part)
        return original_logits + torch.cat(parts, -1)


def extract(network, data, monitor=None):
    network.eval()
    result = dict(raw=np.empty((data.n, 2), np.float64),
        logits=np.empty((data.n, 2, 1), np.float32),
        earlier=np.empty((data.n, 2, 1, network.config["decoder"] + network.config["projection"]), np.float32),
        preactivation=np.empty((data.n, 2, 1, network.config["temporal"]), np.float32),
        features=np.empty((data.n, 2, 1, network.config["temporal"]), np.float32),
        output_weights={f"{j}_0": head.temporal.second.weight.detach().numpy().copy()
                        for j, head in enumerate(network.endpoints)},
        raw_units="Q/s", activation="relu", base_added=False,
        context_length=128, prefix_lengths=[4, 10], target_offsets_from_history=[3, 9])
    with torch.inference_mode():
        for first in range(0, data.n, 256):
            stop = min(first + 256, data.n)
            batch = network.capture(*data.batch(np.arange(first, stop)))
            for key in ("raw", "earlier", "preactivation", "features"):
                result[key][first:stop] = batch[key].numpy()
            result["logits"][first:stop] = batch["raw"].numpy()[..., None]
            if monitor is not None:
                monitor.check()
    return result


def validate_cache(ds, cache):
    n = len(ds["issue"])
    site = np.asarray(ds["site_index"], np.int64)
    basins = int(site.max()) + 1
    if not np.array_equal(np.unique(site), np.arange(basins)):
        raise ValueError("Keep all contiguous basin identities")
    if len(set(zip(site.tolist(), ds["issue"].astype(int).tolist()))) != n:
        raise ValueError("Repeated basin/date row")
    if cache.get("raw_units") != "Q/s" or cache.get("activation") != "relu" or cache.get("base_added") is not False:
        raise ValueError("Direct-Q ReLU cache identity required")
    if cache["raw"].shape != (n, 2) or cache["logits"].shape != (n, 2, 1):
        raise ValueError("Unexpected direct output dimensions")
    for key in ("earlier", "preactivation", "features"):
        value = cache[key]
        if value.ndim != 4 or value.shape[:3] != (n, 2, 1) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid readout cache: {key}")
    if cache["features"].shape != cache["preactivation"].shape:
        raise ValueError("Hidden activation dimensions differ")
    np.testing.assert_array_equal(cache["features"], np.maximum(cache["preactivation"], 0.))
    np.testing.assert_array_equal(cache["raw"], cache["logits"][..., 0].astype(np.float64))
    for j in (0, 1):
        weight = cache["output_weights"][f"{j}_0"]
        if weight.shape != (1, cache["features"].shape[-1]) or weight.dtype != np.float32 or not np.isfinite(weight).all():
            raise ValueError("Final readout weights do not match the captured features")
    return site, basins


def stream(ds, cache, spec, seed, *, issued_mask, event_days, guard=None):
    sites, basins = validate_cache(ds, cache)
    mask, days, maturity, releases, order = validate_calendar(ds, issued_mask, event_days)
    baseline = decode_q(cache["raw"], ds["scale"])
    baseline[~mask] = np.nan
    if spec is None:
        return dict(prediction=baseline, identity=True, raw_units="Q/s", base_added=False)
    if not isinstance(spec, ScaledNonlinearSpec) or spec.loss != "point_R":
        raise ValueError("Use the established ordinary point-risk recipe in Q/s coordinates")
    tensors = {k: torch.from_numpy(cache[k]) for k in ("earlier", "preactivation", "features", "logits")}
    models = [ReLUBasinDelta(basins, cache["earlier"].shape[-1], cache["features"].shape[-1],
                            [cache["output_weights"][f"{j}_0"]]) for j in (0, 1)]
    optimizers = [IndependentAdamW(m.parameters(), spec.learning_rate, spec.weight_decay) for m in models]
    rngs = [[np.random.default_rng(seed + 31 * j + 673 * s) for s in range(basins)] for j in (0, 1)]
    pointers, calls, replays = [0, 0], [0, 0], [0, 0]
    clipped, maximum_norm = [0, 0], [0., 0.]
    activity = np.zeros((basins, 2), dtype=np.int64)
    hashes = [hashlib.sha256(), hashlib.sha256()]
    trace = []
    prediction = np.full((len(sites), 2), np.nan, np.float64)
    starts = np.searchsorted(ds["issue"][order], days, side="left")
    stops = np.searchsorted(ds["issue"][order], days, side="right")

    def forward(j, rows):
        return models[j](*(tensors[k][rows, j] for k in ("earlier", "preactivation", "features", "logits")),
                         torch.from_numpy(sites[rows]))[:, 0]

    for day, first, last in zip(days, starts, stops):
        for j in (0, 1):
            release = releases[j]
            end = int(np.searchsorted(maturity[release, j], day, side="right"))
            new = release[pointers[j]:end]
            if len(new):
                lower = int(np.searchsorted(maturity[release, j], day - np.timedelta64(spec.replay_days, "D"), side="left"))
                old = release[lower:pointers[j]]
                active, parts, replay_count = np.zeros(basins, bool), [], 0
                for basin in np.unique(sites[new]):
                    active[basin] = True
                    eligible = old[sites[old] == basin]
                    replay = rngs[j][basin].choice(eligible, min(len(eligible), spec.replay_rows), replace=False)
                    parts.append(np.concatenate((new[sites[new] == basin], replay)))
                    replay_count += len(replay)
                take = np.concatenate(parts)
                if (np.any(maturity[take, j] > day) or np.any(ds["issue"][take] >= day)
                        or not mask[take, j].all() or not ds["observation_valid"][take, j].all()):
                    raise AssertionError("An update used an unpublished, missing, or immature target")
                observed = torch.tensor(ds["y"][take, j] / ds["scale"][take, j], dtype=torch.float32)
                counts = np.bincount(sites[take], minlength=basins)
                weights = torch.tensor(1. / counts[sites[take]], dtype=torch.float32)
                optimizer = optimizers[j]
                optimizer.zero_grad()
                risk = ((forward(j, take) - observed).square() * weights).sum()
                if not bool(torch.isfinite(risk)):
                    raise FloatingPointError("Nonfinite direct-Q mature risk")
                risk.backward()
                norms = optimizer.step(active)[active]
                calls[j] += 1
                activity[active, j] += 1
                replays[j] += replay_count
                clipped[j] += int((norms > 1.).sum())
                maximum_norm[j] = max(maximum_norm[j], float(norms.max()))
                hashes[j].update(np.asarray([int(day.astype(int)), len(new), replay_count], dtype="<i8").tobytes())
                hashes[j].update(np.asarray(take, dtype="<i8").tobytes())
                with torch.no_grad():
                    squared = sum(float(p.square().sum()) for p in models[j].parameters())
                if not math.isfinite(squared):
                    raise FloatingPointError("Nonfinite direct-Q readout displacement")
                trace.append(dict(day=str(day), lead=(1, 7)[j], active_basins=int(active.sum()),
                    new_rows=len(new), replay_rows=replay_count, latest_target=str(ds["target_date"][take, j].max()),
                    maximum_gradient_norm=float(norms.max()), total_displacement_l2=math.sqrt(squared)))
            pointers[j] = end
            rows = order[first:last]
            rows = rows[mask[rows, j]]
            if len(rows):
                if calls[j] == 0:
                    value = cache["raw"][rows, j]
                else:
                    with torch.inference_mode():
                        value = forward(j, rows).numpy().astype(np.float64)
                    untouched = activity[sites[rows], j] == 0
                    value[untouched] = cache["raw"][rows[untouched], j]
                prediction[rows, j] = np.maximum(ds["scale"][rows, j] * value, 0.)
        if guard is not None:
            guard.check()
    if not np.isfinite(prediction[mask]).all() or not np.isnan(prediction[~mask]).all():
        raise FloatingPointError("Direct-Q feedback violated publication support")
    state = {f"lead{lead}_{key}": value.detach().numpy().copy()
             for lead, model in zip((1, 7), models) for key, value in model.state_dict().items()}
    for j, lead in enumerate((1, 7)):
        np.testing.assert_array_equal(optimizers[j].count, activity[:, j])
        state[f"lead{lead}_adam_step"] = optimizers[j].count.copy()
        for k, (first, second) in enumerate(zip(optimizers[j].first, optimizers[j].second)):
            state[f"lead{lead}_adam_first_{k}"] = first.numpy().copy()
            state[f"lead{lead}_adam_second_{k}"] = second.numpy().copy()
    return dict(prediction=prediction, final_state=state, trace=trace, raw_units="Q/s", base_added=False,
        activation="relu", ordinary_point_risk=True, cold_start=True, history_only_feedback=True,
        independent_head_support=True, independent_lead_optimizers=True, delays_days=[3, 9],
        issued_rows_by_lead=mask.sum(axis=0).tolist(), released_rows_by_lead=pointers,
        update_days_by_lead=calls, basin_update_days=activity.tolist(), replay_rows_by_lead=replays,
        clipped_model_steps=clipped, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], event_days=len(days),
        first_event=str(days[0]), last_event=str(days[-1]),
        trainable_parameters=sum(p.numel() for model in models for p in model.parameters()))
