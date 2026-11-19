"""Original-R delayed feedback for members with different center boundaries.

The serialized replay and optimizer follow scaled_nonlinear_readout. Only the
component decoder changes: boundary * center + excess, without rescaling the
excess. Existing frozen modules are neither edited nor monkey patched.
"""
import hashlib
import math

import numpy as np
import torch

from .basin_readout_v2 import IndependentAdamW
from .nonlinear_readout import NonlinearBasinDelta
from .online_readout import point as unit_point
from .scaled_nonlinear_readout import ScaledNonlinearSpec, validate as validate_layout
from .scaled_readout_cache import extract as extract_unit
from .multi_boundary_members import point_R


def decode_Q(ds, residual_R):
    return np.maximum(ds["base"] + ds["scale"] * np.asarray(residual_R, dtype=np.float64), 0.)


def validate(ds, cache, family):
    if family not in ("C", "product"):
        raise ValueError("C and its identical-decoder point control are required")
    if cache.get("raw_units") != "R" or cache.get("boundary_frozen") is not True:
        raise ValueError("Explicit original-R cache with a frozen center boundary required")
    boundary = np.asarray(cache["boundary"])
    declared = cache.get("component_boundary")
    if (isinstance(declared, bool) or not isinstance(declared, (float, int))
            or not math.isfinite(declared) or declared <= 0):
        raise ValueError("Declare a positive constant member boundary")
    if (boundary.shape != np.shape(ds["base"]) or boundary.dtype != np.float32
            or not np.isfinite(boundary).all() or (boundary <= 0).any()
            or not np.all(boundary == np.float32(declared))):
        raise ValueError("All cached rows must keep the declared member boundary")
    # Reuse only the shape/date/layout validator with the identity Z=R map.
    # The actual component boundary and decoder are validated separately here.
    layout_cache = {**cache, "raw_units": "Z", "threshold_frozen": True,
        "threshold": np.ones(boundary.shape, dtype=np.float32)}
    return validate_layout(ds, layout_cache, family)


def extract(model, inputs, ds, family, reference_prediction, *, latest_fit_maturity, guard=None):
    if family not in ("C", "product") or not hasattr(model, "component_boundary"):
        raise ValueError("An explicit boundary-aware member view is required")
    boundary = float(model.component_boundary)
    if not math.isfinite(boundary) or boundary <= 0:
        raise ValueError("Invalid component boundary")
    # The original capture routine validates its own unit decoder first. This
    # additional complete forward is counted in the actual execution cost.
    model.eval()
    pieces = []
    with torch.inference_mode():
        for start in range(0, len(ds["base"]), 256):
            output = model(*[x[start:start+256] for x in inputs])
            pieces.append(unit_point(output, family).numpy().astype(np.float64))
            if guard is not None:
                guard.check()
    unit_reference = decode_Q(ds, np.concatenate(pieces))
    cache = extract_unit(model, inputs, ds, family, unit_reference,
        latest_fit_maturity=latest_fit_maturity, guard=guard)
    if not np.all(cache["threshold"] == 1.):
        raise ValueError("Do not combine whole-residual scaling with center boundaries")
    cache.pop("threshold")
    cache.pop("threshold_mode")
    cache.pop("threshold_frozen")
    cache["unit_decoder_crosscheck_passed"] = cache.pop("original_prediction_bitwise_replayed")
    cache.update(raw_units="R", boundary_frozen=True, component_boundary=boundary,
        boundary=np.full(np.shape(ds["base"]), boundary, dtype=np.float32))
    with torch.inference_mode():
        cache["raw"] = point_R(torch.from_numpy(cache["logits"]), boundary).numpy().astype(np.float64)
    validate(ds, cache, family)
    np.testing.assert_array_equal(decode_Q(ds, cache["raw"]), reference_prediction)
    cache["original_prediction_bitwise_replayed"] = True
    cache["array_bytes"] = sum(v.nbytes for v in cache.values() if isinstance(v, np.ndarray))
    return cache


def stream(ds, cache, family, spec, seed, guard=None):
    """Cold-start at the first supplied issue, then use only mature paired rows.

    The caller must provide checkpoints fit before this stream begins. This
    function does not turn retrospective training outputs into issued forecasts.
    It also does not reconstruct forecast rows excluded by the paired dataset.
    """
    issue, target, sites, basins, layout = validate(ds, cache, family)
    baseline = decode_Q(ds, cache["raw"])
    if spec is None:
        return dict(prediction=baseline, identity=True, raw_units="R", boundary_frozen=True)
    if not isinstance(spec, ScaledNonlinearSpec):
        raise TypeError("ScaledNonlinearSpec required")
    if spec.loss != "point_R":
        raise ValueError("This comparison retains ordinary point-R local feedback")
    earlier, preactivation, features, logits, boundary = [torch.from_numpy(cache[k])
        for k in ("earlier", "preactivation", "features", "logits", "boundary")]
    models = [NonlinearBasinDelta(basins, earlier.shape[-1], features.shape[-1],
                  [cache["output_weights"][f"{j}_{b}"] for b in range(len(layout))]) for j in range(2)]
    optimizers = [IndependentAdamW(m.parameters(), spec.learning_rate, spec.weight_decay) for m in models]
    rngs = [[np.random.default_rng(seed+31*j+673*s) for s in range(basins)] for j in range(2)]
    maturity = target+np.timedelta64(2, "D")
    release_orders = [np.argsort(maturity[:, j], kind="stable") for j in range(2)]
    order = np.argsort(issue, kind="stable")
    days, starts = np.unique(issue[order], return_index=True)
    stops = np.r_[starts[1:], len(issue)]
    pointers, calls, replays = [0, 0], [0, 0], [0, 0]
    clipped, maximum_norm = [0, 0], [0., 0.]
    activity = np.zeros((basins, 2), dtype=int)
    hashes = [hashlib.sha256(), hashlib.sha256()]
    trace, prediction = [], np.empty((len(issue), 2), dtype=np.float64)

    def forward(j, rows):
        return models[j](earlier[rows, j], preactivation[rows, j], features[rows, j],
                         logits[rows, j], torch.from_numpy(sites[rows]))

    for day, start, stop in zip(days, starts, stops):
        rows = order[start:stop]
        for j in range(2):
            release = release_orders[j]
            end = int(np.searchsorted(maturity[release, j], day, side="right"))
            new = release[pointers[j]:end]
            if len(new):
                lower = int(np.searchsorted(maturity[release, j], day-np.timedelta64(spec.replay_days, "D"), side="left"))
                old = release[lower:pointers[j]]
                active, parts, replay_count = np.zeros(basins, bool), [], 0
                for basin in np.unique(sites[new]):
                    active[basin] = True
                    eligible = old[sites[old] == basin]
                    replay = rngs[j][basin].choice(eligible, min(len(eligible), spec.replay_rows), replace=False)
                    parts.append(np.concatenate((new[sites[new] == basin], replay)))
                    replay_count += len(replay)
                take = np.concatenate(parts)
                if np.any(maturity[take, j] > day) or np.any(issue[take] >= day):
                    raise AssertionError("Unavailable target in boundary readout replay")
                observed = np.asarray(ds["y"])[take, j]
                if not np.isfinite(observed).all():
                    raise ValueError("Nonfinite mature observation")
                residual = torch.tensor((observed-ds["base"][take, j])/ds["scale"][take, j], dtype=torch.float32)
                count = np.bincount(sites[take], minlength=basins)
                weight = torch.tensor(1./count[sites[take]], dtype=torch.float32)
                optimizer = optimizers[j]
                optimizer.zero_grad()
                loss = ((point_R(forward(j, take), boundary[take, j])-residual).square()*weight).sum()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite boundary readout objective")
                loss.backward()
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
                    raise FloatingPointError("Nonfinite boundary readout displacement")
                trace.append(dict(day=str(day), lead=(1, 7)[j], active_basins=int(active.sum()),
                    new_rows=len(new), replay_rows=replay_count, latest_target=str(target[take, j].max()),
                    maximum_gradient_norm=float(norms.max()), total_displacement_l2=math.sqrt(squared)))
            pointers[j] = end
            if calls[j] == 0:
                value = cache["raw"][rows, j]
            else:
                with torch.inference_mode():
                    value = point_R(forward(j, rows), boundary[rows, j]).numpy().astype(np.float64)
                untouched = activity[sites[rows], j] == 0
                value[untouched] = cache["raw"][rows[untouched], j]
            correction = np.asarray(value, dtype=np.float64)
            prediction[rows, j] = np.maximum(ds["base"][rows, j]+ds["scale"][rows, j]*correction, 0.)
        if guard is not None:
            guard.check()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite boundary readout prediction")
    state = {f"lead{lead}_{key}": value.detach().numpy().copy()
             for lead, model in zip((1, 7), models) for key, value in model.state_dict().items()}
    for j, lead in enumerate((1, 7)):
        np.testing.assert_array_equal(optimizers[j].count, activity[:, j])
        state[f"lead{lead}_adam_step"] = optimizers[j].count.copy()
        for k, (m, v) in enumerate(zip(optimizers[j].first, optimizers[j].second)):
            state[f"lead{lead}_adam_first_{k}"] = m.numpy().copy()
            state[f"lead{lead}_adam_second_{k}"] = v.numpy().copy()
    return dict(prediction=prediction, final_state=state, trace=trace,
        raw_units="R", boundary_frozen=True, loss=spec.loss, scope="basin",
        nonlinear_hidden_adaptation=True, cold_start=True, paired_rows_only=True,
        released_rows_by_lead=pointers, update_days_by_lead=calls, basin_update_days=activity.tolist(),
        replay_rows_by_lead=replays, clipped_model_steps=clipped, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], delays_days=[3, 9],
        history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for m in models for p in m.parameters()))
