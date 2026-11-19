"""Ordinary delayed feedback for two independent additive point branches.

The stream below preserves independent_feedback's event, replay and optimizer
algorithm. Only validation and scalar decoding add a two-one-channel family;
all old files and their source hashes remain unchanged.
"""
import hashlib
import math

import numpy as np
import torch

from .auxiliary_point_readout import AuxiliaryPointReadout, point as regional_point
from .basin_readout_v2 import IndependentAdamW
from .independent_feedback import calibrate, validate_calendar
from .nonlinear_readout import NonlinearBasinDelta
from .online_readout import point as ordinary_point
from . import scaled_nonlinear_readout as original
from .scaled_nonlinear_readout import ScaledNonlinearSpec, decode_Q

FAMILY = "additive_point"


def point(output, family):
    return ordinary_point(output, "mse" if family == FAMILY else family)


def loss_elements(output, residual, threshold, family, loss):
    if family == FAMILY and loss.startswith("component"):
        raise ValueError("Auxiliary outputs are not a local feedback objective")
    return original.loss_elements(output, residual, threshold, "mse" if family == FAMILY else family, loss)


def validate(ds, cache, family):
    if family != FAMILY:
        return original.validate(ds, cache, family)
    if cache.get("family") != FAMILY:
        raise ValueError("Expected an independent additive point cache")
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    target = np.asarray(ds["target_date"], dtype="datetime64[D]")
    site = np.asarray(ds["site_index"])
    n = len(issue)
    if not n or issue.shape != (n,) or np.isnat(issue).any() or np.isnat(target).any():
        raise ValueError("Finite nonempty issue and target dates required")
    if not np.array_equal(target, issue[:, None]+np.array([1, 7], dtype="timedelta64[D]")):
        raise ValueError("Expected D+1 and D+7 targets")
    if site.shape != (n,) or not np.issubdtype(site.dtype, np.integer) or (site < 0).any():
        raise ValueError("Aligned nonnegative basin indices required")
    if len(set(zip(site.tolist(), issue.astype(int).tolist()))) != n:
        raise ValueError("Duplicate basin/issue pair")
    basins = int(site.max())+1
    if not np.array_equal(np.unique(site), np.arange(basins)):
        raise ValueError("Contiguous basin indices required")
    layout = (1, 1)
    if cache.get("raw_units") != "Z" or cache.get("threshold_frozen") is not True:
        raise ValueError("Explicit Z units and frozen-threshold cache identity required")
    shapes = {"raw": (n, 2), "threshold": (n, 2), "logits": (n, 2, sum(layout))}
    for key, shape in shapes.items():
        value = np.asarray(cache[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid cached {key}")
    if cache["threshold"].dtype != np.float32 or (cache["threshold"] <= 0).any():
        raise ValueError("Positive float32 frozen thresholds required")
    if family == "cmal" and not np.all(cache["threshold"] == 1.):
        raise ValueError("The ordinary CMAL control retains its original unit threshold")
    for key in ("base", "scale"):
        value = np.asarray(ds[key])
        if value.shape != (n, 2) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key}")
    if (ds["scale"] <= 0).any() or np.shape(ds["y"]) != (n, 2):
        raise ValueError("Positive basin scales and aligned target storage required")
    features, earlier, preactivation = [np.asarray(cache[k]) for k in ("features", "earlier", "preactivation")]
    if features.ndim != 4 or features.shape[:3] != (n, 2, len(layout)) or features.shape[-1] < 1:
        raise ValueError("Aligned final hidden features required")
    if earlier.ndim != 4 or earlier.shape[:3] != features.shape[:3] or earlier.shape[-1] < 1:
        raise ValueError("Aligned earlier representation required")
    if preactivation.shape != features.shape:
        raise ValueError("Aligned hidden preactivations required")
    if any(v.dtype != np.float32 or not np.isfinite(v).all()
           for v in (features, earlier, preactivation, cache["logits"])):
        raise ValueError("Neural cached values must be finite float32")
    weights = cache["output_weights"]
    for j in (0, 1):
        for b, channels in enumerate(layout):
            value = np.asarray(weights[f"{j}_{b}"])
            if value.shape != (channels, features.shape[-1]) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError("Original output-layer weights required")
    return issue, target, site.astype(np.int64), basins, layout


def stream(ds, cache, family, spec, seed, *, issued_mask, event_days, guard=None):
    """Save forecasts at issuance, and update only on separately mature labels."""
    issue, target, sites, basins, layout = validate(ds, cache, family)
    mask, days, maturity, release_orders, order = validate_calendar(ds, issued_mask, event_days)
    baseline = decode_Q(ds, cache["raw"], cache["threshold"])
    baseline[~mask] = np.nan
    if spec is None:
        return dict(prediction=baseline, identity=True, independent_head_support=True,
                    issued_rows_by_lead=mask.sum(axis=0).tolist())
    if not isinstance(spec, ScaledNonlinearSpec):
        raise TypeError("ScaledNonlinearSpec required")
    if spec.loss.startswith("component") and family not in ("C", "product"):
        raise ValueError("Component objective requires a component head")
    earlier, preactivation, features, logits, threshold = [torch.from_numpy(cache[k])
        for k in ("earlier", "preactivation", "features", "logits", "threshold")]
    models = [NonlinearBasinDelta(basins, earlier.shape[-1], features.shape[-1],
        [cache["output_weights"][f"{j}_{b}"] for b in range(len(layout))]) for j in range(2)]
    optimizers = [IndependentAdamW(m.parameters(), spec.learning_rate, spec.weight_decay) for m in models]
    rngs = [[np.random.default_rng(seed + 31 * j + 673 * s) for s in range(basins)] for j in range(2)]
    pointers, calls, replays = [0, 0], [0, 0], [0, 0]
    clipped, maximum_norm = [0, 0], [0., 0.]
    activity = np.zeros((basins, 2), dtype=int)
    hashes = [hashlib.sha256(), hashlib.sha256()]
    trace, prediction = [], np.full((len(issue), 2), np.nan, dtype=np.float64)
    starts = np.searchsorted(issue[order], days, side="left")
    stops = np.searchsorted(issue[order], days, side="right")

    def forward(j, rows):
        return models[j](earlier[rows, j], preactivation[rows, j], features[rows, j],
                         logits[rows, j], torch.from_numpy(sites[rows]))

    for day, start, stop in zip(days, starts, stops):
        for j in range(2):
            release = release_orders[j]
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
                if (np.any(maturity[take, j] > day) or np.any(issue[take] >= day)
                        or not mask[take, j].all() or not ds["observation_valid"][take, j].all()):
                    raise AssertionError("Feedback used an unissued, missing, or immature observation")
                observed = np.asarray(ds["y"])[take, j]
                if not np.isfinite(observed).all():
                    raise ValueError("Nonfinite mature observation")
                residual = torch.tensor((observed - ds["base"][take, j]) / ds["scale"][take, j], dtype=torch.float32)
                count = np.bincount(sites[take], minlength=basins)
                weight = torch.tensor(1. / count[sites[take]], dtype=torch.float32)
                optimizer = optimizers[j]
                optimizer.zero_grad()
                loss = (loss_elements(forward(j, take), residual, threshold[take, j], family, spec.loss) * weight).sum()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite independent-feedback objective")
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
                    raise FloatingPointError("Nonfinite independent-feedback displacement")
                trace.append(dict(day=str(day), lead=(1, 7)[j], active_basins=int(active.sum()),
                    new_rows=len(new), replay_rows=replay_count, latest_target=str(target[take, j].max()),
                    maximum_gradient_norm=float(norms.max()), total_displacement_l2=math.sqrt(squared)))
            pointers[j] = end
            rows = order[start:stop]
            rows = rows[mask[rows, j]]
            if len(rows):
                if calls[j] == 0:
                    value = cache["raw"][rows, j]
                else:
                    with torch.inference_mode():
                        value = point(forward(j, rows), family).numpy().astype(np.float64)
                    untouched = activity[sites[rows], j] == 0
                    value[untouched] = cache["raw"][rows[untouched], j]
                correction = cache["threshold"][rows, j].astype(np.float64) * np.asarray(value, dtype=np.float64)
                prediction[rows, j] = np.maximum(ds["base"][rows, j] + ds["scale"][rows, j] * correction, 0.)
        if guard is not None:
            guard.check()
    if not np.isfinite(prediction[mask]).all() or not np.isnan(prediction[~mask]).all():
        raise FloatingPointError("Prediction storage violates its publication mask")
    state = {f"lead{lead}_{key}": value.detach().numpy().copy()
             for lead, model in zip((1, 7), models) for key, value in model.state_dict().items()}
    for j, lead in enumerate((1, 7)):
        np.testing.assert_array_equal(optimizers[j].count, activity[:, j])
        state[f"lead{lead}_adam_step"] = optimizers[j].count.copy()
        for k, (first, second) in enumerate(zip(optimizers[j].first, optimizers[j].second)):
            state[f"lead{lead}_adam_first_{k}"] = first.numpy().copy()
            state[f"lead{lead}_adam_second_{k}"] = second.numpy().copy()
    return dict(prediction=prediction, final_state=state, trace=trace,
        raw_units="Z", threshold_frozen=True, loss=spec.loss, scope="basin",
        nonlinear_hidden_adaptation=True, cold_start=True, independent_head_support=True,
        issued_rows_by_lead=mask.sum(axis=0).tolist(), event_days=len(days),
        first_event=str(days[0]), last_event=str(days[-1]),
        released_rows_by_lead=pointers, update_days_by_lead=calls, basin_update_days=activity.tolist(),
        replay_rows_by_lead=replays, clipped_model_steps=clipped, maximum_gradient_norm=maximum_norm,
        sampling_sha256=[h.hexdigest() for h in hashes], delays_days=[3, 9],
        history_only_feedback=True, independent_lead_optimizers=True,
        trainable_parameters=sum(p.numel() for model in models for p in model.parameters()))


def extract(model, inputs, ds, family, expected, *, common_count, latest_fit_maturity, guard=None):
    """Cache only the deployed two scalar branches, on the original batch grid."""
    if family != FAMILY or not isinstance(model, AuxiliaryPointReadout):
        raise ValueError("Use an actual independent point-readout model")
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    cutoff = np.datetime64(latest_fit_maturity,"D")
    n = len(issue)
    if (not n or np.isnat(cutoff) or cutoff > issue.min()
            or not isinstance(common_count,int) or not 0 < common_count <= n):
        raise ValueError("Need a mature checkpoint and nonempty original common prefix")
    if len(inputs) != 7 or any(len(x) != n for x in inputs):
        raise ValueError("Expected the aligned seven explicit model inputs")
    earlier_width, hidden_width = model.widths
    weights = {f"{j}_{b}":model.point_heads[j+2*b].weight.detach().numpy().copy()
               for j in (0,1) for b in (0,1)}
    result = dict(earlier=np.empty((n,2,2,earlier_width),np.float32),
        preactivation=np.empty((n,2,2,hidden_width),np.float32),
        features=np.empty((n,2,2,hidden_width),np.float32),
        logits=np.empty((n,2,2),np.float32),raw=np.empty((n,2),np.float64),
        threshold=np.empty((n,2),np.float32),output_weights=weights,
        raw_units="Z",threshold_frozen=True,family=FAMILY,latest_fit_maturity=str(cutoff),
        common_count=common_count,threshold_mode=model.normalizer,entity_conditioned=False,
        batch_sections=[common_count,n-common_count],auxiliary_outputs_used=False)
    model.eval()
    with torch.inference_mode():
        for first,last in ((0,common_count),(common_count,n)):
            for start in range(first,last,256):
                stop=min(start+256,last);sample=[x[start:stop] for x in inputs]
                raw,features=model(*sample,return_features=True,include_auxiliary=False)
                result["logits"][start:stop]=raw[...,6:8].numpy()
                result["raw"][start:stop]=regional_point(raw).numpy().astype(np.float64)
                result["threshold"][start:stop]=model.threshold(sample[-1]).numpy()
                for key,value in features.items():
                    if value.dtype != torch.float32:raise ValueError("Float32 cached representations required")
                    result[key][start:stop]=value.numpy()
                if guard is not None:guard.check()
    validate(ds,result,FAMILY)
    np.testing.assert_array_equal(decode_Q(ds,result["raw"],result["threshold"]),expected)
    result["original_common_prediction_bitwise_replayed"]=True
    result["extra_forward_prediction_bitwise_replayed"]=True
    return result
