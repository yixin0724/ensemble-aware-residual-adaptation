"""Re-encode fixed donor rows without refitting their baseline or scalers.

Callers establish file provenance and permitted calendars before invoking these
array functions. Raw observations supply missingness; standardized zeros are
never inverted into observations. The old encoding must be reproduced exactly.
"""
import numpy as np

from .raw_inputs import forecast_features, standardize


FEATURES = ("state", "season", "summary", "path1", "path7")


def encode_fixed_rows(ds, panel, precipitation, topography, scalers, response):
    """Encode the caller's fixed rows, keeping B and per-site original sigma."""
    n = len(ds["issue"])
    dates = np.asarray(panel["dates"], dtype="datetime64[D]")
    if not n or np.any(np.diff(dates) != np.timedelta64(1, "D")):
        raise ValueError("Nonempty rows and a consecutive daily panel are required")
    context = np.searchsorted(dates, ds["issue"]-np.timedelta64(2, "D"))
    if context.min() < 127 or context.max()+9 >= len(dates):
        raise ValueError("Fixed rows exceed the 128-day/history-target calendar")
    np.testing.assert_array_equal(dates[context]+np.timedelta64(2, "D"), ds["issue"])
    np.testing.assert_array_equal(ds["target_date"], ds["issue"][:, None]+np.array([1, 7], dtype="timedelta64[D]"))
    np.testing.assert_array_equal(ds["y"], panel["Q"][context[:, None]+np.array([3, 9])])
    np.testing.assert_array_equal(ds["anchor"], panel["Q"][context])
    if precipitation.shape != (n, 10) or not np.isfinite(precipitation).all() or (precipitation < 0).any():
        raise ValueError("Require the already accepted, fixed-origin ten-day prefix")
    sigma = ds["original_scale"][0]
    np.testing.assert_array_equal(ds["original_scale"], np.broadcast_to(sigma, (n, 2)))
    x = [forecast_features(panel, h, context, precipitation[:, :h+1]) for h in (3, 9)]
    np.testing.assert_array_equal(x[0][:, :35], x[1][:, :35])
    static = [float(topography["gauge_lat"]), float(topography["gauge_lon"]),
        *[float(np.log1p(float(topography[k]))) for k in ("elev_mean", "slope_mean", "area_gages2")],
        *np.log1p(sigma)]
    hist = x[0][:, :35]
    raw = dict(state=np.column_stack((hist, np.isfinite(hist).astype(float), np.tile(static, (n, 1)))),
        season=np.stack([v[:, 35:39] for v in x], axis=1),
        summary=np.stack([v[:, 39:45] for v in x], axis=1), path1=x[0][:, 39:], path7=x[1][:, 39:])
    scale = np.maximum(ds["original_scale"], response["loss_scale_floor"])
    base = ds["base"]
    base_state = np.stack((base/scale, (base-ds["anchor"][:, None])/scale, np.log1p(base)), axis=2)
    encoded = {k:standardize(v, scalers[k]) for k, v in raw.items()}
    encoded.update(scale=scale, base_state=standardize(base_state,
        dict(mean=response["base_state_mean"], std=response["base_state_std"])))
    return encoded, dict(rows=n, missing_history_values=int((~np.isfinite(hist)).sum()),
        raw_history_mask=np.isfinite(hist), context=context.astype(np.int32))


def reencode_donor(ds, panel, precipitation, topography, old_scalers, old_response,
                   common_scalers, common_response):
    old, checks = encode_fixed_rows(ds, panel, precipitation, topography, old_scalers, old_response)
    for key, value in old.items():
        np.testing.assert_array_equal(value, ds[key], err_msg=f"Original donor {key} did not replay")
    new, new_checks = encode_fixed_rows(ds, panel, precipitation, topography, common_scalers, common_response)
    np.testing.assert_array_equal(checks.pop("raw_history_mask"), new_checks["raw_history_mask"])
    result = dict(ds)
    result.update(new)
    checks.update(original_feature_and_base_state_fields_exact=len(old), raw_missingness_preserved=True)
    return result, checks


def convert_auxiliary_units(scale_info, old_scale, new_scale, y, base):
    """Convert cached float32 (a,m), with an explicit rounding-error audit."""
    n = len(old_scale)
    if (scale_info.shape != (n, 2, 2) or scale_info.dtype != np.float32
            or old_scale.shape != new_scale.shape or old_scale.shape != (n, 2)
            or not np.isfinite(scale_info).all() or (scale_info <= 0).any()
            or not np.isfinite(old_scale).all() or not np.isfinite(new_scale).all()
            or (old_scale <= 0).any() or (new_scale <= 0).any()):
        raise ValueError("Invalid cached positive auxiliary inputs or loss scales")
    ratio = old_scale/new_scale
    converted = (scale_info.astype(np.float64)*ratio[..., None]).astype(np.float32)
    old_physical = old_scale[..., None]*scale_info.astype(np.float64)
    new_physical = new_scale[..., None]*converted.astype(np.float64)
    rel = np.abs(new_physical-old_physical)/old_physical
    if float(rel.max()) > 2*np.finfo(np.float32).eps:
        raise ValueError("Auxiliary unit conversion changes the physical scale beyond rounding")
    # Match the actual float32 training target and division, not an ideal real Z.
    old_z = ((y-base)/old_scale).astype(np.float32)/scale_info[..., 0]
    new_z = ((y-base)/new_scale).astype(np.float32)/converted[..., 0]
    np.testing.assert_allclose(new_z, old_z, rtol=4*np.finfo(np.float32).eps, atol=4*np.finfo(np.float32).eps)
    classify = lambda z: (z > 1).astype(np.int8)-(z < -1).astype(np.int8)
    changed = classify(old_z) != classify(new_z)
    if np.any(changed & (np.abs(np.abs(old_z)-1) > 8*np.finfo(np.float32).eps)):
        raise ValueError("Residual class changed beyond a float32 boundary neighborhood")
    return converted, dict(rows=n, scale_changed_rows=int(np.any(old_scale != new_scale, axis=1).sum()),
        ratio_min=float(ratio.min()), ratio_max=float(ratio.max()),
        physical_scale_max_absolute_difference=float(np.abs(old_physical-new_physical).max()),
        physical_scale_max_relative_difference=float(rel.max()),
        training_Z_max_absolute_difference=float(np.abs(old_z-new_z).max()),
        changed_class_by_lead=changed.sum(axis=0).tolist(),
        semantics="cached float32 a,m promoted to float64; ratio multiply; one final float32 rounding")
