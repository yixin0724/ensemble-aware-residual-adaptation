"""Information-matched coordinates for the same mature weather-pair state.

The paired and signed bases are invertible transforms of one another. Their
linear function spaces are equal; this interface does not create information
or establish forecasting benefit. Both bases include the same discrepancy RMS.
"""
import numpy as np

from .mature_weather import WeatherContext, _days


def paired_weather_features(context: WeatherContext, forecast_origins, forecast_precipitation,
                            reference_days, reference_precipitation, *, representation):
    """Return a float64 design matrix and names, in the context's query order.

    Source identity and product/arrival assumptions are verified by the data
    preparation layer. This function looks up only the explicitly recorded
    latest eligible pairs. It never refits the context with later references.
    Unavailable summaries use the same zero placeholders in both bases.
    """
    if representation not in ("paired", "signed"):
        raise ValueError("Choose the explicit paired or signed coordinate basis")
    origins = _days(forecast_origins, "forecast_origins")
    ref_days = _days(reference_days, "reference_days")
    issues = _days(context.issue, "context.issue")
    rain = np.asarray(forecast_precipitation)
    reference = np.asarray(reference_precipitation)
    pos = np.asarray(context.positions)
    if (pos.ndim != 1 or not len(pos) or pos.dtype.kind not in "iu" or (pos < 1).any()
            or len(np.unique(pos)) != len(pos)):
        raise ValueError("Require unique original forecast position labels")
    if rain.ndim != 2 or rain.shape[0] != len(origins) or int(pos.max()) > rain.shape[1]:
        raise ValueError("Forecast array does not match the declared origins and positions")
    if reference.shape != ref_days.shape:
        raise ValueError("Reference rain does not match the declared daily calendar")
    n, k = len(issues), len(pos)
    expected = (n, k)
    names = ("forecast_log_mean", "reference_log_mean", "difference_log_mean", "difference_log_rms",
             "last_log_difference", "effective_weight", "age_days", "available", "usable_pair_count",
             "last_reference_day", "last_forecast_origin")
    if any(np.asarray(getattr(context, name)).shape != expected for name in names):
        raise ValueError("Context fields do not share their query and position identities")
    if np.asarray(context.available).dtype.kind != "b":
        raise ValueError("Context availability must be an explicit boolean mask")
    if (np.any(context.effective_weight < 0) or np.any(context.usable_pair_count < 0)
            or np.any(context.age_days < -1)):
        raise ValueError("Invalid support metadata")

    design = np.zeros((n, k, 9), dtype=np.float64)
    for column, position in enumerate(pos):
        valid = context.available[:, column]
        if not valid.any():
            continue
        query_rows = np.flatnonzero(valid)
        old_ref = context.last_reference_day[valid, column]
        old_origin = context.last_forecast_origin[valid, column]
        if np.isnat(old_ref).any() or np.isnat(old_origin).any():
            raise ValueError("An available context has no recorded last pair identity")
        if not np.array_equal(old_ref, old_origin + np.timedelta64(int(position) - 1, "D")):
            raise ValueError("Recorded reference and forecast position do not match")
        oi, ri = np.searchsorted(origins, old_origin.astype("datetime64[D]").astype(int)), np.searchsorted(
            ref_days, old_ref.astype("datetime64[D]").astype(int))
        if (oi >= len(origins)).any() or (ri >= len(ref_days)).any():
            raise ValueError("The recorded last pair is absent from the supplied archive")
        if (not np.array_equal(origins[oi], old_origin.astype("datetime64[D]").astype(int))
                or not np.array_equal(ref_days[ri], old_ref.astype("datetime64[D]").astype(int))):
            raise ValueError("The recorded last pair is absent from the supplied calendar")
        f, p = rain[oi, int(position) - 1].astype(np.float64), reference[ri].astype(np.float64)
        if not np.isfinite(f).all() or not np.isfinite(p).all() or (f < 0).any() or (p < 0).any():
            raise ValueError("The recorded available pair has invalid physical rain")
        f, p = np.log1p(f), np.log1p(p)
        mf, mp, me, rms, le = (getattr(context, name)[valid, column] for name in names[:5])
        np.testing.assert_allclose(mp - mf, me, rtol=1e-10, atol=1e-11,
                                   err_msg="Paired means and signed mean do not describe the same information")
        np.testing.assert_allclose(p - f, le, rtol=1e-10, atol=1e-11,
                                   err_msg="Latest raw pair differs from the saved context")
        # Derive the signed coordinates from the very same paired table. The
        # independently accumulated signed mean and last difference above are
        # checks, not a second numerical feature-construction path.
        values = np.column_stack((mf, mp, f, p, rms)) if representation == "paired" else np.column_stack((mf, mp - mf, f, p - f, rms))
        if not np.isfinite(values).all() or (rms < 0).any():
            raise ValueError("Nonfinite weather features or invalid discrepancy RMS")
        design[query_rows, column, :5] = values
    design[:, :, 5] = np.log1p(context.effective_weight)
    design[:, :, 6] = np.log1p(context.usable_pair_count)
    design[:, :, 7] = np.log1p(np.maximum(context.age_days, 0))
    design[:, :, 8] = context.available
    if not np.isfinite(design).all():
        raise ValueError("Nonfinite support metadata")
    suffixes = (("mean_f", "mean_p", "last_f", "last_p", "rms_signed_difference") if representation == "paired"
                else ("mean_f", "mean_signed_difference", "last_f", "last_signed_difference", "rms_signed_difference"))
    suffixes += ("log_weight", "log_pair_count", "log_age", "available")
    columns = [f"weather_j{int(position)}_{name}" for position in pos for name in suffixes]
    return design.reshape(n, k * 9), columns
