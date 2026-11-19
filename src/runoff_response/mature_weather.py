"""Issue-time contexts from explicitly paired archived rain and reference rain.

This is data preparation, not a rainfall correction or runoff predictor. Dates
follow the declared retrospective proxy: position j has valid day origin+j-1,
the forecast is available at origin+1, and a reference at valid_day+delay.
No runoff target or target-validity mask is accepted by this module.
"""
from dataclasses import dataclass
import math

import numpy as np


def _days(values, name):
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind != "M" or not len(values):
        raise ValueError(f"{name} must be a nonempty one-dimensional date array")
    if np.isnat(values).any():
        raise ValueError(f"{name} contains NaT")
    days = values.astype("datetime64[D]")
    if not np.array_equal(values, days):
        raise ValueError(f"{name} must contain whole days, not intraday times")
    if np.any(np.diff(days) <= np.timedelta64(0, "D")):
        raise ValueError(f"{name} must be unique and increasing")
    return days.astype(np.int64)


def _nonnegative_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


@dataclass(frozen=True)
class WeatherContext:
    """Rows correspond exactly to requested issue dates; columns to positions.

    ``effective_weight`` is a decayed sum of valid pairs, not an independent
    sample-size estimate. Multiple positions reuse the same reference day.
    ``age_days`` counts days since that pair's reference release, including any
    extra waiting in a delayed-support control; -1 denotes no usable pair.
    """

    issue: np.ndarray
    positions: np.ndarray
    forecast_log_mean: np.ndarray
    reference_log_mean: np.ndarray
    difference_log_mean: np.ndarray
    difference_log_rms: np.ndarray
    last_log_difference: np.ndarray
    effective_weight: np.ndarray
    age_days: np.ndarray
    available: np.ndarray
    usable_pair_count: np.ndarray
    last_reference_day: np.ndarray
    last_forecast_origin: np.ndarray


def mature_weather_context(
    forecast_origins,
    forecast_precipitation,
    reference_days,
    reference_precipitation,
    issue_days,
    *,
    positions,
    half_life_days,
    reference_delay_days=2,
    forecast_delivery_days=1,
    extra_delay_days=None,
    check=None,
):
    """Build one basin's causal, exponentially weighted paired-history state.

    Rain is in physical nonnegative units; the stored summaries use log1p.
    Forecast columns are positions 1..J, not selected-column ordinal numbers.
    ``extra_delay_days`` optionally delays each position's support admission.
    Weights still decay from reference release, so a support restriction does
    not rejuvenate old information. A Q-maturity timing control for lead h can
    use max(h+2-j, 0); it does not reproduce Q validity or a prior Q archive.

    Each missing pair is skipped independently. No query is removed, and no
    value after its release can affect an earlier query. This function does
    not infer actual product arrival times from date coordinates.
    """
    origins = _days(forecast_origins, "forecast_origins")
    refs = _days(reference_days, "reference_days")
    issues = _days(issue_days, "issue_days")
    rain = np.asarray(forecast_precipitation)
    reference = np.asarray(reference_precipitation)
    if rain.ndim != 2 or rain.shape[0] != len(origins) or rain.dtype.kind not in "fiu":
        raise ValueError("Forecast rain must have origin rows and numerical position columns")
    if reference.shape != refs.shape or reference.dtype.kind not in "fiu":
        raise ValueError("Reference rain must align with its numerical daily calendar")
    pos = np.asarray(positions)
    if (pos.ndim != 1 or not len(pos) or pos.dtype.kind not in "iu"
            or (pos < 1).any() or (pos > rain.shape[1]).any()
            or len(np.unique(pos)) != len(pos)):
        raise ValueError("Positions must be unique positive column labels within the forecast archive")
    pos = pos.astype(np.int64)
    delay = _nonnegative_integer(reference_delay_days, "reference_delay_days")
    delivery = _nonnegative_integer(forecast_delivery_days, "forecast_delivery_days")
    if not isinstance(half_life_days, (int, float, np.integer, np.floating)) or isinstance(half_life_days, (bool, np.bool_)):
        raise ValueError("half_life_days must be a positive finite number")
    half_life = float(half_life_days)
    if not math.isfinite(half_life) or half_life <= 0:
        raise ValueError("half_life_days must be a positive finite number")
    if extra_delay_days is None:
        extra = np.zeros(len(pos), dtype=np.int64)
    else:
        extra = np.asarray(extra_delay_days)
        if extra.shape != pos.shape or extra.dtype.kind not in "iu" or (extra < 0).any():
            raise ValueError("extra_delay_days must have one nonnegative integer per position")
        extra = extra.astype(np.int64)

    shape = (len(issues), len(pos))
    outputs = {name: np.zeros(shape, dtype=np.float64) for name in (
        "forecast_log_mean", "reference_log_mean", "difference_log_mean",
        "difference_log_rms", "last_log_difference", "effective_weight",
    )}
    age = np.full(shape, -1, dtype=np.int64)
    available = np.zeros(shape, dtype=bool)
    pair_counts = np.zeros(shape, dtype=np.int64)
    last_reference = np.full(shape, np.datetime64("NaT", "D"), dtype="datetime64[D]")
    last_origin = last_reference.copy()

    # Only reference rows that can be admitted before the last query are read.
    for column, position in enumerate(pos):
        valid_day = refs
        expected_origin = valid_day - int(position) + 1
        reference_release = valid_day + delay
        admission = np.maximum(reference_release, expected_origin + delivery) + extra[column]
        candidates = np.flatnonzero(admission <= issues[-1])
        at = np.searchsorted(origins, expected_origin[candidates])
        inside = at < len(origins)
        matched = np.zeros(len(candidates), dtype=bool)
        matched[inside] = origins[at[inside]] == expected_origin[candidates[inside]]
        candidates, at = candidates[matched], at[matched]
        f = rain[at, int(position) - 1].astype(np.float64)
        p = reference[candidates].astype(np.float64)
        finite = np.isfinite(f) & np.isfinite(p)
        if ((f[finite] < 0) | (p[finite] < 0)).any():
            raise ValueError("Negative rain in an eligible matched pair")
        candidates = candidates[finite]
        f, p = np.log1p(f[finite]), np.log1p(p[finite])
        difference = p - f
        arrivals = admission[candidates]
        releases = reference_release[candidates]
        valid_day = refs[candidates]
        expected_origin = expected_origin[candidates]
        # Each column has at most one pair per reference day, in event order.
        cursor = 0
        weight = sf = sp = se = se2 = 0.0
        clock = int(issues[0]) if not len(arrivals) else min(int(issues[0]), int(arrivals[0]))
        seen = 0
        for row, now in enumerate(issues):
            now = int(now)
            while cursor < len(arrivals) and arrivals[cursor] <= now:
                arrival = int(arrivals[cursor])
                decay = math.exp2(-(arrival - clock) / half_life)
                weight *= decay
                sf *= decay
                sp *= decay
                se *= decay
                se2 *= decay
                admitted_weight = math.exp2(-(arrival - int(releases[cursor])) / half_life)
                weight += admitted_weight
                sf += admitted_weight * f[cursor]
                sp += admitted_weight * p[cursor]
                se += admitted_weight * difference[cursor]
                se2 += admitted_weight * difference[cursor] ** 2
                clock = arrival
                cursor += 1
                seen += 1
            decay = math.exp2(-(now - clock) / half_life)
            weight *= decay
            sf *= decay
            sp *= decay
            se *= decay
            se2 *= decay
            clock = now
            outputs["effective_weight"][row, column] = weight
            pair_counts[row, column] = seen
            if seen:
                last = cursor - 1
                age[row, column] = now - int(releases[last])
                last_reference[row, column] = np.datetime64(int(valid_day[last]), "D")
                last_origin[row, column] = np.datetime64(int(expected_origin[last]), "D")
                outputs["last_log_difference"][row, column] = difference[last]
            if weight > np.finfo(np.float64).tiny:
                available[row, column] = True
                outputs["forecast_log_mean"][row, column] = sf / weight
                outputs["reference_log_mean"][row, column] = sp / weight
                outputs["difference_log_mean"][row, column] = se / weight
                outputs["difference_log_rms"][row, column] = math.sqrt(max(0.0, se2 / weight))
            if check is not None and row % 1024 == 0:
                check()
    return WeatherContext(
        issue=issues.astype("datetime64[D]"), positions=pos.copy(),
        **outputs, age_days=age, available=available, usable_pair_count=pair_counts,
        last_reference_day=last_reference, last_forecast_origin=last_origin,
    )
