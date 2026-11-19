"""Construct paired forecast cases for a declared new daily-data cohort.

Uses the already verified feature arithmetic. This module neither acquires
data nor fits normalizers or models. The caller must authorize the date range
before loading observation values and retain the source/product provenance.
"""
import numpy as np

from .raw_inputs import forecast_features


def paired_forecast_cases(panel, weather_dates, precipitation, *, issue_start,
                          target_stop, context_length=128):
    """Return h=3/9 cases on identical finite anchor/target/weather rows.

    The virtual issue is the weather origin plus one day; observed history
    ends one day before that origin. Weather has at least ten forecast days.
    Both targets must precede target_stop. Missing historical drivers remain
    missing for the downstream training-only preprocessing to handle.
    """
    if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length < 30:
        raise ValueError("At least thirty historical calendar days are required")
    dates = np.asarray(panel["dates"], dtype="datetime64[D]")
    origin = np.asarray(weather_dates, dtype="datetime64[D]")
    rain = np.asarray(precipitation)
    start, stop = np.datetime64(issue_start, "D"), np.datetime64(target_stop, "D")
    if np.isnat(start) or np.isnat(stop) or start >= stop:
        raise ValueError("Invalid requested issue/target interval")
    if dates.ndim != 1 or not len(dates) or np.isnat(dates).any() or np.any(np.diff(dates) != np.timedelta64(1,"D")):
        raise ValueError("Observed panel requires a consecutive daily calendar")
    if origin.ndim != 1 or not len(origin) or np.isnat(origin).any() or np.any(np.diff(origin) <= np.timedelta64(0,"D")):
        raise ValueError("Forecast origin dates must be unique and increasing")
    if rain.ndim != 2 or rain.shape[0] != len(origin) or rain.shape[1] < 10:
        raise ValueError("Expected at least ten aligned forecast precipitation days")
    q = np.asarray(panel["Q"])
    if q.shape != dates.shape or any(np.asarray(panel[k]).shape != dates.shape for k in ("P","T")):
        raise ValueError("Q/P/T must match the daily calendar")
    issue = origin + np.timedelta64(1,"D")
    context = np.searchsorted(dates, issue-np.timedelta64(2,"D"))
    scope = ((issue >= start) & (issue+np.timedelta64(7,"D") < stop)
             & (context >= context_length-1) & (context+9 < len(dates)))
    origin, issue, context, rain = origin[scope], issue[scope], context[scope], rain[scope,:10].astype(float)
    if not len(context) or not np.array_equal(dates[context]+np.timedelta64(2,"D"),issue):
        raise ValueError("No aligned forecast cases in the declared calendar interval")
    # The numerical target lookup follows the declared date filtering above.
    target = q[context[:,None]+np.array([3,9])]
    anchor = q[context]
    weather_valid = np.isfinite(rain).all(axis=1) & (rain >= 0).all(axis=1)
    valid = np.isfinite(anchor) & (anchor >= 0) & np.isfinite(target).all(axis=1) & (target >= 0).all(axis=1) & weather_valid
    audit = dict(calendar_origins=len(context), valid_paired_origins=int(valid.sum()),
        invalid_anchor=int((~np.isfinite(anchor) | (anchor < 0)).sum()),
        invalid_target_by_lead=(~np.isfinite(target) | (target < 0)).sum(axis=0).tolist(),
        invalid_weather=int((~weather_valid).sum()), excluded_union=int((~valid).sum()),
        issue_start=str(start), target_stop_exclusive=str(stop), context_length=context_length)
    if not valid.any():
        raise ValueError("No finite paired targets, observed anchors and forecast prefixes")
    origin, issue, context, rain, target, anchor = [v[valid] for v in (origin,issue,context,rain,target,anchor)]
    pair=[]
    for j,h in enumerate((3,9)):
        prefix=rain[:,:h+1]
        pair.append(dict(x=forecast_features(panel,h,context,prefix), target=target[:,j], anchor=anchor.copy(),
            context=context.copy(), issue=issue.copy(), forecast_origin=origin.copy(),
            target_date=dates[context+h], precipitation=prefix.copy()))
    if not np.array_equal(pair[0]["x"][:,:35],pair[1]["x"][:,:35],equal_nan=True):
        raise AssertionError("Historical features differ between paired horizons")
    return pair,audit
