"""Fixed-reference diagnostics, not a trainable combiner or a forecast method."""
import numpy as np


HINTS = ("zero", "last_gradient", "last_error_transport", "mean_error_transport")


def stream(issue, maturity, forecasts, y, scale, observed, scoreable):
    """Diagnose one basin/lead; inputs contain actual publications only.

    Hints use labels at or before their maturity. The separate diagnostic target
    intentionally uses later labels and must never become an algorithm input.
    """
    n, members = forecasts.shape
    if any(value.shape != (n,) for value in (issue, maturity, y, scale, observed, scoreable)):
        raise ValueError("Each call requires one-dimensional fields for one basin and lead")
    if members != 3 or n == 0 or not np.all(np.diff(issue).astype(int) > 0):
        raise ValueError("Expected three members and unique chronological publications")
    delay = (maturity - issue).astype(int)
    if not np.all(delay == delay[0]) or delay[0] not in (3, 9):
        raise ValueError("The declared 3/9-day maturity contract changed")
    if (not np.isfinite(forecasts).all() or not np.isfinite(scale).all() or
            np.any(scale <= 0) or np.any(observed & ~np.isfinite(y)) or
            np.any(scoreable & ~observed)):
        raise ValueError("Invalid publication, scale, or observation support")
    point = forecasts.mean(1)
    contrast = (forecasts - point[:, None]) / scale[:, None]
    error = np.where(observed, (point - y) / scale, 0.)
    gradient = 2. * error[:, None] * contrast
    first = np.searchsorted(issue, issue - np.timedelta64(int(delay[0]), "D"), side="right")

    def pending_sum(values):
        cumulative = np.concatenate((np.zeros((1, *values.shape[1:]), dtype=values.dtype),
                                     np.cumsum(values, axis=0)), axis=0)
        return cumulative[np.arange(n) + 1] - cumulative[first]

    count = np.arange(n) + 1 - first
    difference = pending_sum(contrast)
    released = np.flatnonzero(observed)
    latest = np.full(n, -1, dtype=np.int64)
    last_gradient = np.zeros((n, members))
    last_error, mean_error = np.zeros(n), np.zeros(n)
    latest_maturity = np.full(n, np.datetime64("NaT", "D"))
    if len(released):
        positions = np.searchsorted(maturity[released], issue, side="right") - 1
        available = positions >= 0
        latest[available] = released[positions[available]]
        if np.any(maturity[latest[available]] > issue[available]):
            raise AssertionError("A hint observed a label before its maturity")
        if np.any(latest[available] >= first[available]):
            raise AssertionError("A pending label entered the released history")
        last_gradient[available] = gradient[latest[available]]
        last_error[available] = error[latest[available]]
        cumulative_error = np.cumsum(error[released])
        mean_error[available] = cumulative_error[positions[available]] / (positions[available] + 1)
        latest_maturity[available] = maturity[latest[available]]
    hints = np.stack((np.zeros_like(gradient), count[:, None] * last_gradient,
        2. * last_error[:, None] * difference, 2. * mean_error[:, None] * difference), axis=1)
    valid = pending_sum((~scoreable).astype(np.int64)) == 0
    target = pending_sum(gradient)
    target[~valid] = np.nan
    return dict(point=point, contrast=contrast, gradient=gradient, error=error,
        hints=hints, target=target, scoreable=valid, pending_count=count,
        first_pending=first, latest_released=latest, latest_maturity=latest_maturity)


def explicit_replay(issue, maturity, forecasts, y, scale, observed, scoreable):
    """Independent daily release and summation for short real-input checks."""
    n, members = forecasts.shape
    hints, target = np.zeros((n, len(HINTS), members)), np.full((n, members), np.nan)
    counts, valid = [], []

    def row(k):
        p = sum(float(x) for x in forecasts[k]) / members
        errors = (forecasts[k] - y[k]) / scale[k]
        full = 2. * ((p - y[k]) / scale[k]) * errors
        return (p - y[k]) / scale[k], full - full.mean()

    for t, day in enumerate(issue):
        past = [k for k in range(t + 1) if observed[k] and maturity[k] <= day]
        pending = [k for k in range(t + 1) if maturity[k] > day]
        counts.append(len(pending))
        complete = all(bool(scoreable[k]) for k in pending)
        valid.append(complete)
        if past:
            e, g = row(past[-1])
            differences = sum((forecasts[k] - forecasts[k].mean()) / scale[k] for k in pending)
            hints[t, 1] = len(pending) * g
            hints[t, 2] = 2. * e * differences
            hints[t, 3] = 2. * (sum(row(k)[0] for k in past) / len(past)) * differences
        if complete:
            target[t] = sum(row(k)[1] for k in pending)
    return dict(hints=hints, target=target, pending_count=np.asarray(counts), scoreable=np.asarray(valid))
