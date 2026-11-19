"""DORM+ q=2 on a daily, masked stream; see the official-implementation audit.

Each branch uses gradients of its own published actions. Missing publications
are virtual zero-loss rounds; labels absent at maturity are permanently masked.
"""
import numpy as np

from .independent_feedback import validate_calendar

BRANCHES = ("zero", "recent", "calibrated")


def normalize(state):
    total = state.sum(axis=-1, keepdims=True)
    return np.divide(state, total, out=np.full_like(state, 1. / state.shape[-1]), where=total > 0)


def aggregate(ds, forecasts, alpha, *, guard=None, record_daily=False):
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    days = np.arange(issue.min(), issue.max() + np.timedelta64(1, "D"))
    mask, _, maturity, _, _ = validate_calendar(ds, ds["input_available"], days)
    f = np.asarray(forecasts, dtype=np.float64)
    scale = np.asarray(ds["scale"], dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    if (f.shape != (*mask.shape, 3) or not np.isfinite(f[mask]).all() or
            np.any(f[mask] < 0) or not np.isnan(f[~mask]).all() or
            scale.shape != mask.shape or not np.isfinite(scale).all() or np.any(scale <= 0) or
            alpha.shape != (2,) or not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1))):
        raise ValueError("Expected three issued members, positive legal scales and two past-period coefficients")
    site = np.asarray(ds["site_index"])
    if site.shape != issue.shape or not np.issubdtype(site.dtype, np.integer) or np.any(site < 0):
        raise ValueError("Expected nonnegative integer basin indices")
    basins = int(site.max()) + 1
    offset = (issue - days[0]).astype(int)
    cells = offset * basins + site
    if len(np.unique(cells)) != len(cells):
        raise ValueError("At most one source row per basin and issue date")
    grid = np.full((len(days), basins), -1, dtype=np.int64)
    grid[offset, site] = np.arange(len(issue))
    shape = (len(issue), 2, len(BRANCHES), 3)
    weights = np.full(shape, np.nan)
    gradient = np.full(shape, np.nan)
    regret = np.full(shape, np.nan)
    hints = np.full(shape, np.nan)
    prediction = np.full(shape[:-1], np.nan)
    state = np.zeros((basins, 2, len(BRANCHES), 3))
    last_weights = np.full_like(state, 1. / 3)
    last_gradient = np.zeros_like(state)
    last_hint = np.zeros_like(state)
    latest = np.full((basins, 2), np.datetime64("NaT", "D"))
    latest_at_issue = np.full(mask.shape, np.datetime64("NaT", "D"))
    feedback_closed = np.zeros(mask.shape, dtype=bool)
    released = np.zeros(2, dtype=np.int64)
    missing_at_maturity = np.zeros(2, dtype=np.int64)
    branch_alpha = np.array([[0., 1., a] for a in alpha])
    states = []
    for t, day in enumerate(days):
        for j, delay in enumerate((3, 9)):
            increment = np.zeros((basins, len(BRANCHES), 3))
            if t >= delay:
                previous_rows = grid[t - delay]
                available_sites = np.flatnonzero(previous_rows >= 0)
                available_sites = available_sites[mask[previous_rows[available_sites], j]]
                old = previous_rows[available_sites]
                valid = ds["observation_valid"][old, j]
                feedback_closed[old, j] = True
                gradient[old[~valid], j] = 0.
                regret[old[~valid], j] = 0.
                missing_at_maturity[j] += int((~valid).sum())
                current_sites, old = available_sites[valid], old[valid]
                if len(old):
                    if not np.all(maturity[old, j] == day):
                        raise AssertionError("The actual feedback calendar changed")
                    own_weights = weights[old, j]
                    own_point = prediction[old, j]
                    error = (own_point - ds["y"][old, j, None]) / scale[old, j, None]
                    contrast = (f[old, j] - f[old, j].mean(axis=-1, keepdims=True)) / scale[old, j, None]
                    g = 2. * error[:, :, None] * contrast[:, None, :]
                    r = np.sum(own_weights * g, axis=-1, keepdims=True) - g
                    if not np.isfinite(g).all() or not np.isfinite(r).all():
                        raise FloatingPointError("Invalid gradient at a matured published action")
                    gradient[old, j], regret[old, j] = g, r
                    increment[current_sites] = r
                    last_gradient[current_sites, j] = g
                    latest[current_sites, j] = day
                    released[j] += len(old)
            weight_sum = np.zeros((basins, len(BRANCHES), 3))
            pending_count = np.zeros(basins, dtype=np.int64)
            for lag in range(1, delay):
                if t < lag:
                    continue
                previous_rows = grid[t - lag]
                pending_sites = np.flatnonzero(previous_rows >= 0)
                pending_sites = pending_sites[mask[previous_rows[pending_sites], j]]
                old = previous_rows[pending_sites]
                weight_sum[pending_sites] += weights[old, j]
                pending_count[pending_sites] += 1
            current_rows = grid[t]
            publishing = np.flatnonzero(current_rows >= 0)
            publishing = publishing[mask[current_rows[publishing], j]]
            rows = current_rows[publishing]
            weight_sum[publishing] += last_weights[publishing, j]
            pending_count[publishing] += 1
            g = last_gradient[:, j]
            hint = (np.sum(weight_sum * g, axis=-1, keepdims=True) -
                    pending_count[:, None, None] * g) * branch_alpha[j, None, :, None]
            state[:, j] = np.maximum(0., state[:, j] + increment + hint - last_hint[:, j])
            w = normalize(state[:, j])
            if not np.isfinite(state[:, j]).all() or not np.allclose(w.sum(-1), 1., atol=1e-12, rtol=0):
                raise FloatingPointError("Invalid nonnegative state or simplex weights")
            weights[rows, j] = w[publishing]
            prediction[rows, j] = np.einsum("nvk,nk->nv", w[publishing], f[rows, j])
            hints[rows, j] = hint[publishing]
            latest_at_issue[rows, j] = latest[publishing, j]
            last_weights[:, j], last_hint[:, j] = w, hint
        if record_daily:
            states.append(state.copy())
        if guard is not None and t % 32 == 0:
            guard.check()
    if (not np.isfinite(prediction[mask]).all() or np.any(prediction[mask] < 0) or
            not np.isnan(prediction[~mask]).all()):
        raise AssertionError("Publication support changed")
    result = dict(prediction=prediction, weights=weights, gradient_at_maturity=gradient,
        regret_at_maturity=regret, hints_at_publication=hints, latest_feedback_at_publication=latest_at_issue,
        feedback_closed_at_nominal_maturity=feedback_closed,
        final_state=state, final_shadow_weights=last_weights, final_hint=last_hint,
        contract=dict(calendar_days=len(days), branches=BRANCHES, past_period_alpha=alpha.tolist(),
            issued_rows_by_lead=mask.sum(0).tolist(), released_valid_rows_by_lead=released.tolist(),
            masked_losses_at_maturity=missing_at_maturity.tolist(), daily_zero_loss_for_no_publication=True,
            permanently_masked_missing_labels=True, own_published_gradients=True,
            current_hint_uses_previous_calendar_day_weights=True, independent_leads=True))
    if record_daily:
        result["daily_internal_state"] = np.stack(states)
    return result


def explicit_replay(ds, forecasts, alpha):
    """Small-stream reference: separate dictionaries and full (unprojected) gradients."""
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    days = np.arange(issue.min(), issue.max() + np.timedelta64(1, "D"))
    prediction = np.full((len(issue), 2, len(BRANCHES)), np.nan)
    weights = np.full((len(issue), 2, len(BRANCHES), 3), np.nan)
    for site in np.unique(ds["site_index"]):
        rows = np.flatnonzero(ds["site_index"] == site)
        lookup = {int(issue[row].astype(int)): int(row) for row in rows}
        for j, delay in enumerate((3, 9)):
            for branch, coefficient in enumerate((0., 1., float(alpha[j]))):
                state, previous_hint, latest_gradient = np.zeros(3), np.zeros(3), np.zeros(3)
                previous_play = np.ones(3) / 3
                actions = {}
                for date in days.astype(int):
                    release = lookup.get(int(date - delay))
                    increment = np.zeros(3)
                    if (release is not None and ds["input_available"][release, j] and
                            ds["observation_valid"][release, j]):
                        old_w = actions[int(date - delay)]
                        member_error = (forecasts[release, j] - ds["y"][release, j]) / ds["scale"][release, j]
                        latest_gradient = 2. * member_error * float(member_error @ old_w)
                        increment = float(latest_gradient @ old_w) - latest_gradient
                    current = lookup.get(int(date))
                    publishes = current is not None and ds["input_available"][current, j]
                    hint = np.zeros(3)
                    for pending in range(int(date - delay + 1), int(date)):
                        if pending in actions:
                            hint += coefficient * (float(latest_gradient @ actions[pending]) - latest_gradient)
                    if publishes:
                        hint += coefficient * (float(latest_gradient @ previous_play) - latest_gradient)
                    state = np.maximum(0., state + increment + hint - previous_hint)
                    play = state / state.sum() if state.sum() > 0 else np.ones(3) / 3
                    if publishes:
                        prediction[current, j, branch] = float(forecasts[current, j] @ play)
                        weights[current, j, branch] = play
                        actions[int(date)] = play.copy()
                    previous_play, previous_hint = play, hint
    return dict(prediction=prediction, weights=weights)
