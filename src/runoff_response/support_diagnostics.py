"""Descriptive retention counts for already mature historical residuals.

These counts are not forecasting scores. Overlapping query windows can refer
to the same historical observation many times.
"""
import numpy as np


def event_counts(issue, target_date, site, residual, indices, *, window_days=365):
    issue, target, site, residual, index = map(
        np.asarray, (issue, target_date, site, residual, indices))
    n = len(issue)
    if (issue.shape != (n,) or target.shape != (n, 2) or site.shape != (n,)
            or residual.shape != (n, 2) or index.ndim != 3
            or index.shape[:2] != (n, 2) or index.shape[2] < 2):
        raise ValueError("Expected aligned two-lead rows and a sparse support table")
    if (issue.dtype.kind != "M" or target.dtype.kind != "M"
            or np.isnat(issue).any() or np.isnat(target).any()
            or not np.isfinite(residual).all() or (target <= issue[:, None]).any()):
        raise ValueError("Finite residuals and future target dates are required")
    if (index.dtype.kind != "i" or (index < -1).any() or (index >= n).any()
            or isinstance(window_days, bool) or not isinstance(window_days, int)
            or window_days < 1):
        raise ValueError("Invalid signed sparse indices or window")
    mature = target + np.timedelta64(2, "D")
    window = np.timedelta64(window_days, "D")
    fields = ("available", "kept", "positive_available", "positive_kept",
              "negative_available", "negative_kept")
    result = {name: np.zeros((n, 2), dtype=np.int32) for name in fields}
    for basin in np.unique(site):
        rows = np.flatnonzero(site == basin)
        rows = rows[np.argsort(issue[rows], kind="stable")]
        if (np.diff(issue[rows]) <= np.timedelta64(0, "D")).any():
            raise ValueError("Duplicate basin/issue date")
        for lead in range(2):
            arrivals = mature[rows, lead]
            if (np.diff(arrivals) <= np.timedelta64(0, "D")).any():
                raise ValueError("Target dates must be strictly chronological")
            lo = np.searchsorted(arrivals, issue[rows] - window, side="left")
            hi = np.searchsorted(arrivals, issue[rows], side="right")
            take = index[rows, lead]
            valid = take >= 0
            safe = np.maximum(take, 0)
            chosen_dates = mature[safe, lead]
            if np.any(valid & ((site[safe] != basin)
                              | (chosen_dates < issue[rows, None] - window)
                              | (chosen_dates > issue[rows, None])
                              | (safe == rows[:, None]))):
                raise ValueError("Support violates basin, maturity, or window")
            if np.any(valid[:, 1:] & ~valid[:, :-1]):
                raise ValueError("Padding must follow all retained support")
            if np.any(valid[:, 1:] & (np.diff(chosen_dates, axis=1)
                                      <= np.timedelta64(0, "D"))):
                raise ValueError("Duplicate or out-of-order support date")
            available, kept = hi-lo, valid.sum(axis=1)
            if not np.array_equal(kept, np.minimum(available, index.shape[2])):
                raise ValueError("Sparse table does not retain the declared count")
            result["available"][rows, lead] = available
            result["kept"][rows, lead] = kept
            for direction, event in (("positive", residual[:, lead] > 1),
                                     ("negative", residual[:, lead] < -1)):
                prefix = np.r_[0, np.cumsum(event[rows], dtype=np.int64)]
                result[direction+"_available"][rows, lead] = prefix[hi]-prefix[lo]
                result[direction+"_kept"][rows, lead] = (event[safe] & valid).sum(axis=1)
    return result


def summarize(counts, site, basin_ids):
    """Return basin tables and equal-basin means with explicit denominators."""
    rows = []
    for basin in np.unique(site):
        own = np.asarray(site) == basin
        for j, lead in enumerate((1, 7)):
            row = dict(basin_id=str(basin_ids[int(basin)]), lead=lead, queries=int(own.sum()),
                       empty_queries=int((counts["available"][own, j] == 0).sum()),
                       truncated_queries=int((counts["available"][own, j]
                                              > counts["kept"][own, j]).sum()),
                       mean_available=float(counts["available"][own, j].mean()),
                       mean_kept=float(counts["kept"][own, j].mean()))
            for direction in ("positive", "negative"):
                full = counts[direction+"_available"][own, j]
                kept = counts[direction+"_kept"][own, j]
                eligible = full > 0
                missed = eligible & (kept == 0)
                row[direction] = dict(
                    queries_with_event=int(eligible.sum()),
                    queries_losing_all_events=int(missed.sum()),
                    conditional_loss_rate=float(missed.sum()/eligible.sum()) if eligible.any() else None,
                    loss_rate_all_queries=float(missed.mean()),
                    mean_available=float(full.mean()), mean_kept=float(kept.mean()),
                    available_references=int(full.sum()), kept_references=int(kept.sum()))
            rows.append(row)
    aggregate = {}
    for lead in (1, 7):
        subset = [r for r in rows if r["lead"] == lead]
        record = dict(basins=len(subset), queries=sum(r["queries"] for r in subset),
                      mean_available=float(np.mean([r["mean_available"] for r in subset])),
                      mean_kept=float(np.mean([r["mean_kept"] for r in subset])))
        for direction in ("positive", "negative"):
            stats = [r[direction] for r in subset]
            eligible = [r for r in stats if r["conditional_loss_rate"] is not None]
            record[direction] = dict(
                basins_with_event=len(eligible),
                queries_with_event=sum(r["queries_with_event"] for r in stats),
                queries_losing_all_events=sum(r["queries_losing_all_events"] for r in stats),
                macro_conditional_loss_rate=float(np.mean([r["conditional_loss_rate"] for r in eligible])) if eligible else None,
                macro_loss_rate_all_queries=float(np.mean([r["loss_rate_all_queries"] for r in stats])),
                macro_mean_available=float(np.mean([r["mean_available"] for r in stats])),
                macro_mean_kept=float(np.mean([r["mean_kept"] for r in stats])))
        aggregate[str(lead)] = record
    return rows, aggregate
