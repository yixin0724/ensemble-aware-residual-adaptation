"""Recover daily paired training inputs with already fitted preprocessing/B.

This module fits nothing. It reproduces the regional/residual preparation
arithmetic and makes the annual availability boundary explicit. Callers must
verify source hashes and declare the training date interval before calling.
"""
import numpy as np

from .raw_inputs import standardize


def mature_base_years(issue, last_targets):
    """Use the newest fold available for both leads at each issue date.

    last_targets maps integer prediction years to the two last training-target
    dates. A label becomes available two days after its target date. January 1
    may therefore still require the previous year's fitted base.
    """
    issue = np.asarray(issue, dtype='datetime64[D]')
    if issue.ndim != 1 or not len(issue) or np.isnat(issue).any():
        raise ValueError('Expected a nonempty issue-date vector')
    calendar_year = issue.astype('datetime64[Y]').astype(int) + 1970
    selected = np.full(len(issue), -1, dtype=np.int16)
    for year, targets in sorted(last_targets.items()):
        if isinstance(year, bool) or not isinstance(year, int):
            raise ValueError('Fold years must be integers')
        dates = np.asarray(targets, dtype='datetime64[D]')
        if dates.shape != (2,) or np.isnat(dates).any() or np.any(dates >= np.datetime64(f'{year}-01-01')):
            raise ValueError('A before-year fold contains invalid or later labels')
        ready = (year <= calendar_year) & (dates.max()+np.timedelta64(2, 'D') <= issue)
        selected[ready] = year
    if np.any(selected < 0):
        raise ValueError('No mature historical base for some issue dates')
    return selected


def paired_training_inputs(pair, *, issue_start, stop, site_index, topography,
                           original_scale, q90, scalers, base_metadata, baselines):
    """Prepare one basin from cached h=3/9 features and verified B checkpoints."""
    issue, ix1, ix7 = np.intersect1d(pair[0]['issue'], pair[1]['issue'], return_indices=True)
    target = np.column_stack((pair[0]['target_date'][ix1], pair[1]['target_date'][ix7]))
    keep = (issue >= np.datetime64(issue_start)) & (target[:, 1] < np.datetime64(stop))
    issue, target, ix1, ix7 = issue[keep], target[keep], ix1[keep], ix7[keep]
    if not len(issue) or not np.array_equal(target, issue[:, None]+np.array([1, 7]).astype('timedelta64[D]')):
        raise ValueError('Invalid paired target dates')
    context = pair[0]['context'][ix1]
    anchor = pair[0]['anchor'][ix1]
    x = [p['x'][ix] for p, ix in zip(pair, (ix1, ix7))]
    rain = [p['precipitation'][ix] for p, ix in zip(pair, (ix1, ix7))]
    if not (np.array_equal(context, pair[1]['context'][ix7])
            and np.array_equal(anchor, pair[1]['anchor'][ix7])
            and np.array_equal(x[0][:, :35], x[1][:, :35], equal_nan=True)
            and np.array_equal(rain[0], rain[1][:, :4])):
        raise ValueError('The two horizons do not share the declared information')
    y = np.column_stack((pair[0]['target'][ix1], pair[1]['target'][ix7]))
    if not (np.isfinite(y).all() and np.isfinite(anchor).all()
            and np.isfinite(rain[1]).all() and np.all(rain[1] >= 0)):
        raise ValueError('Invalid paired target, anchor or precipitation')
    last = {year: [cp['last_target'] for cp in cps] for year, cps in baselines.items()}
    for year, cps in baselines.items():
        if len(cps) != 2 or any(cp['year'] != year or cp['horizon'] != h for cp, h in zip(cps, (3, 9))):
            raise ValueError('Base checkpoint metadata disagrees with its fold')
    years = mature_base_years(issue, last)
    n = len(issue)
    base = np.empty((n, 2), dtype=float)
    for year in np.unique(years):
        take = np.flatnonzero(years == year)
        for j, cp in enumerate(baselines[int(year)]):
            delta = 0. if cp['model'] is None else cp['scale']*cp['model'].predict(x[j][take, :39])
            base[take, j] = np.maximum(anchor[take]+delta, 0.)
    if not np.isfinite(base).all():
        raise ValueError('Nonfinite historical base prediction')
    original_scale, q90 = np.asarray(original_scale), np.asarray(q90)
    scale = np.tile(np.maximum(original_scale, base_metadata['loss_scale_floor']), (n, 1))
    base_state = np.stack((base/scale, (base-anchor[:, None])/scale, np.log1p(base)), axis=2)
    static = [float(topography['gauge_lat']), float(topography['gauge_lon']),
              *[float(np.log1p(float(topography[k]))) for k in ('elev_mean', 'slope_mean', 'area_gages2')],
              *np.log1p(original_scale)]
    hist = x[0][:, :35]
    raw = dict(state=np.column_stack((hist, np.isfinite(hist).astype(float), np.tile(static, (n, 1)))),
               season=np.stack([v[:, 35:39] for v in x], axis=1),
               summary=np.stack([v[:, 39:45] for v in x], axis=1),
               path1=x[0][:, 39:], path7=x[1][:, 39:])
    result = dict(site_index=np.full(n, site_index, np.int16), context=context.astype(np.int32),
        issue=issue, target_date=target, y=y, anchor=anchor,
        scale=scale, original_scale=np.tile(original_scale, (n, 1)), q90=np.tile(q90, (n, 1)),
        source_index=np.column_stack((ix1, ix7)).astype(np.int32), base=base, base_year=years,
        base_state=standardize(base_state, dict(mean=base_metadata['base_state_mean'], std=base_metadata['base_state_std'])))
    result.update({key: standardize(value, scalers[key]) for key, value in raw.items()})
    return result
