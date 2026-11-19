"""Delayed, local moment adaptation of fixed runoff forecast components.

Weighted Brier risk, ridge regression, and probability projection are existing
tools. This module defines a bounded research adaptation; it does not assume
pure label shift or claim dynamic regret or calibration guarantees.
"""
from dataclasses import dataclass
import math

import numpy as np

KINDS = ('probability', 'cost_probability', 'observed_contribution',
         'total_scale', 'affine')


@dataclass(frozen=True)
class AdaptationSpec:
    kind: str
    half_life_days: float = 90.
    prior_support: float = 64.

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError('Unknown adaptation risk')
        for value in (self.half_life_days, self.prior_support):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Finite positive decay and prior support required')


def ridge_multiplier(numerator, denominator, count, prior_support):
    """Exact diagonal ridge solution, with identity when no feature support."""
    numerator, denominator, count = np.broadcast_arrays(
        np.asarray(numerator, float), np.asarray(denominator, float), np.asarray(count, float))
    if np.any(denominator < 0) or np.any(count < 0):
        raise ValueError('Negative empirical support')
    result = np.ones_like(numerator)
    valid = (denominator > 0) & (count > 0)
    raw = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=valid)
    result[valid] = (prior_support + count[valid] * raw[valid]) / (prior_support + count[valid])
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite moment multiplier')
    return result


def project_tail_probabilities(values, metric=None):
    """Diagonal-metric projection of nonnegative pairs onto the 2-simplex.

The third category has probability 1 minus the pair's sum. The input pairs
are nonnegative because the component risks have nonnegative cross-moments.
"""
    values = np.asarray(values, float)
    if values.shape[-1] != 2 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Finite nonnegative tail probability pairs required')
    result = values.copy()
    weight = np.ones_like(values) if metric is None else np.broadcast_to(np.asarray(metric, float), values.shape)
    if not np.isfinite(weight).all() or np.any(weight < 0):
        raise ValueError('Finite nonnegative projection metric required')
    over = values.sum(axis=-1) > 1.
    # Common positive scaling of a metric leaves this projection unchanged.
    chosen = weight[over]
    largest = chosen.max(axis=-1, keepdims=True)
    chosen = np.divide(chosen, largest, out=np.ones_like(chosen), where=largest > 0)
    raw = values[over]
    positive = np.clip((chosen[:, 0] * raw[:, 0] + chosen[:, 1] * (1. - raw[:, 1]))
                       / chosen.sum(axis=-1), 0., 1.)
    result[over, 0] = positive
    result[over, 1] = 1. - positive
    return result, over


def _validate(ds, raw_residual, probability, magnitude, spec):
    if not isinstance(spec, AdaptationSpec):
        raise TypeError('An AdaptationSpec is required')
    issue = np.asarray(ds['issue'], dtype='datetime64[D]')
    site = np.asarray(ds['site_index'])
    target = np.asarray(ds['target_date'], dtype='datetime64[D]')
    n = len(issue)
    if not n or site.shape != (n,) or not np.issubdtype(site.dtype, np.integer) or np.any(site < 0):
        raise ValueError('Nonempty rows with nonnegative site indexes required')
    if len(set(zip(site.tolist(), issue.astype(int).tolist()))) != n:
        raise ValueError('Duplicate basin and issue dates')
    expected = issue[:, None] + np.array([1, 7], dtype='timedelta64[D]')
    if target.shape != (n, 2) or not np.array_equal(target, expected):
        raise ValueError('Expected D+1 and D+7 target dates')
    for name in ('y', 'base', 'scale'):
        if np.shape(ds[name]) != (n, 2):
            raise ValueError('Incompatible target, baseline, or scale rows')
    if np.any(ds['scale'] <= 0) or not np.isfinite(ds['scale']).all():
        raise ValueError('Positive finite response scale required')
    if raw_residual.shape != (n, 2) or not np.isfinite(raw_residual).all():
        raise ValueError('Finite raw residual forecasts required')
    component = spec.kind in KINDS[:3]
    if component:
        if probability.shape != (n, 2, 3) or magnitude.shape != (n, 2, 2):
            raise ValueError('Three class probabilities and two amplitudes required')
        if (not np.isfinite(probability).all() or np.any(probability < 0)
                or not np.allclose(probability.sum(axis=-1), 1., atol=1e-6, rtol=1e-6)
                or not np.isfinite(magnitude).all() or np.any(magnitude < 0)):
            raise ValueError('Invalid component forecasts')
    return issue, site, target, component


def adapt(ds, raw_residual, spec, *, probability=None, magnitude=None):
    """Predict in issue-date order, releasing labels only at target date + 2.

    Arrays are returned in the supplied row order. Targets are used only in
    the release loop. Decay uses elapsed calendar days, including missing
    issue dates. The fixed forecast components themselves are never updated.
    """
    raw_residual = np.asarray(raw_residual, float)
    probability = np.asarray(probability, float) if probability is not None else None
    magnitude = np.asarray(magnitude, float) if magnitude is not None else None
    issue, site, target, component = _validate(ds, raw_residual, probability, magnitude, spec)
    basins = int(site.max()) + 1
    count = np.zeros((basins, 2))
    cross = np.zeros((basins, 2, 2))
    square = np.zeros_like(cross)
    x_sum, y_sum = np.zeros_like(count), np.zeros_like(count)
    maturity = target + np.timedelta64(2, 'D')
    releases = [np.argsort(maturity[:, j], kind='stable') for j in range(2)]
    pointers = [0, 0]
    forecast_order = np.argsort(issue, kind='stable')
    unique_days, starts = np.unique(issue[forecast_order], return_index=True)
    stops = np.r_[starts[1:], len(issue)]
    prediction = np.empty_like(raw_residual)
    multipliers = np.full((*raw_residual.shape, 2), np.nan)
    support_at_issue = np.empty_like(raw_residual)
    projection_rows = 0
    release_counts = [0, 0]
    last_day = unique_days[0]
    for day, start, stop in zip(unique_days, starts, stops):
        elapsed = int((day - last_day).astype(int))
        discount = math.exp(-math.log(2.) * elapsed / spec.half_life_days)
        for statistic in (count, cross, square, x_sum, y_sum):
            statistic *= discount
        for j in range(2):
            order = releases[j]
            end = int(np.searchsorted(maturity[order, j], day, side='right'))
            take = order[pointers[j]:end]
            pointers[j] = end
            if not len(take):
                continue
            if np.any(issue[take] >= day):
                raise AssertionError('Attempted to use a future-issued label')
            age = (day - maturity[take, j]).astype(int)
            weight = np.exp(-math.log(2.) * age / spec.half_life_days)
            residual = (np.asarray(ds['y'])[take, j] - np.asarray(ds['base'])[take, j]) / np.asarray(ds['scale'])[take, j]
            if not np.isfinite(residual).all():
                raise ValueError('A released target is nonfinite')
            basin = site[take]
            np.add.at(count[:, j], basin, weight)
            if component:
                p, mu = probability[take, j, 1:], magnitude[take, j]
                event = np.stack((residual > 1., residual < -1.), axis=-1)
                if spec.kind == 'probability':
                    feature, response = p, event
                else:
                    feature = p * mu
                    response = mu * event if spec.kind == 'cost_probability' else np.stack(
                        (np.maximum(residual - 1., 0.), np.maximum(-residual - 1., 0.)), axis=-1)
                np.add.at(cross[:, j], basin, weight[:, None] * feature * response)
                np.add.at(square[:, j], basin, weight[:, None] * feature ** 2)
            else:
                x = raw_residual[take, j]
                np.add.at(cross[:, j, 0], basin, weight * x * residual)
                np.add.at(square[:, j, 0], basin, weight * x ** 2)
                np.add.at(x_sum[:, j], basin, weight * x)
                np.add.at(y_sum[:, j], basin, weight * residual)
            release_counts[j] += len(take)
        rows = forecast_order[start:stop]
        basin = site[rows]
        support_at_issue[rows] = count[basin]
        if component:
            factor = ridge_multiplier(cross[basin], square[basin], count[basin, :, None], spec.prior_support)
            candidate = probability[rows, :, 1:] * factor
            metric = np.ones_like(candidate) if spec.kind == 'probability' else magnitude[rows] ** 2
            corrected, projected = project_tail_probabilities(candidate.reshape(-1, 2), metric.reshape(-1, 2))
            corrected = corrected.reshape(candidate.shape)
            # Unchanged multipliers have exactly zero point correction, even
            # if the stored float32 probabilities sum slightly above one.
            identity = np.all(factor == 1., axis=-1)
            corrected[identity] = probability[rows, :, 1:][identity]
            delta = (corrected - probability[rows, :, 1:]) * magnitude[rows]
            updated = raw_residual[rows] + delta[..., 0] - delta[..., 1]
            multipliers[rows] = factor
            projection_rows += int(np.sum(projected.reshape(identity.shape) & ~identity))
        elif spec.kind == 'total_scale':
            factor = ridge_multiplier(cross[basin, :, 0], square[basin, :, 0], count[basin], spec.prior_support)
            updated = raw_residual[rows] * factor
            multipliers[rows, :, 0] = factor
            multipliers[rows, :, 1] = 0.
        else:
            n = count[basin]; xx = square[basin, :, 0]; xy = cross[basin, :, 0]
            sx, sy = x_sum[basin], y_sum[basin]
            mean_square = np.divide(xx, n, out=np.zeros_like(xx), where=n > 0)
            slope_prior = spec.prior_support * np.maximum(mean_square, 1e-12)
            a11 = n + spec.prior_support
            a22 = xx + slope_prior
            b2 = xy + slope_prior
            determinant = a11 * a22 - sx ** 2
            if np.any(determinant <= 0):
                raise FloatingPointError('Nonpositive regularized affine determinant')
            intercept = (a22 * sy - sx * b2) / determinant
            slope = (a11 * b2 - sx * sy) / determinant
            empty = n == 0
            intercept[empty] = 0.; slope[empty] = 1.
            updated = intercept + slope * raw_residual[rows]
            multipliers[rows, :, 0] = slope
            multipliers[rows, :, 1] = intercept
        prediction[rows] = np.maximum(np.asarray(ds['base'])[rows] + np.asarray(ds['scale'])[rows] * updated, 0.)
        last_day = day
    if not np.isfinite(prediction).all() or not np.isfinite(multipliers).all():
        raise FloatingPointError('Nonfinite adapted forecast')
    return dict(prediction=prediction, multiplier=multipliers, support_at_issue=support_at_issue,
                projection_rows=projection_rows, released_rows_by_lead=release_counts,
                final_support=count, final_cross=cross, final_square=square,
                history_only_feedback=True, delays_days=[3, 9])
