"""Delayed conditional bias correction and an ordinary affine stacking control.

Mean and second-moment shrinkage use identical mixtures and consistent scales.
The v1 risk implementation remains immutable and is reused for its small QP.
"""
import numpy as np

from .feedback_risk import Moments, simplex_risk, states


class BiasMoments(Moments):
    def __init__(self, sites, experts):
        super().__init__(sites, experts)
        self.pm = np.zeros((6, experts))

    def decay(self, factor):
        super().decay(factor)
        self.pm *= factor

    def update(self, site, cell, error, weight):
        super().update(site, cell, error, weight)
        np.add.at(self.pm, cell, weight[:, None] * error)

    def estimate(self, site, cell, mode):
        total = np.maximum(self.n[site].sum(axis=1), 1e-20)
        overall_g = self.g[site].sum(axis=1) / total[:, None, None]
        overall_m = self.m[site].sum(axis=1) / total[:, None]
        if mode == 'global':
            return overall_g, overall_m
        count = self.n[site, cell]
        local_g = self.g[site, cell] / np.maximum(count, 1e-20)[:, None, None]
        local_m = self.m[site, cell] / np.maximum(count, 1e-20)[:, None]
        fallback_g, fallback_m = overall_g, overall_m
        if mode == 'hierarchy':
            pcount = self.pn[cell]
            pooled_g = self.pg[cell] / np.maximum(pcount, 1e-20)[:, None, None]
            pooled_m = self.pm[cell] / np.maximum(pcount, 1e-20)[:, None]
            scale2 = np.trace(overall_g, axis1=1, axis2=2) / np.maximum(
                np.trace(pooled_g, axis1=1, axis2=2), 1e-20)
            pooled_g *= scale2[:, None, None]
            pooled_m *= np.sqrt(scale2)[:, None]
            beta = pcount / (pcount + 40.)
            fallback_g = beta[:, None, None] * pooled_g + (1-beta[:, None, None]) * overall_g
            fallback_m = beta[:, None] * pooled_m + (1-beta[:, None]) * overall_m
        elif mode != 'local':
            raise ValueError(mode)
        alpha = count / (count + 20.)
        g = alpha[:, None, None] * local_g + (1-alpha[:, None, None]) * fallback_g
        m = alpha[:, None] * local_m + (1-alpha[:, None]) * fallback_m
        return g, m


def corrected_risk(g, mean, strength):
    if not 0 <= strength <= 1:
        raise ValueError('Correction strength must be in [0,1]')
    return g - (2*strength-strength**2) * mean[:, :, None] * mean[:, None, :]


class AffineMoments:
    """Sufficient statistics for weighted ridge with an unpenalized intercept."""
    def __init__(self, sites, experts):
        self.n = np.zeros(sites)
        self.x = np.zeros((sites, experts))
        self.y = np.zeros(sites)
        self.xx = np.zeros((sites, experts, experts))
        self.xy = np.zeros((sites, experts))

    def decay(self, factor):
        for array in (self.n, self.x, self.y, self.xx, self.xy):
            array *= factor

    def update(self, site, x, y, weight):
        np.add.at(self.n, site, weight)
        np.add.at(self.x, site, weight[:, None]*x)
        np.add.at(self.y, site, weight*y)
        np.add.at(self.xx, site, weight[:, None, None]*x[:, :, None]*x[:, None, :])
        np.add.at(self.xy, site, weight[:, None]*x*y[:, None])

    def predict(self, site, x, prior, ridge):
        n = np.maximum(self.n[site], 1e-20)
        mx, my = self.x[site]/n[:, None], self.y[site]/n
        cov = self.xx[site]/n[:, None, None] - mx[:, :, None]*mx[:, None, :]
        cov = (cov + cov.transpose(0, 2, 1)) / 2
        cross = self.xy[site]/n[:, None] - mx*my[:, None]
        variance = np.maximum(np.diagonal(cov, axis1=1, axis2=2), 1e-6)
        penalty = (ridge + 1e-10)*variance
        matrix = cov + penalty[:, :, None]*np.eye(x.shape[1])[None]
        weights = np.linalg.solve(matrix, (cross + penalty*prior)[..., None])[..., 0]
        intercept = my - np.einsum('bi,bi->b', weights, mx)
        return intercept + np.einsum('bi,bi->b', weights, x), weights


def simulate(history, hp, current, cp, target, boundaries, configuration,
             guard=None, max_days=None):
    """Predict globally by issue date; release Q only at target date + two days."""
    sites, experts = len(boundaries), cp.shape[2]
    hcell = states(history, hp, target, boundaries)
    ccell = states(current, cp, target, boundaries)
    issue = current['issue'].astype('datetime64[D]').astype(int)
    first = int(issue.min())
    mature = np.concatenate((history['target_date'][:, target], current['target_date'][:, target]))
    mature = mature.astype('datetime64[D]').astype(int)+2
    if mature[:len(hp)].max() > first:
        raise ValueError('Initialization includes unavailable labels')
    station = np.concatenate((history['site_index'], current['site_index']))
    cell = np.concatenate((hcell, ccell))
    scale = np.concatenate((history['scale'][:, target], current['scale'][:, target]))
    forecast = np.concatenate((hp[:, target], cp[:, target]))
    observed = np.concatenate((history['y'][:, target], current['y'][:, target]))
    ordered = np.lexsort((station, mature))
    times = mature[ordered]
    prior = BiasMoments(sites, experts)
    he = (hp[:, target]-history['y'][:, target, None])/history['scale'][:, target, None]
    prior.update(history['site_index'], hcell, he, np.ones(len(hp)))
    site_ids = np.arange(sites)
    pg, _ = prior.estimate(site_ids, np.zeros(sites, dtype=int), 'global')
    w0 = simplex_risk(pg)
    kind = configuration['kind']
    if kind == 'affine':
        moments = AffineMoments(sites, experts)
    else:
        prefix, mode = kind.split('_', 1)
        if prefix not in ('fixed', 'joint'):
            raise ValueError(kind)
        moments = BiasMoments(sites, experts)
    half = configuration['half_life']
    if half <= 0:
        raise ValueError('Half life must be positive')
    dates = np.unique(issue)
    if max_days is not None:
        dates = dates[:max_days]
    out = np.full(len(cp), np.nan)
    last, pointer, max_read_maturity = first, 0, None
    outside, clipped, maximum_weight = 0, 0, 0.
    for date in dates:
        moments.decay(np.exp2(-(date-last)/half))
        end = int(np.searchsorted(times, date, side='right'))
        ready = ordered[pointer:end]
        if len(ready):
            age_weight = np.exp2(-(date-mature[ready])/half)
            if kind == 'affine':
                moments.update(station[ready], forecast[ready]/scale[ready, None],
                               observed[ready]/scale[ready], age_weight)
            else:
                error = (forecast[ready]-observed[ready, None])/scale[ready, None]
                moments.update(station[ready], cell[ready], error, age_weight)
            max_read_maturity = int(mature[ready].max())
            if max_read_maturity > date:
                raise AssertionError('Read an unavailable label')
        pointer = end
        ix = np.flatnonzero(issue == date)
        si, ci = current['site_index'][ix], ccell[ix]
        if len(np.unique(si)) != len(si):
            raise ValueError('Duplicate basin/issue')
        s = current['scale'][ix, target]
        f = cp[ix, target]
        if kind == 'affine':
            q, weights = moments.predict(si, f/s[:, None], w0[si], configuration['ridge'])
            q *= s
        else:
            g, m = moments.estimate(si, ci, mode)
            strength = configuration['strength']
            if prefix == 'joint':
                weights = simplex_risk(corrected_risk(g, m, strength), w0[si], configuration['ridge'])
            else:
                weights = w0[si]
            q = np.einsum('bi,bi->b', weights, f-strength*s[:, None]*m)
        clipped += int((q < 0).sum())
        q = np.maximum(q, 0.)
        outside += int(((q < f.min(axis=1)) | (q > f.max(axis=1))).sum())
        maximum_weight = max(maximum_weight, float(np.abs(weights).max()))
        if not np.isfinite(q).all():
            raise FloatingPointError('Invalid corrected point forecast')
        out[ix] = q
        last = date
        if guard:
            guard.check()
    return out, dict(rows=int(np.isfinite(out).sum()), days=len(dates), updated_feedback=pointer,
                     maximum_read_maturity=max_read_maturity, causal_calendar_queue=True,
                     outside_expert_interval=outside, negative_before_clipping=clipped,
                     maximum_absolute_coefficient=maximum_weight)
