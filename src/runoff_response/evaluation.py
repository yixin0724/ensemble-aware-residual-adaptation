"""Seed averaging, fixed calibration mixtures, and auditable paired metrics."""
import numpy as np

from .metrics import convex_weight, metrics


def average_seeds(predictions, variants, seeds, policies):
    output = dict(predictions)
    for variant in variants:
        for policy in policies:
            output[f'{variant}__{policy}'] = np.mean([
                predictions[f'{variant}__{policy}__s{seed}'] for seed in seeds
            ], axis=0)
    return output


def fit_combinations(ds, predictions, variants, policies, reference='plain_huber'):
    rules = {}
    sites = np.unique(ds['site_index'])
    for variant in variants:
        for policy in policies:
            a, b = f'{variant}__{policy}', f'{reference}__{policy}'
            weights = {}
            for site in sites:
                mask = ds['site_index'] == site
                weights[str(int(site))] = [convex_weight(ds['y'][mask, j], predictions[a][mask, j], predictions[b][mask, j]) for j in (0, 1)]
            rules[f'mix_{variant}__{policy}'] = dict(a=a, b=b, weights=weights)
    return rules


def apply_combinations(ds, predictions, rules):
    output = {}
    for alias, rule in rules.items():
        result = np.empty_like(ds['base'])
        for site in np.unique(ds['site_index']):
            mask = ds['site_index'] == site
            weights = np.array(rule['weights'][str(int(site))])
            if np.any(weights < 0) or np.any(weights > 1):
                raise ValueError('Combination outside [0,1]')
            result[mask] = (1-weights)*predictions[rule['a']][mask] + weights*predictions[rule['b']][mask]
        if not np.isfinite(result).all() or result.min() < 0:
            raise FloatingPointError('Invalid combined forecast')
        output[alias] = result
    return output


def period_mask(ds, target, period):
    mask = np.ones(len(ds['base']), bool)
    if period.isdigit():
        mask &= ds['target_date'][:, target].astype('datetime64[Y]') == np.datetime64(period, 'Y')
    elif period == 'high_flow':
        mask &= ds['y'][:, target] > ds['q90'][:, target]
    elif period == 'other_flow':
        mask &= ds['y'][:, target] <= ds['q90'][:, target]
    return mask


def score_predictions(ds, predictions, sites, periods, guard=None):
    rows, exclusions, lookup = [], [], {}
    for target, lead in enumerate((1, 7)):
        for period in periods:
            mask = period_mask(ds, target, period)
            for index, site in enumerate(sites):
                selected = mask & (ds['site_index'] == index)
                if selected.sum() < 20:
                    exclusions.append(dict(site=site, lead=lead, period=period, n=int(selected.sum())))
                    continue
                for name, prediction in predictions.items():
                    row = dict(site=site, lead=lead, period=period, model=name,
                               **metrics(ds['y'][selected, target], prediction[selected, target]))
                    rows.append(row)
                    lookup[(site, lead, period, name)] = row
            if guard:
                guard.check()
    return rows, exclusions, lookup


def compare(a, b, lookup, sites, period, lead):
    values = []
    for site in sites:
        first, second = lookup.get((site, lead, period, a)), lookup.get((site, lead, period, b))
        if first is None or second is None or min(first['rmse'], second['rmse']) <= 0:
            continue
        values.append((site, first['rmse']/second['rmse']))
    if not values:
        return dict(numerator=a, denominator=b, period=period, lead=lead, basins=0, geometric_rmse_ratio=None)
    ratios = np.array([r for _, r in values])
    logs = np.log(ratios)
    omitted = np.exp((logs.sum()-logs)/(len(logs)-1)) if len(logs)>1 else np.array([np.nan])
    return dict(numerator=a, denominator=b, lead=lead, period=period, basins=len(ratios),
                geometric_rmse_ratio=float(np.exp(logs.mean())), median_rmse_ratio=float(np.median(ratios)),
                wins=int((ratios < 1-1e-10).sum()), ties=int((np.abs(ratios-1)<=1e-10).sum()), losses=int((ratios>1+1e-10).sum()),
                worst_ratio=float(ratios.max()), worst_site=values[int(ratios.argmax())][0],
                worst_leave_one_out_ratio=float(omitted.max()) if len(logs)>1 else None,
                leave_one_out_omitted_site=values[int(omitted.argmax())][0] if len(logs)>1 else None)
