"""Path-independent replay of the paper's fixed-cohort time-block statistics.

The arithmetic follows the frozen additional-cohort evaluator. This does not
choose models, change predictions, or establish that evaluation data are new.
"""
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .context_data import load_phase
from .date_uncertainty import circular_block_sums
from .evaluation import compare, score_predictions
from .execution import ExecutionBudget, ExecutionGuard
from .io import load_npz, read_json, save_npz, sha256, source_record, timestamp, write_json


def validate(settings):
    pairs, spec = settings['primary_pairs'], settings['bootstrap']
    if (not pairs or any(len(p) != 2 or p[0] == p[1] for p in pairs)
            or len({tuple(p) for p in pairs}) != len(pairs)):
        raise ValueError('Declare unique ordered model comparisons')
    for key in ('replicates', 'block_days', 'main_comparisons'):
        if isinstance(spec[key], bool) or not isinstance(spec[key], int) or spec[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if spec['main_comparisons'] != 2*len(pairs):
        raise ValueError('The correction family must count both horizons for every declared pair')
    if not 0 < spec['minimum_defined_fraction'] <= 1 or not 0 < spec['coverage'] < 1:
        raise ValueError('Invalid interval coverage or defined-draw threshold')
    if isinstance(spec['seed'], bool) or not isinstance(spec['seed'], int) or spec['seed'] < 0:
        raise ValueError('Declare a nonnegative integer resampling seed')
    alpha = 1-spec['coverage']
    np.testing.assert_allclose(spec['pointwise_quantiles'], [alpha/2, 1-alpha/2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(spec['family_quantiles'], [alpha/(4*len(pairs)), 1-alpha/(4*len(pairs))], rtol=0, atol=1e-15)
    first, stop = [np.datetime64(spec[k], 'D') for k in ('calendar_start', 'calendar_stop_exclusive')]
    if np.isnat(first) or np.isnat(stop) or stop <= first:
        raise ValueError('Invalid issue-date calendar')
    return np.arange(first, stop)


def bootstrap(ds, values, sites, settings, guard=None):
    days = validate(settings)
    spec = settings['bootstrap']
    n, width = len(days), spec['block_days']
    starts = np.random.default_rng(spec['seed']).integers(0, n, size=(spec['replicates'], (n+width-1)//width))
    index = np.searchsorted(days, ds['issue'])
    if np.any(index >= n) or not np.array_equal(days[index], ds['issue']):
        raise ValueError('A forecast issue is outside the fixed resampling calendar')
    ids = np.unique(ds['site_index'])
    if len(ids) == 0 or min(ids) < 0 or max(ids) >= len(sites):
        raise ValueError('Invalid site indices')
    site_row = np.searchsorted(ids, ds['site_index'])
    if len(np.unique(site_row*n+index)) != len(index):
        raise ValueError('Repeated basin/issue cases would change resampling weights')
    count = np.zeros((n, len(ids)), dtype=np.float64)
    count[index, site_row] = 1
    sampled_count = circular_block_sums(count, starts, width)
    models = sorted({name for pair in settings['primary_pairs'] for name in pair})
    sampled, original = {}, {}
    for name in models:
        prediction = values[name]
        if prediction.shape != ds['y'].shape or not np.isfinite(prediction).all() or np.any(prediction < 0):
            raise ValueError(f'Invalid point predictions: {name}')
        series = np.zeros((n, len(ids), 2), dtype=np.float64)
        series[index, site_row] = (prediction-ds['y'])**2
        original[name] = series.sum(axis=0)
        sampled[name] = circular_block_sums(series, starts, width)
        if guard:
            guard.check()
    arrays = dict(calendar=days, starts=starts, site_indices=ids, sampled_counts=sampled_count)
    rows = []
    for i, (a, b) in enumerate(settings['primary_pairs']):
        for j, h in enumerate((1, 7)):
            keep = (original[a][:, j] > 0) & (original[b][:, j] > 0)
            valid = ((sampled_count[:, keep] > 0).all(axis=1) &
                     (sampled[a][:, keep, j] > 0).all(axis=1) & (sampled[b][:, keep, j] > 0).all(axis=1))
            if not keep.any():
                valid[:] = False
            ratios = np.full(len(starts), np.nan)
            if valid.any():
                ratios[valid] = np.exp(.5*np.mean(np.log(sampled[a][valid][:, keep, j])-
                                                 np.log(sampled[b][valid][:, keep, j]), axis=1))
            if not np.isfinite(ratios[valid]).all():
                raise FloatingPointError('Undefined resampling statistic')
            key = f'pair{i}_d{h}'
            arrays[key] = ratios
            fraction = float(valid.mean())
            enough = fraction >= spec['minimum_defined_fraction']
            point = float(np.exp(.5*np.mean(np.log(original[a][keep, j])-np.log(original[b][keep, j])))) if keep.any() else None
            rows.append(dict(numerator=a, denominator=b, lead=h, period='development', array=key,
                basins=int(keep.sum()), sites=[sites[int(k)] for k in ids[keep]],
                excluded_zero_sse_sites=[sites[int(k)] for k in ids[~keep]], geometric_rmse_ratio=point,
                replicates=len(starts), defined_replicates=int(valid.sum()), undefined_indices=np.flatnonzero(~valid).tolist(),
                defined_fraction=fraction,
                interval95=np.quantile(ratios[valid], spec['pointwise_quantiles']).tolist() if enough else None,
                primary_family_interval=np.quantile(ratios[valid], spec['family_quantiles']).tolist() if enough else None,
                fraction_below_one=float(np.mean(ratios[valid] < 1)) if valid.any() else None))
    return rows, arrays


def run(data_directory, predictions_path, settings_path, output_directory, *, evidence, code_root):
    data, predictions_path, settings_path, output, code = map(lambda p: Path(p).resolve(),
        (data_directory, predictions_path, settings_path, output_directory, code_root))
    if evidence not in ('implementation_replay', 'reused_development'):
        raise ValueError('This post-prediction statistics command does not establish fresh confirmation')
    settings = read_json(settings_path)
    validate(settings)
    budget = ExecutionBudget.from_mapping(settings.get('execution'))
    output.mkdir(parents=True, exist_ok=False)
    lock = dict(created_utc=timestamp(), evidence=evidence, data_manifest_sha256=sha256(data/'manifest.json'),
        predictions_sha256=sha256(predictions_path), settings_sha256=sha256(settings_path),
        code=[source_record(p, code) for p in (Path(__file__), code/'src/runoff_response/date_uncertainty.py',
              code/'src/runoff_response/evaluation.py', code/'src/runoff_response/metrics.py', code/'scripts/paper_statistics.py')])
    write_json(output/'input-lock.json', lock)
    guard = ExecutionGuard(budget, output)
    try:
        ds, predictions = load_phase(data, 'development'), load_npz(predictions_path)
        sites = read_json(data/'manifest.json')['sites']
        models = sorted({name for pair in settings['primary_pairs'] for name in pair})
        periods = ['development', *sorted(set(np.datetime_as_string(ds['target_date'].astype('datetime64[Y]').ravel(), unit='Y'))),
                   'high_flow', 'other_flow']
        with threadpool_limits(limits=budget.threads):
            intervals, arrays = bootstrap(ds, predictions, sites, settings, guard)
            scores, exclusions, lookup = score_predictions(ds, {n: predictions[n] for n in models}, sites, periods, guard)
            comparisons = [compare(a, b, lookup, sites, period, lead) for a, b in settings['primary_pairs']
                           for period in periods for lead in (1, 7)]
        save_npz(output/'bootstrap-arrays.npz', **arrays)
        write_json(output/'station-metrics.json', scores)
        write_json(output/'exclusions.json', exclusions)
        write_json(output/'comparisons.json', comparisons)
        write_json(output/'bootstrap.json', dict(created_utc=timestamp(), status='completed', evidence=evidence,
            settings=settings['bootstrap'], comparisons=intervals, arrays_sha256=sha256(output/'bootstrap-arrays.npz'),
            input_lock_sha256=sha256(output/'input-lock.json'), resources=guard.check(),
            interpretation='Fixed-cohort synchronized calendar blocks; conditional defined-replicate intervals, without refitting or basin-population uncertainty'))
        return dict(status='completed', interval_comparisons=len(intervals), score_records=len(scores), evidence=evidence)
    finally:
        guard.close()
