"""Portable fitting and fixed evaluation with separate prepared-data banks.

The existing numerical training, prediction, mixing and scoring functions are
reused. Training ends after selection/calibration. A separate evaluation plan
binds the fitted models, mixture rules and later data before any evaluation
worker is started. This module has no acquisition or project-specific paths.
"""
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from .context_data import load_phase
from .configured_training import job_name
from .evaluation import apply_combinations, average_seeds, compare, fit_combinations, score_predictions
from .execution import ExecutionBudget, ExecutionGuard
from .io import load_npz, read_json, save_npz, sha256, source_record, timestamp, verify_records, write_json

POLICIES = ('joint', 'top3', 'leadwise')
WORKERS = {'contribution_run.py': 'contribution', 'configured_run.py': 'dense',
           'lead_contribution_run.py': 'lead_contribution'}


def validate_config(config):
    worker = config.get('entry_point', 'contribution_run.py')
    # The current frozen replay registry includes contribution and its ordinary
    # families. Other workers need a separately versioned replay registration.
    if worker != 'contribution_run.py':
        raise ValueError('This paper coordinator currently supports contribution_run.py')
    names = [v['name'] for v in config['variants']]
    if (not names or any(not isinstance(n, str) or not n or '/' in n or '\\' in n
                         or '__' in n or n.startswith('mix_') for n in names)
            or len(names) != len(set(names)) or config['reference_variant'] not in names):
        raise ValueError('Use unique variants and include the declared combination reference')
    primary = config.get('primary', names[0])
    if primary not in names:
        raise ValueError('Primary method is missing from the fixed configuration')
    for key in ('main_controls', 'comparison_variants'):
        if key in config and (not isinstance(config[key], list)
                or len(config[key]) != len(set(config[key])) or not set(config[key]) <= set(names)):
            raise ValueError(f'{key} must name unique configured variants')
    seeds, rates = config['seeds'], config['learning_rates']
    if (not seeds or len(seeds) != len(set(seeds))
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)):
        raise ValueError('Use unique nonnegative integer seeds')
    if (not rates or len(rates) != len(set(rates))
            or any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0 for v in rates)):
        raise ValueError('Use unique finite positive learning rates')
    if isinstance(config['max_epochs'], bool) or not isinstance(config['max_epochs'], int) or config['max_epochs'] < 1:
        raise ValueError('Declare a positive epoch budget')
    return worker, names, ExecutionBudget.from_mapping(config['execution'])


def source_records(code, worker):
    paths = [*sorted((code/'src/runoff_response').glob('*.py')),
             code/'scripts'/worker, code/'scripts/replay_locked_phase.py', code/'scripts/paper_study.py']
    return [source_record(p, code) for p in paths]


def worker_call(code, worker, args, log, output, budget):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('x') as stream:
        subprocess.run([sys.executable, '-B', str(code/'scripts'/worker), *map(str, args)],
            cwd=output, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=budget.job_seconds+30)


def train(data_directory, config_path, output_directory, code_root):
    data, output, code = map(lambda p: Path(p).resolve(), (data_directory, output_directory, code_root))
    config = read_json(config_path)
    worker, names, budget = validate_config(config)
    manifest = read_json(data/'manifest.json')
    if set(manifest['phases']) != {'train', 'selection', 'calibration'}:
        raise ValueError('Supply only training, selection and calibration; keep evaluation separate')
    if not manifest['sites'] or len(manifest['sites']) != len(set(manifest['sites'])):
        raise ValueError('Training must identify a nonempty, unique ordered list of sites')
    output.mkdir(parents=True, exist_ok=False)
    with (output/'configuration.json').open('xb') as stream:
        stream.write(Path(config_path).read_bytes())
    code_records = source_records(code, worker)
    first = [dict(variant=v['name'], model=v['model'], seed=config['seeds'][0], lr=lr)
             for v in config['variants'] for lr in config['learning_rates']]
    plan = dict(created_utc=timestamp(), jobs=first, max_epochs=config['max_epochs'], code=code_records,
                execution=budget.as_dict(), data_manifest_sha256=sha256(data/'manifest.json'),
                config_sha256=sha256(output/'configuration.json'))
    write_json(output/'plan-first.json', plan)

    def fits(stage, jobs):
        for i, job in enumerate(jobs):
            name = job_name(job)
            worker_call(code, worker, ['fit', '--data', data, '--output', output,
                '--plan', output/f'plan-{stage}.json', '--index', i], output/f'logs/{name}.log', output, budget)
            report = read_json(output/f'fits/{name}/report.json')
            if (report['status'] != 'completed' or report['plan_sha256'] != sha256(output/f'plan-{stage}.json')
                    or report['execution'] != budget.as_dict()):
                raise ValueError('Fit is incomplete or has a different plan/execution identity')
            print(dict(stage=stage, completed=i+1, total=len(jobs), name=name), flush=True)

    fits('first', first)
    selected = [min((j for j in first if j['variant'] == name),
        key=lambda j: (read_json(output/f'fits/{job_name(j)}/report.json')['best_scores']['joint'], j['lr']))
        for name in names]
    write_json(output/'selection-lock.json', dict(created_utc=timestamp(), selected=selected,
               criterion='joint selection score; smaller learning rate breaks exact ties'))
    repeated = [dict(job, seed=seed) for job in selected for seed in config['seeds'][1:]]
    write_json(output/'plan-repeat.json', dict(plan, created_utc=timestamp(), jobs=repeated,
        selection_lock_sha256=sha256(output/'selection-lock.json')))
    fits('repeat', repeated)
    jobs = [dict(job, seed=seed) for job in selected for seed in config['seeds']]
    locked = [dict(job, name=job_name(job), report_sha256=sha256(output/f'fits/{job_name(job)}/report.json')) for job in jobs]
    lock_path = output/'model-lock.json'
    write_json(lock_path, dict(created_utc=timestamp(), jobs=locked, variants=config['variants'], seeds=config['seeds'],
        code=code_records, execution=budget.as_dict(), data_manifest_sha256=sha256(data/'manifest.json'),
        sites=manifest['sites'], context_length=manifest.get('context_length', 64),
        selection_lock_sha256=sha256(output/'selection-lock.json'), config_sha256=sha256(output/'configuration.json')))
    for phase in ('selection', 'calibration'):
        predictions = {}
        for i, job in enumerate(locked):
            if phase == 'selection':
                path = output/f"fits/{job['name']}/selection.npz"
                if read_json(path.with_name('report.json'))['selection_sha256'] != sha256(path):
                    raise ValueError('Saved selection prediction changed')
            else:
                worker_call(code, worker, ['predict', '--data', data, '--output', output,
                    '--lock', lock_path, '--index', i, '--phase', phase],
                    output/f"logs/{phase}-{job['name']}.log", output, budget)
                path = output/f"inference/{phase}/{job['name']}.npz"
                record = read_json(path.with_suffix('.json'))
                if (record['prediction_sha256'] != sha256(path)
                        or record['data_manifest_sha256'] != sha256(data/'manifest.json')
                        or record['model_lock_sha256'] != sha256(lock_path)):
                    raise ValueError('Saved calibration prediction changed')
            for policy, value in load_npz(path).items():
                if policy in POLICIES:
                    predictions[f"{job['variant']}__{policy}__s{job['seed']}"] = value
        predictions = average_seeds(predictions, names, config['seeds'], POLICIES)
        if phase == 'calibration':
            ds = load_phase(data, phase)
            rules = fit_combinations(ds, predictions, [n for n in names if n != config['reference_variant']],
                                     POLICIES[:2], config['reference_variant'])
            write_json(output/'combination-weights.json', dict(created_utc=timestamp(), rules=rules,
                data_manifest_sha256=sha256(data/'manifest.json'), model_lock_sha256=sha256(lock_path)))
            predictions.update(apply_combinations(ds, predictions, rules))
        save_npz(output/f'predictions/{phase}.npz', **predictions)
        print(dict(stage=phase, arrays=len(predictions)), flush=True)
    result = dict(created_utc=timestamp(), status='completed', fits=len(first)+len(repeated), variants=names,
        seeds=config['seeds'], model_lock_sha256=sha256(lock_path),
        weights_sha256=sha256(output/'combination-weights.json'), config_sha256=sha256(output/'configuration.json'),
        training_manifest_sha256=sha256(data/'manifest.json'), later_evaluation_started=False)
    write_json(output/'training-complete.json', result)
    return result


def lock_evaluation(study_directory, data_directory, *, evidence, code_root):
    study, data, code = map(lambda p: Path(p).resolve(), (study_directory, data_directory, code_root))
    completed, config, lock = [read_json(study/name) for name in
                               ('training-complete.json', 'configuration.json', 'model-lock.json')]
    if evidence not in ('reused_development', 'fixed_confirmation', 'implementation_replay'):
        raise ValueError('Declare the evidence role explicitly')
    worker, names, budget = validate_config(config)
    if (completed['status'] != 'completed' or completed['model_lock_sha256'] != sha256(study/'model-lock.json')
            or completed['weights_sha256'] != sha256(study/'combination-weights.json')
            or completed['config_sha256'] != sha256(study/'configuration.json')):
        raise ValueError('Training artifacts changed or are incomplete')
    verify_records(lock['code'], code)
    manifest = read_json(data/'manifest.json')
    if manifest.get('training_manifest_sha256') != lock['data_manifest_sha256']:
        raise ValueError('Separate evaluation bank does not identify the fitted preprocessing')
    if (manifest.get('sites') != lock['sites']
            or manifest.get('context_length', 64) != lock['context_length']):
        raise ValueError('Separate evaluation bank changes the site order or historical context')
    if set(manifest['phases']) != {'development'}:
        raise ValueError('Supply the separately prepared evaluation phase')
    plan = dict(format='locked_phase_replay_v1', created_utc=timestamp(), api=WORKERS[worker],
        evidence=evidence, phase='development', policies=list(POLICIES),
        model_lock_sha256=sha256(study/'model-lock.json'), weights_sha256=sha256(study/'combination-weights.json'),
        config_sha256=sha256(study/'configuration.json'), training_data_manifest_sha256=lock['data_manifest_sha256'],
        evaluation_data_manifest_sha256=sha256(data/'manifest.json'), code=source_records(code, worker),
        primary=config.get('primary', names[0]),
        references=config.get('main_controls', [n for n in names if n != config.get('primary', names[0])]),
        comparison_variants=config.get('comparison_variants', [config.get('primary', names[0])]),
        interval_method='not computed by this prediction/scoring coordinator')
    write_json(study/'evaluation-plan.json', plan)
    return dict(status='evaluation_locked', primary=plan['primary'], evidence=evidence)


def evaluate(study_directory, data_directory, code_root):
    study, data, code = map(lambda p: Path(p).resolve(), (study_directory, data_directory, code_root))
    plan, lock, config = [read_json(study/name) for name in
                          ('evaluation-plan.json', 'model-lock.json', 'configuration.json')]
    worker, names, budget = validate_config(config)
    if (plan['model_lock_sha256'] != sha256(study/'model-lock.json')
            or plan['weights_sha256'] != sha256(study/'combination-weights.json')
            or plan['config_sha256'] != sha256(study/'configuration.json')
            or plan['evaluation_data_manifest_sha256'] != sha256(data/'manifest.json')):
        raise ValueError('Evaluation sources no longer match the frozen plan')
    verify_records(plan['code'], code)
    out = study/'evaluation'
    out.mkdir(exist_ok=False)
    predictions, sources = {}, []
    for i, job in enumerate(lock['jobs']):
        target = out/'models'/job['name']
        worker_call(code, 'replay_locked_phase.py', ['--data', data, '--study', study,
            '--model-lock', study/'model-lock.json', '--evaluation-plan', study/'evaluation-plan.json',
            '--index', i, '--output', target], out/f"logs/{job['name']}.log", study, budget)
        report = read_json(target/'report.json')
        if report['status'] != 'completed' or report['prediction_sha256'] != sha256(target/'predictions.npz'):
            raise ValueError('Evaluation prediction is incomplete or changed')
        for policy, value in load_npz(target/'predictions.npz').items():
            predictions[f"{job['variant']}__{policy}__s{job['seed']}"] = value
        sources.append(source_record(target/'predictions.npz', study))
        print(dict(stage='evaluation_prediction', completed=i+1, total=len(lock['jobs']), name=job['name']), flush=True)
    guard = ExecutionGuard(budget, out)
    try:
        predictions = average_seeds(predictions, names, config['seeds'], POLICIES)
        ds = load_phase(data, 'development')
        predictions.update(apply_combinations(ds, predictions, read_json(study/'combination-weights.json')['rules']))
        predictions['B'] = ds['base']
        sites = read_json(data/'manifest.json')['sites']
        years = sorted(set(np.datetime_as_string(ds['target_date'].astype('datetime64[Y]').ravel(), unit='Y')))
        periods = ['development', *years, 'high_flow', 'other_flow']
        scores, excluded, lookup = score_predictions(ds, predictions, sites, periods, guard)
        comparisons = []
        for name in plan['comparison_variants']:
            for reference in names:
                if reference == name:
                    continue
                for policy in POLICIES:
                    pairs = [(f'{name}__{policy}', f'{reference}__{policy}')]
                    pairs += [(f'{name}__{policy}__s{s}', f'{reference}__{policy}__s{s}') for s in config['seeds']]
                    if policy in POLICIES[:2] and name != config['reference_variant']:
                        other = f'{reference}__{policy}'
                        pairs.append((f'mix_{name}__{policy}', other if reference == config['reference_variant'] else 'mix_'+other))
                    for a, b in pairs:
                        for period in periods:
                            for lead in (1, 7):
                                comparisons.append(compare(a, b, lookup, sites, period, lead))
                    guard.check()
        save_npz(out/'predictions.npz', **predictions)
        write_json(out/'station-metrics.json', scores)
        write_json(out/'exclusions.json', excluded)
        result = dict(created_utc=timestamp(), status='completed', evidence=plan['evidence'], rows=len(ds['y']),
            sites=sites, primary=plan['primary'], main_references=plan['references'], primary_policy='joint',
            comparisons=comparisons, model_lock_sha256=sha256(study/'model-lock.json'),
            evaluation_plan_sha256=sha256(study/'evaluation-plan.json'), predictions_sha256=sha256(out/'predictions.npz'),
            source_predictions=sources, resources=guard.check(), interval_method=plan['interval_method'])
        write_json(out/'report.json', result)
        return dict(status='completed', rows=len(ds['y']), comparisons=len(comparisons), evidence=plan['evidence'])
    finally:
        guard.close()
