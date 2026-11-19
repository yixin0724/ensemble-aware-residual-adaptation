"""Portable configured study for registered contribution-model workers.

Derived from the frozen configured_study workflow; the old engine is retained.
"""
from pathlib import Path
import subprocess
import sys

import numpy as np

from .data import load_phase
from .execution import ExecutionBudget
from .evaluation import apply_combinations, average_seeds, compare, fit_combinations, score_predictions
from .io import ResourceGuard, load_npz, read_json, save_npz, sha256, source_record, timestamp, write_json

POLICIES = ('joint', 'top3', 'leadwise')
MIX_POLICIES = POLICIES[:2]


def name(job):
    return f"{job['variant']}_lr{job['lr']}_seed{job['seed']}"


def run_study(data_directory, config_path, output_directory, code_root=None):
    config = read_json(config_path)
    entry_point = config.get('entry_point', 'contribution_run.py')
    if entry_point not in ('configured_run.py', 'contribution_run.py', 'lead_contribution_run.py'):
        raise ValueError('Expected a registered package-local model worker')
    data, output = Path(data_directory).resolve(), Path(output_directory).resolve()
    code = Path(code_root).resolve() if code_root else Path(__file__).resolve().parents[2]
    if Path(entry_point).name != entry_point or not (code/'scripts'/entry_point).is_file():
        raise ValueError('Expected an existing script name inside the package scripts directory')
    output.mkdir(parents=True, exist_ok=False)
    config = read_json(config_path)
    budget = ExecutionBudget.from_mapping(config.get('execution'))
    if config['reference_variant'] not in [v['name'] for v in config['variants']]:
        raise ValueError('Missing ordinary reference')
    seeds, lrs = config['seeds'], config['learning_rates']
    if not seeds or not lrs or len(seeds) != len(set(seeds)):
        raise ValueError('Expected finite learning rates and unique seeds')
    code_records = [source_record(p,code) for p in [*sorted((code/'src/runoff_response').glob('*.py')), code/'scripts'/entry_point]]
    jobs = [dict(variant=v['name'],model=v['model'],seed=seeds[0],lr=lr) for v in config['variants'] for lr in lrs]
    plan = dict(created_utc=timestamp(),jobs=jobs,max_epochs=config['max_epochs'],code=code_records,execution=budget.as_dict(),
                data_manifest_sha256=sha256(data/'manifest.json'),config_sha256=sha256(config_path))
    write_json(output/'plan-first.json',plan)

    def call(arguments, logfile):
        logfile.parent.mkdir(parents=True,exist_ok=True)
        with logfile.open('x') as log:
            subprocess.run([sys.executable,'-B',str(code/'scripts'/entry_point),*map(str,arguments)],
                           cwd=output,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=budget.job_seconds+30)

    def fit_jobs(stage):
        path=output/f'plan-{stage}.json'
        for index,job in enumerate(read_json(path)['jobs']):
            call(['fit','--data',data,'--output',output,'--plan',path,'--index',index],output/'logs'/f'{name(job)}.log')
            report=read_json(output/'fits'/name(job)/'report.json')
            if report['status']!='completed' or report['stop_reason']=='time_budget' or report['execution']!=budget.as_dict():
                raise RuntimeError(f'Incomplete fit: {name(job)}')
            print(dict(stage=stage,job=name(job),status='completed'),flush=True)

    fit_jobs('first')
    chosen=[]
    for variant in config['variants']:
        choices=[job for job in jobs if job['variant']==variant['name']]
        chosen.append(min(choices,key=lambda job:(read_json(output/'fits'/name(job)/'report.json')['best_scores']['joint'],job['lr'])))
    write_json(output/'selection-lock.json',dict(created_utc=timestamp(),selected=chosen,criterion='joint selection score; smaller lr breaks ties'))
    repeats=[{**job,'seed':seed} for job in chosen for seed in seeds[1:]]
    write_json(output/'plan-repeat.json',{**plan,'jobs':repeats,'created_utc':timestamp(),'selection_lock_sha256':sha256(output/'selection-lock.json')})
    fit_jobs('repeat')
    locked=[]
    for selected in chosen:
        for seed in seeds:
            job={**selected,'seed':seed}
            locked.append(dict(**job,name=name(job),report_sha256=sha256(output/'fits'/name(job)/'report.json')))
    lock=output/'model-lock.json'
    write_json(lock,dict(created_utc=timestamp(),jobs=locked,code=code_records,variants=config['variants'],seeds=seeds,execution=budget.as_dict(),
               data_manifest_sha256=sha256(data/'manifest.json'),selection_lock_sha256=sha256(output/'selection-lock.json')))
    variants=[v['name'] for v in config['variants']]
    rules=None
    for phase in ('selection','calibration','development'):
        forecasts={}
        for index,job in enumerate(locked):
            if phase=='selection':
                file=output/'fits'/job['name']/'selection.npz'
            else:
                call(['predict','--data',data,'--output',output,'--lock',lock,'--index',index,'--phase',phase],output/'logs'/f"{phase}-{job['name']}.log")
                file=output/'inference'/phase/f"{job['name']}.npz"
            values=load_npz(file)
            for policy in POLICIES:
                forecasts[f"{job['variant']}__{policy}__s{job['seed']}"]=values[policy]
        forecasts=average_seeds(forecasts,variants,seeds,POLICIES)
        ds=load_phase(data,phase)
        if phase=='calibration':
            rules=fit_combinations(ds,forecasts,[v for v in variants if v != config['reference_variant']],MIX_POLICIES,config['reference_variant'])
            write_json(output/'combination-weights.json',dict(created_utc=timestamp(),rules=rules,data_manifest_sha256=sha256(data/'manifest.json')))
            write_json(output/'evaluation-lock.json',dict(created_utc=timestamp(),model_lock_sha256=sha256(lock),
                       weights_sha256=sha256(output/'combination-weights.json'),config_sha256=sha256(config_path)))
        if rules is not None:
            forecasts.update(apply_combinations(ds,forecasts,rules))
        save_npz(output/'predictions'/f'{phase}.npz',**forecasts)
        if phase!='calibration':
            guard=ResourceGuard()
            years=sorted(set(np.datetime_as_string(ds['target_date'].astype('datetime64[Y]').ravel(),unit='Y')))
            periods=['selection'] if phase=='selection' else ['development',*years,'high_flow','other_flow']
            sites=read_json(data/'manifest.json')['sites']
            scores,excluded,lookup=score_predictions(ds,forecasts,sites,periods,guard)
            write_json(output/f'{phase}-scores.json',scores)
            write_json(output/f'{phase}-exclusions.json',excluded)
            comparisons=[]
            for variant in variants:
                for policy in POLICIES:
                    pairs=[(f'{variant}__{policy}',f"{config['reference_variant']}__{policy}")]
                    if variant in config.get('comparison_variants', []):
                        for control in variants:
                            if control == variant:
                                continue
                            a, b = f'{variant}__{policy}', f'{control}__{policy}'
                            pairs.append((a,b))
                            pairs.extend((a+f'__s{s}',b+f'__s{s}') for s in seeds)
                            if phase=='development' and policy in MIX_POLICIES:
                                pairs.append(('mix_'+a, b if control==config['reference_variant'] else 'mix_'+b))
                    if phase=='development' and policy in MIX_POLICIES and variant!=config['reference_variant']:
                        pairs.append((f'mix_{variant}__{policy}',f"{config['reference_variant']}__{policy}"))
                    for numerator,denominator in dict.fromkeys(pairs):
                        for period in periods:
                            for lead in (1,7):
                                comparisons.append(compare(numerator,denominator,lookup,sites,period,lead))
            write_json(output/f'{phase}-comparisons.json',comparisons)
            guard.close()
        print(dict(stage=phase,arrays=len(forecasts),status='completed'),flush=True)
    result=dict(created_utc=timestamp(),status='completed',fits=len(jobs)+len(repeats),seeds=seeds,variants=variants,execution=budget.as_dict(),
                data_manifest_sha256=sha256(data/'manifest.json'),config_sha256=sha256(config_path),code=code_records)
    write_json(output/'study-complete.json',result)
    return result
