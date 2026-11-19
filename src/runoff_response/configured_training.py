"""Explicit execution-budget variant of the frozen context training engine."""
import copy
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .context_data import expand_sequence, load_bank, load_phase
from .io import ResourceGuard, read_json, save_npz, sha256, timestamp, verify_records, write_json
from .metrics import half_year_score, selection_scores
from .execution import ExecutionBudget, ExecutionGuard, set_threads
from .models import tensors

POLICIES = ('coarse', 'joint', 'leadwise', 'half_year', 'top3')
SINGLE_KEYS = ('coarse', 'joint', 'lead1', 'lead7', 'half_year')


def job_name(job):
    return f"{job['variant']}_lr{job['lr']}_seed{job['seed']}"


def policy_epochs(best, top):
    return dict(coarse=[best['coarse']['epoch']], joint=[best['joint']['epoch']],
                leadwise=[best['lead1']['epoch'], best['lead7']['epoch']],
                half_year=[best['half_year']['epoch']], top3=[item['epoch'] for item in top])


def combine_checkpoints(predictions, epochs):
    result = {}
    for policy, values in epochs.items():
        if policy == 'leadwise':
            result[policy] = np.column_stack([predictions[values[j]][:, j] for j in (0, 1)])
        else:
            # Average nonnegative runoff predictions, rather than model parameters or residuals.
            result[policy] = np.mean([predictions[e] for e in values], axis=0)
    return result


def fit(data_directory, output_directory, plan_path, index, code_root, model_api):
    build_model, predict = model_api.build_model, model_api.predict
    train_epoch, training_targets = model_api.train_epoch, model_api.training_targets
    verify_inference_contract = model_api.verify_inference_contract
    plan = read_json(plan_path)
    budget = ExecutionBudget.from_mapping(plan.get('execution'))
    guard = ExecutionGuard(budget, Path(data_directory))
    set_threads(budget)
    verify_records(plan['code'], code_root)
    if sha256(Path(data_directory) / 'manifest.json') != plan['data_manifest_sha256']:
        raise ValueError('Input manifest changed')
    job = plan['jobs'][index]
    name = job_name(job)
    out = Path(output_directory) / 'fits' / name
    out.mkdir(parents=True, exist_ok=False)
    train, val = [load_phase(data_directory, phase) for phase in ('train', 'selection')]
    bank = load_bank(data_directory)
    tx, vx = [tensors(ds, expand_sequence(ds, bank)) for ds in (train, val)]
    torch.manual_seed(job['seed'])
    rng = np.random.default_rng(job['seed'])
    model = build_model(job['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=job['lr'], weight_decay=1e-4)
    target, weight = training_targets(train, model), torch.from_numpy(train['weight'])
    prediction = predict(model, vx, val)
    if not np.array_equal(prediction, val['base']):
        raise AssertionError('Zero initialization must exactly reproduce B')
    score = selection_scores(val['y'], prediction, val['site_index'])
    initial = dict(epoch=0, state=copy.deepcopy(model.state_dict()), prediction=prediction.copy())
    values = dict(coarse=float(score.mean()), joint=float(score.mean()), lead1=float(score[0]),
                  lead7=float(score[1]), half_year=half_year_score(val, prediction))
    best = {key: dict(**initial, score=value) for key, value in values.items()}
    top = [dict(**initial, score=values['joint'])]
    report = dict(created_utc=timestamp(), name=name, **job, status='running',
                  plan_sha256=sha256(plan_path), code=plan['code'], data_manifest_sha256=plan['data_manifest_sha256'],
                  execution=budget.as_dict(), torch_version=torch.__version__,
                  parameters=sum(v.numel() for v in model.parameters()), max_epochs=plan['max_epochs'],
                  curve=[dict(epoch=0, score_by_lead=score.tolist(), joint_score=values['joint'],
                              half_year_score=values['half_year'], coarse_grid=True)])
    epoch, stale, reason = 0, 0, 'epoch_budget'
    try:
        guard.begin_training()
        with threadpool_limits(limits=budget.threads):
            for epoch in range(1, plan['max_epochs'] + 1):
                detail = train_epoch(model, optimizer, tx, target, weight, rng, guard)
                if epoch <= 24 or epoch % 4 == 0:
                    prediction = predict(model, vx, val)
                    score = selection_scores(val['y'], prediction, val['site_index'])
                    values = dict(coarse=float(score.mean()), joint=float(score.mean()), lead1=float(score[0]),
                                  lead7=float(score[1]), half_year=half_year_score(val, prediction))
                    report['curve'].append(dict(epoch=epoch, score_by_lead=score.tolist(), joint_score=values['joint'],
                                                half_year_score=values['half_year'], coarse_grid=epoch % 4 == 0, **detail))
                    item = dict(epoch=epoch, state=copy.deepcopy(model.state_dict()), prediction=prediction.copy())
                    for key in SINGLE_KEYS:
                        if key == 'coarse' and epoch % 4:
                            continue
                        improved = values[key] < best[key]['score']
                        if improved:
                            best[key] = dict(**item, score=values[key])
                        if key == 'coarse':
                            stale = 0 if improved else stale + 1
                    top = sorted([*top, dict(**item, score=values['joint'])], key=lambda row: (row['score'], row['epoch']))[:3]
                    if epoch % 4 == 0:
                        resources = guard.check()
                        write_json(out / 'progress.json', dict(name=name, epoch=epoch,
                                   policies=policy_epochs(best, top), resources=resources), replace=True)
                        if epoch % 4 == 0:
                            print(dict(job=name, epoch=epoch, joint_epoch=best['joint']['epoch'], seconds=resources['seconds']), flush=True)
                        if epoch >= 24 and stale >= 6:
                            reason = 'selection_patience'
                            break
                        if time.monotonic() - guard.start >= budget.training_seconds:
                            raise TimeoutError('Training deadline exceeded')
            guard.end_training()
            policies = policy_epochs(best, top)
            items = {b['epoch']: b for b in [*best.values(), *top]}
            checkpoints, replays = {}, {}
            folder = out / 'checkpoints'
            folder.mkdir()
            for selected_epoch, item in sorted(items.items()):
                path = folder / f'epoch-{selected_epoch:04d}.pt'
                torch.save(dict(model=model.specification(), state=item['state'], execution=budget.as_dict()), path)
                payload = torch.load(path, map_location='cpu', weights_only=True)
                reloaded = build_model(payload['model'])
                reloaded.load_state_dict(payload['state'])
                actual = predict(reloaded, vx, val)
                if not np.array_equal(actual, item['prediction']):
                    raise AssertionError('Checkpoint reload changes selection predictions')
                replays[selected_epoch] = actual
                checkpoints[str(selected_epoch)] = dict(path=str(path.relative_to(out)), sha256=sha256(path),
                                                         **verify_inference_contract(reloaded, vx, val))
            selected = combine_checkpoints(replays, policies)
            if best['joint']['score'] > best['coarse']['score'] + 1e-14:
                raise AssertionError('Fine selection lost a coarse checkpoint')
            np.testing.assert_allclose(selection_scores(val['y'], selected['leadwise'], val['site_index']),
                                       [best['lead1']['score'], best['lead7']['score']], rtol=0, atol=1e-14)
            save_npz(out / 'selection.npz', **selected)
            report.update(status='completed', stopped_epoch=epoch, stop_reason=reason, policies=policies,
                          best_scores={key: row['score'] for key, row in best.items()},
                          checkpoints=checkpoints, exact_reload=True, selection_sha256=sha256(out / 'selection.npz'),
                          resources=guard.check())
    except Exception as exc:
        report.update(status='stopped', error=repr(exc), stopped_epoch=epoch, elapsed_seconds=time.monotonic() - guard.start)
        guard.close()
        torch.save(dict(model=model.specification(), state=best['joint']['state'], execution=budget.as_dict()), out / 'partial-joint.pt')
    finally:
        guard.close()
        write_json(out / 'report.json', report)
    print({key: report[key] for key in ('name', 'status', 'resources', 'error') if key in report}, flush=True)
    if report['status'] != 'completed':
        raise RuntimeError(f"Training stopped: {report.get('error')}")
    return report
