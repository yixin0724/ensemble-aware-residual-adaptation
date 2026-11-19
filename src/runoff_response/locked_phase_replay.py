"""Replay fixed models on a separately identified phase, without fitting.

An explicit evaluation plan replaces assumptions about directory names. The
plan must link evaluation preprocessing to the original training manifest and
declare its evidence status. This interface does not fit combination weights.
"""
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .configured_training import combine_checkpoints
from .context_data import load_phase, load_bank, expand_sequence
from .execution import ExecutionBudget, ExecutionGuard, set_threads
from .io import load_npz, read_json, save_npz, sha256, source_record, timestamp, verify_records, write_json
from .models import tensors

APIS = ('contribution', 'distributional_residual', 'occurrence_resolution',
        'threshold_conditional', 'component_optimization')
POLICIES = ('joint', 'top3', 'leadwise')


def replay(*, data_directory, study_directory, model_lock_path, evaluation_plan_path,
           index, output_directory, code_root=None, reference_path=None):
    code = Path(code_root).resolve() if code_root else Path(__file__).resolve().parents[2]
    data, study, output = map(lambda p: Path(p).resolve(), (data_directory, study_directory, output_directory))
    model_lock_path, evaluation_plan_path = Path(model_lock_path), Path(evaluation_plan_path)
    plan, lock = read_json(evaluation_plan_path), read_json(model_lock_path)
    if plan.get('format') != 'locked_phase_replay_v1' or plan.get('api') not in APIS:
        raise ValueError('Unsupported replay plan or model API')
    if plan.get('evidence') not in ('reused_development', 'fixed_confirmation', 'implementation_replay'):
        raise ValueError('Declare the evidence status explicitly')
    phase = plan.get('phase')
    if phase not in ('selection', 'calibration', 'development'):
        raise ValueError('Unexpected phase key')
    policies = plan.get('policies')
    if not policies or len(set(policies)) != len(policies) or not set(policies) <= set(POLICIES):
        raise ValueError('Declare valid policies before replay')
    if (sha256(model_lock_path) != plan['model_lock_sha256'] or
        sha256(data / 'manifest.json') != plan['evaluation_data_manifest_sha256']):
        raise ValueError('Model or evaluation data differs from the replay plan')
    manifest = read_json(data / 'manifest.json')
    training_hash = lock['data_manifest_sha256']
    if plan['training_data_manifest_sha256'] != training_hash:
        raise ValueError('Plan does not identify the fitted training data')
    if plan['evaluation_data_manifest_sha256'] != training_hash and manifest.get('training_manifest_sha256') != training_hash:
        raise ValueError('Separate phase does not identify the fitted preprocessing origin')
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(lock['jobs']):
        raise ValueError('Model index is outside the frozen list')
    job = lock['jobs'][index]
    folder = study / 'fits' / job['name']
    report_path = folder / 'report.json'
    if sha256(report_path) != job['report_sha256']:
        raise ValueError('Fitted report differs from the model lock')
    fitted = read_json(report_path)
    if fitted['status'] != 'completed' or fitted['data_manifest_sha256'] != training_hash:
        raise ValueError('Model fit is incomplete or uses another training manifest')
    runtime = [r for r in fitted['code'] if r['path'].startswith('src/')]
    if not runtime:
        raise ValueError('Missing fitted runtime provenance')
    verify_records(runtime, code)
    verify_records(plan['code'], code)
    api = import_module('runoff_response.' + plan['api'])
    budget = ExecutionBudget.from_mapping(lock['execution'])
    if fitted['execution'] != budget.as_dict():
        raise ValueError('Execution metadata differs from the fitted model')
    chosen = {p: fitted['policies'][p] for p in policies}
    epochs = sorted({e for row in chosen.values() for e in row})
    output.mkdir(parents=True, exist_ok=False)
    guard = None
    result = dict(created_utc=timestamp(), status='running', name=job['name'], phase=phase,
        evidence=plan['evidence'], evaluation_plan_sha256=sha256(evaluation_plan_path),
        data_manifest_sha256=sha256(data / 'manifest.json'), model_lock_sha256=sha256(model_lock_path),
        training_data_manifest_sha256=training_hash, execution=budget.as_dict())
    try:
        set_threads(budget)
        guard = ExecutionGuard(budget, output)
        ds = load_phase(data, phase)
        inputs = tensors(ds, expand_sequence(ds, load_bank(data)))
        values, checks, records = {}, {}, []
        with threadpool_limits(limits=budget.threads):
            for epoch in epochs:
                entry = fitted['checkpoints'][str(epoch)]
                path = folder / entry['path']
                if sha256(path) != entry['sha256']:
                    raise ValueError('Checkpoint changed')
                saved = torch.load(path, map_location='cpu', weights_only=True)
                if saved['execution'] != budget.as_dict():
                    raise ValueError('Checkpoint execution identity changed')
                model = api.build_model(saved['model'])
                model.load_state_dict(saved['state'])
                values[epoch] = api.predict(model, inputs, ds)
                checks[str(epoch)] = api.verify_inference_contract(model, inputs, ds)
                records.append(source_record(path, study))
                guard.check()
        forecasts = combine_checkpoints(values, chosen)
        expected_record = None
        if reference_path is not None:
            reference_path = Path(reference_path)
            metadata = read_json(reference_path.with_suffix('.json'))
            if (sha256(reference_path) != metadata['prediction_sha256'] or
                metadata['data_manifest_sha256'] != result['data_manifest_sha256'] or
                metadata['model_lock_sha256'] != result['model_lock_sha256']):
                raise ValueError('Reference predictions have another data or model identity')
            expected = load_npz(reference_path)
            for p in policies:
                np.testing.assert_array_equal(forecasts[p], expected[p])
            expected_record = dict(prediction_sha256=sha256(reference_path), exact=True)
        path = output / 'predictions.npz'
        save_npz(path, **forecasts)
        imported = [Path(m.__file__).resolve() for name, m in sys.modules.items()
                    if name.startswith('runoff_response') and getattr(m, '__file__', None)]
        if not all(p.is_relative_to(code) for p in imported):
            raise RuntimeError('Imported model code from outside the requested package')
        result.update(status='completed', rows=len(ds['base']), policies=chosen, contracts=checks,
            checkpoints=records, prediction_sha256=sha256(path), reference=expected_record,
            imported_modules=[str(p.relative_to(code)) for p in imported], resources=guard.check())
    except Exception as exc:
        result.update(status='stopped', error=repr(exc))
        raise
    finally:
        if guard is not None:
            guard.close()
        write_json(output / 'report.json', result)
    return result
