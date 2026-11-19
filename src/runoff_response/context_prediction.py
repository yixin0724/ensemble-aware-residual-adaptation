"""Checkpoint prediction using the explicit model API that created its weights."""
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from .context_data import expand_sequence, load_bank, load_phase
from .io import ResourceGuard, read_json, save_npz, sha256, timestamp, verify_records, write_json
from .models import tensors
from .training import combine_checkpoints


def predict_job(data_directory, output_directory, lock_path, index, phase, code_root, model_api):
    build_model, predict = model_api.build_model, model_api.predict
    verify_inference_contract = model_api.verify_inference_contract
    guard = ResourceGuard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output = Path(output_directory)
    lock = read_json(lock_path)
    verify_records(lock['code'], code_root)
    if phase == 'development':
        evaluation = read_json(output / 'evaluation-lock.json')
        if evaluation['model_lock_sha256'] != sha256(lock_path):
            raise ValueError('Models differ from the evaluation lock')
        if evaluation['weights_sha256'] != sha256(output / 'combination-weights.json'):
            raise ValueError('Combination weights changed')
    job = lock['jobs'][index]
    folder = output / 'fits' / job['name']
    if sha256(folder / 'report.json') != job['report_sha256']:
        raise ValueError('Training report changed')
    report = read_json(folder / 'report.json')
    ds, bank = load_phase(data_directory, phase), load_bank(data_directory)
    inputs = tensors(ds, expand_sequence(ds, bank))
    forecasts, checks = {}, {}
    with threadpool_limits(limits=2):
        for epoch, checkpoint in report['checkpoints'].items():
            path = folder / checkpoint['path']
            if sha256(path) != checkpoint['sha256']:
                raise ValueError('Checkpoint changed')
            payload = torch.load(path, map_location='cpu', weights_only=True)
            model = build_model(payload['model'])
            model.load_state_dict(payload['state'])
            forecasts[int(epoch)] = predict(model, inputs, ds)
            checks[epoch] = verify_inference_contract(model, inputs, ds)
            guard.check()
    values = combine_checkpoints(forecasts, report['policies'])
    path = output / 'inference' / phase / f"{job['name']}.npz"
    save_npz(path, **values)
    record = dict(created_utc=timestamp(), name=job['name'], phase=phase, model_lock_sha256=sha256(lock_path),
                  data_manifest_sha256=sha256(Path(data_directory) / 'manifest.json'),
                  prediction_sha256=sha256(path), checkpoints_checked=checks, resources=guard.check())
    write_json(path.with_suffix('.json'), record)
    guard.close()
    print(dict(name=job['name'], phase=phase, resources=record['resources']), flush=True)
