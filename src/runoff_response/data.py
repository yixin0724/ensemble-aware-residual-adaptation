"""Prepared-data contract. No downloads or refitting of preprocessing at load time."""
from pathlib import Path

import numpy as np

from .io import load_npz, read_json, sha256

LEADS = (1, 7)
PHASES = ('train', 'selection', 'calibration', 'development')
INPUT_WIDTHS = dict(state=(77,), season=(2, 4), path1=(14,), path7=(26,), base_state=(2, 3))


def load_phase(data_directory, phase):
    if phase not in PHASES:
        raise ValueError(phase)
    root = Path(data_directory)
    manifest = read_json(root / 'manifest.json')
    record = manifest['phases'][phase]
    path = root / record['path']
    if sha256(path) != record['sha256']:
        raise ValueError(f'{phase} data hash mismatch')
    ds = load_npz(path)
    n = len(ds['base'])
    for key, tail in INPUT_WIDTHS.items():
        if ds[key].shape != (n, *tail) or ds[key].dtype != np.float32 or not np.isfinite(ds[key]).all():
            raise ValueError(f'Invalid {key} in {phase}')
    for key in ('y', 'base', 'scale', 'q90'):
        if ds[key].shape != (n, 2) or not np.isfinite(ds[key]).all():
            raise ValueError(f'Invalid {key} in {phase}')
    if np.any(ds['scale'] <= 0) or np.any(ds['weight'] <= 0):
        raise ValueError('Scales and weights must be positive')
    if ds['site_index'].min() < 0 or ds['site_index'].max() >= len(manifest['sites']):
        raise ValueError('Unknown site index')
    for j, lead in enumerate(LEADS):
        if not np.array_equal(ds['target_date'][:, j], ds['issue'] + np.timedelta64(lead, 'D')):
            raise ValueError('Forecast issue and target are inconsistent')
    if 'target_start' in record:
        if ds['target_date'].min() < np.datetime64(record['target_start']) or ds['target_date'].max() > np.datetime64(record['target_end']):
            raise ValueError(f'Target crosses the {phase} boundary')
    return ds


def load_bank(data_directory):
    root = Path(data_directory)
    manifest = read_json(root / 'manifest.json')
    path = root / manifest['bank']['path']
    if sha256(path) != manifest['bank']['sha256']:
        raise ValueError('Sequence bank hash mismatch')
    bank = load_npz(path)
    if bank['sequence'].dtype != np.float32 or bank['sequence'].shape[2] != 6:
        raise ValueError('Expected six float32 historical channels')
    if not np.array_equal(bank['sites'], np.array(manifest['sites'])):
        raise ValueError('Sequence and target site order differs')
    return bank


def expand_sequence(ds, bank):
    if ds['context'].min() < 63:
        raise ValueError('Insufficient historical context')
    if not np.array_equal(bank['dates'][ds['context']], ds['issue'] - np.timedelta64(2, 'D')):
        raise ValueError('Historical data exceeds the D-2 cutoff')
    result = bank['sequence'][ds['site_index'][:, None], ds['context'][:, None] + np.arange(-63, 1)]
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite historical inputs')
    return result
