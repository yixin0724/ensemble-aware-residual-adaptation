"""Explicit historical window metadata; all preprocessing remains fixed."""
from pathlib import Path

import numpy as np

from .data import load_bank as original_bank, load_phase
from .io import read_json


def load_bank(data_directory):
    length=read_json(Path(data_directory)/'manifest.json').get('context_length',64)
    if not isinstance(length,int) or isinstance(length,bool) or length<1:
        raise ValueError('context_length must be a positive integer')
    bank=original_bank(data_directory)
    if not np.all(np.diff(bank['dates'])==np.timedelta64(1,'D')):
        raise ValueError('Historical bank is not a daily calendar')
    return {**bank,'_context_length':length}


def expand_sequence(ds,bank):
    length=bank.get('_context_length',64)
    if ds['context'].min()<length-1:
        raise ValueError('Insufficient requested historical context')
    if not np.array_equal(bank['dates'][ds['context']],ds['issue']-np.timedelta64(2,'D')):
        raise ValueError('Historical data exceeds the D-2 cutoff')
    result=bank['sequence'][ds['site_index'][:,None],ds['context'][:,None]+np.arange(1-length,1)]
    if not np.isfinite(result).all():raise ValueError('Nonfinite historical inputs')
    return result
