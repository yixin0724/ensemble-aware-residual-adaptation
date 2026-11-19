"""Date-aligned reuse of existing data; no new preprocessing or weather access."""
import numpy as np


def merge_banks(first, second):
    if not np.array_equal(first['sites'], second['sites']):
        raise ValueError('Historical bank site orders differ')
    for bank in (first, second):
        if not np.all(np.diff(bank['dates']) == np.timedelta64(1, 'D')):
            raise ValueError('Each historical bank must have a daily calendar')
        if bank['sequence'].shape != (len(bank['sites']), len(bank['dates']), 6):
            raise ValueError('Historical bank dimensions differ')
    common, i, j = np.intersect1d(first['dates'], second['dates'], return_indices=True)
    if not len(common) or not np.array_equal(first['sequence'][:, i], second['sequence'][:, j]):
        raise ValueError('Missing or inconsistent historical overlap')
    dates = np.union1d(first['dates'], second['dates'])
    if not np.all(np.diff(dates) == np.timedelta64(1, 'D')):
        raise ValueError('Merged calendar is not contiguous')
    sequence = np.empty((len(first['sites']), len(dates), 6), dtype=np.float32)
    for bank in (first, second):
        sequence[:, np.searchsorted(dates, bank['dates'])] = bank['sequence']
    return dict(sites=first['sites'].copy(), dates=dates, sequence=sequence), dict(
        common_days=len(common), first_common_day=str(common[0]), last_common_day=str(common[-1]),
        overlapping_history_bitwise_equal=True)


def remap_context(ds, original_bank, merged_bank, context_length=128):
    expected = ds['issue'] - np.timedelta64(2, 'D')
    original = ds['context']
    if np.any(original < context_length - 1) or np.any(original >= len(original_bank['dates'])):
        raise ValueError('Original historical context is out of range')
    if not np.array_equal(original_bank['dates'][original], expected):
        raise ValueError('Original context violates the issue cutoff')
    mapped = np.searchsorted(merged_bank['dates'], expected)
    if np.any(mapped >= len(merged_bank['dates'])) or not np.array_equal(merged_bank['dates'][mapped], expected):
        raise ValueError('Merged history cannot cover the requested cutoff')
    if np.any(mapped < context_length - 1):
        raise ValueError('Insufficient merged history')
    return mapped.astype(np.int32)


def phase_masks(issue, target):
    if target.shape != (len(issue), 2):
        raise ValueError('Expected paired leads')
    if not np.array_equal(target, issue[:, None] + np.array([1, 7]).astype('timedelta64[D]')):
        raise ValueError('Target lead or issue mismatch')
    mature = target + np.timedelta64(2, 'D')
    fit = (issue >= np.datetime64('2000-01-02')) & np.all(mature <= np.datetime64('2008-01-02'), axis=1)
    select = (issue >= np.datetime64('2008-01-02')) & np.all(mature <= np.datetime64('2009-01-02'), axis=1)
    later = (issue >= np.datetime64('2009-01-02')) & np.all(target <= np.datetime64('2014-12-31'), axis=1)
    if np.any(fit.astype(int) + select + later > 1):
        raise ValueError('Data roles overlap')
    return dict(train=fit, selection=select, development=later)


def equal_basin_weights(site, basins=44):
    if not len(site) or np.any(site < 0) or np.any(site >= basins):
        raise ValueError('Invalid fitting basin index')
    count = np.bincount(site, minlength=basins)
    if np.any(count == 0):
        raise ValueError('Every declared basin needs fitting labels')
    return (len(site) / (basins * count[site])).astype(np.float32)


def matching_order(source_site, source_issue, target_site, target_issue):
    source = [(int(s), int(d)) for s, d in zip(source_site, source_issue.astype(np.int64))]
    target = [(int(s), int(d)) for s, d in zip(target_site, target_issue.astype(np.int64))]
    if len(set(source)) != len(source) or len(set(target)) != len(target):
        raise ValueError('Duplicate site/issue pair')
    if set(source) != set(target):
        raise ValueError('Comparison does not use identical site/issue pairs')
    mapping = {key: i for i, key in enumerate(source)}
    return np.array([mapping[key] for key in target], dtype=np.int64)
