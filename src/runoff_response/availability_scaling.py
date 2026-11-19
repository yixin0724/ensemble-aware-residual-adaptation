"""Explicit conditioning of binary availability inputs; no fitted statistics.

The original recipe standardizes 35 binary availability indicators together
with continuous summaries. This optional variant keeps the same centered
indicators but removes division by their potentially small standard deviations.
It changes optimization conditioning, not which observations are available.
"""
import numpy as np


def centered_binary_state(state, frozen_statistics):
    """Return an independent array, changing only state columns 35:70.

    The expected binary inputs are verified by inversion of their already
    frozen transform. Continuous values, missing-value imputations and all
    other inputs are preserved. No labels or new fitted moments are needed.
    """
    values = np.asarray(state)
    mean = np.asarray(frozen_statistics['mean'], dtype=np.float64)
    std = np.asarray(frozen_statistics['std'], dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 77 or mean.shape != (77,) or std.shape != (77,):
        raise ValueError('Expected the declared 77-column state and its frozen statistics')
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError('State must use floating point storage')
    if not np.isfinite(values).all() or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Finite state and valid positive frozen scales are required')
    binary = values[:, 35:70].astype(np.float64) * std[35:70] + mean[35:70]
    rounded = np.rint(binary)
    if not np.isin(rounded, [0., 1.]).all() or np.max(np.abs(binary - rounded), initial=0.) > 1e-6:
        raise ValueError('The declared availability columns do not recover binary indicators')
    result = values.copy()
    result[:, 35:70] = (values[:, 35:70].astype(np.float64) * std[35:70]).astype(values.dtype)
    if np.max(np.abs(result[:, 35:70]), initial=0.) > 1 + 1e-6:
        raise ValueError('Centered availability magnitude exceeds the binary range')
    return result
