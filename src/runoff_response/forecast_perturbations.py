"""Coherent changes to the existing issued-precipitation path features.

These are model-response probes, not observed counterfactual rainfall/flow
pairs. The caller retains the original preprocessing and issue/history state.
"""
import numpy as np

from .raw_inputs import standardize


def path_features(prefix):
    """Rebuild the weather-only tail of raw_inputs.forecast_features exactly."""
    rain = np.asarray(prefix, dtype=np.float64)
    if rain.ndim != 2 or rain.shape[1] not in (4, 10) or not len(rain):
        raise ValueError("Expected four or ten precipitation storage positions")
    if not np.isfinite(rain).all() or np.any(rain < 0):
        raise ValueError("Finite nonnegative precipitation is required")
    columns = []
    for values in (rain[:, :-1].sum(axis=1), rain[:, :-1].max(axis=1), rain[:, -1]):
        columns.extend((values, np.log1p(values)))
    for j in range(rain.shape[1]):
        columns.extend((rain[:, j], np.log1p(rain[:, j])))
    return np.round(np.column_stack(columns).astype(float), 8)


def standardized_paths(precipitation, scalers):
    rain = np.asarray(precipitation, dtype=np.float64)
    if rain.ndim != 2 or rain.shape[1] != 10:
        raise ValueError("One coherent ten-position origin is required")
    return {key: standardize(path_features(rain[:, :length]), scalers[key])
            for key, length in (("path1", 4), ("path7", 10))}


def increase_precipitation(precipitation, *, multiplier=1.0, position=None, amount=0.0):
    """Return a changed copy; position is a zero-based storage index, not a date."""
    rain = np.asarray(precipitation, dtype=np.float64)
    if rain.ndim != 2 or rain.shape[1] != 10 or not np.isfinite(rain).all() or np.any(rain < 0):
        raise ValueError("Finite nonnegative ten-position precipitation is required")
    if not np.isfinite(multiplier) or multiplier < 1 or not np.isfinite(amount) or amount < 0:
        raise ValueError("Only finite nonnegative increases are defined")
    if position is not None and (isinstance(position, (bool, np.bool_))
                                 or not isinstance(position, (int, np.integer)) or not 0 <= position < 10):
        raise ValueError("Storage position must be an integer from zero through nine")
    result = rain.copy() * multiplier
    if position is None:
        result += amount
    else:
        result[:, position] += amount
    if not np.isfinite(result).all():
        raise FloatingPointError("The precipitation change overflowed")
    return result
