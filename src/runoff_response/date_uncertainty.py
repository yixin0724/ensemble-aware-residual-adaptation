"""Synchronized circular date-block sums, with exactly the original calendar length."""
import numpy as np


def circular_block_sums(series, starts, width):
    """Sum fixed-length circular block samples of a nonnegative daily series.

    Leading axis is the complete common date calendar; zero rows may represent
    no observed cases on a day. Remaining axes can be basins or forecast leads.
    All basins/leads share starts. The last block is truncated so each draw
    contains exactly len(series) dates, including multiplicities.
    """
    values = np.asarray(series, dtype=np.float64)
    starts = np.asarray(starts)
    if values.ndim < 1 or not len(values) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected finite nonnegative daily values")
    n = len(values)
    if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width <= n:
        raise ValueError("Block width must be an integer within the calendar")
    blocks = (n + width - 1) // width
    if starts.ndim != 2 or starts.shape[1] != blocks or starts.dtype.kind not in "iu" or not len(starts):
        raise ValueError("Starts must have one column per required block")
    if starts.min() < 0 or starts.max() >= n:
        raise ValueError("Block starts exceed the calendar")
    prefix = np.concatenate((np.zeros((1, *values.shape[1:])), np.cumsum(np.concatenate((values, values)), axis=0)), axis=0)
    result = np.zeros((len(starts), *values.shape[1:]), dtype=np.float64)
    for j in range(blocks):
        length = width if j < blocks - 1 else n - width * (blocks - 1)
        result += prefix[starts[:,j] + length] - prefix[starts[:,j]]
    return result
