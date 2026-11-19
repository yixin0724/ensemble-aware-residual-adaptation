"""Original input/response cases for gradient adaptation, with no asinh wrapper."""
from dataclasses import dataclass
import numbers

import numpy as np
import torch

from .mature_context_data import _calendar


@dataclass
class GradientEpisodeBatch:
    support_inputs: tuple[torch.Tensor, ...]
    support_residual: torch.Tensor
    support_mask: torch.Tensor
    query_inputs: tuple[torch.Tensor, ...]
    support_indices: np.ndarray
    query_indices: np.ndarray
    lead: int


class RawMatureSupport:
    """Use a date-only index table to expose raw R from mature cases only.

    Each batch contains one query per task. Query labels are never returned or
    read by batch(); a trainer may access them separately for its outer loss.
    A scorer may separately read them after prediction. No values from another
    phase are added automatically. Input/label arrays are caller-owned read-only
    references, and no fitted preprocessing or persistent optimizer is created.
    """

    def __init__(self, ds, inputs, indices, *, window_days=365):
        issue, mature, site = _calendar(ds)
        if isinstance(window_days, bool) or not isinstance(window_days, int) or window_days < 1:
            raise ValueError("Use a positive integer mature window")
        index = np.asarray(indices)
        if (index.ndim != 3 or index.shape[:2] != (len(issue), 2)
                or index.dtype.kind != "i" or (index < -1).any() or (index >= len(issue)).any()):
            raise ValueError("Expected signed [rows, two leads, slots] indices with -1 padding")
        if len(inputs) != 6 or not all(isinstance(x, torch.Tensor) and len(x) == len(issue)
                                     and x.dtype == torch.float32 and x.device.type == "cpu"
                                     and not x.requires_grad for x in inputs):
            raise ValueError("Retain the six aligned fixed float32 CPU input arrays")
        for key in ("y", "base", "scale"):
            if ds[key].shape != (len(issue), 2):
                raise ValueError("Original y, B and scale must align with both leads")
        if not np.isfinite(ds["scale"]).all() or (ds["scale"] <= 0).any():
            raise ValueError("Original standardization scales must be finite and positive")
        for start in range(0, len(issue), 512):
            take = index[start:start+512]
            valid, safe = take >= 0, np.maximum(take, 0)
            own = np.arange(start, start+len(take))
            for j in (0, 1):
                chosen = safe[:, j]
                age = issue[own, None]-mature[chosen, j]
                if np.any(valid[:, j] & ((site[chosen] != site[own, None]) | (age < 0)
                                        | (age > window_days) | (chosen == own[:, None]))):
                    raise ValueError("Support violates basin, maturity, window or query isolation")
                if index.shape[2] > 1:
                    both = valid[:, j, 1:] & valid[:, j, :-1]
                    if np.any(both & (mature[chosen[:, 1:], j] <= mature[chosen[:, :-1], j])):
                        raise ValueError("Support must be distinct and in chronological order")
                    if np.any(valid[:, j, 1:] & ~valid[:, j, :-1]):
                        raise ValueError("Padding must follow valid support records")
        self.ds, self.inputs, self.indices = ds, tuple(inputs), index
        self.window_days = window_days

    def __len__(self):
        return len(self.indices)

    def batch(self, rows, *, lead):
        if isinstance(lead, bool) or not isinstance(lead, numbers.Integral) or lead not in (1, 7):
            raise ValueError("Use explicit lead 1 or 7")
        own = np.asarray(rows)
        if own.ndim != 1 or not len(own) or own.dtype.kind not in "iu" or (own < 0).any() or (own >= len(self)).any():
            raise ValueError("Use a nonempty vector of existing query row indices")
        j = (1, 7).index(lead)
        take = self.indices[own, j]
        valid = take >= 0
        safe = torch.from_numpy(np.maximum(take, 0).astype(np.int64))
        mask = torch.from_numpy(valid)
        support = tuple(torch.where(mask.reshape(*mask.shape, *([1]*(x.ndim-1))),
                                    x[safe], torch.zeros((), dtype=x.dtype)) for x in self.inputs)
        residual = np.zeros(take.shape, dtype=np.float32)
        selected = take[valid]
        # Index labels only at genuine support entries; even padded query-zero
        # rows do not cause a query label to be read here.
        residual[valid] = ((self.ds["y"][selected, j]-self.ds["base"][selected, j])
                           / self.ds["scale"][selected, j]).astype(np.float32)
        if not np.isfinite(residual).all():
            raise ValueError("A requested mature response is nonfinite")
        return GradientEpisodeBatch(support, torch.from_numpy(residual), mask,
                                    tuple(x[own] for x in self.inputs), take, own, int(lead))
