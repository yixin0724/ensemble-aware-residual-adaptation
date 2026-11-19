"""Sparse, lead-specific mature support for the response-context prototype.

The archive is a fixed phase's already prepared rows. Index construction reads
dates and identities only. It is a cold-start, within-phase context and does
not claim a new observation stream outside the existing paired-row archive.
"""
import math

import numpy as np
import torch


FEATURE_WIDTH = 110  # state 77, season 4, B state 3, weather padded to 26
PACKED_WIDTH = FEATURE_WIDTH + 3  # asinh residual, mature age, valid mask


def _calendar(ds):
    issue = np.asarray(ds["issue"])
    target = np.asarray(ds["target_date"])
    site = np.asarray(ds["site_index"])
    if issue.ndim != 1 or not len(issue) or target.shape != (len(issue), 2) or site.shape != issue.shape:
        raise ValueError("Expected aligned dates, two leads, and basin identities")
    if issue.dtype.kind != "M" or target.dtype.kind != "M" or np.isnat(issue).any() or np.isnat(target).any():
        raise ValueError("Finite calendar dates are required")
    issue, target = issue.astype("datetime64[D]"), target.astype("datetime64[D]")
    if not np.array_equal(target, issue[:, None]+np.array([1, 7]).astype("timedelta64[D]")):
        raise ValueError("Retain the original D+1 and D+7 targets")
    if site.dtype.kind not in "iu" or (site < 0).any():
        raise ValueError("Nonnegative integer basin identities are required")
    return issue.astype(np.int64), (target+np.timedelta64(2, "D")).astype(np.int64), site


def support_indices(ds, *, window_days=365, max_points=64, check=None):
    """Uniform chronological subsample of each past mature within-phase set.

    The interval is [issue-window_days, issue] in label-arrival dates. Every
    query remains present; -1 pads a genuinely absent support item. For a set
    larger than max_points, floor-spaced ranks retain its first and last item.
    """
    for value in (window_days, max_points):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Positive integer support limits are required")
    if max_points < 2:
        raise ValueError("At least two slots are needed to retain both endpoints")
    issue, mature, site = _calendar(ds)
    output = np.full((len(issue), 2, max_points), -1, dtype=np.int32)
    available = np.zeros((len(issue), 2), dtype=np.int32)
    if len(issue) > np.iinfo(np.int32).max:
        raise ValueError("Archive exceeds the declared compact index format")
    for basin in np.unique(site):
        rows = np.flatnonzero(site == basin)
        rows = rows[np.argsort(issue[rows], kind="stable")]
        if np.any(np.diff(issue[rows]) <= 0):
            raise ValueError("Duplicate basin/issue rows are not an observation stream")
        for j in (0, 1):
            arrivals = mature[rows, j]
            lower = np.searchsorted(arrivals, issue[rows]-window_days, side="left")
            upper = np.searchsorted(arrivals, issue[rows], side="right")
            for number, row in enumerate(rows):
                n = int(upper[number]-lower[number])
                available[row, j] = n
                if n:
                    count = min(n, max_points)
                    if n <= max_points:
                        ranks = np.arange(n)
                    else:
                        # Integer arithmetic implements the declared floor grid.
                        ranks = np.arange(max_points, dtype=np.int64)*(n-1)//(max_points-1)
                    output[row, j, :count] = rows[lower[number]+ranks]
                if check is not None and number % 2048 == 0:
                    check()
    return output, available


def context_features(ds):
    """Reuse fixed outer preprocessing; no current or future response is read."""
    n = len(ds["issue"])
    expected = {"state": (n, 77), "season": (n, 2, 4), "base_state": (n, 2, 3),
                "path1": (n, 14), "path7": (n, 26)}
    for key, shape in expected.items():
        if ds[key].shape != shape or ds[key].dtype != np.float32 or not np.isfinite(ds[key]).all():
            raise ValueError("Invalid fixed context feature: "+key)
    short = np.pad(ds["path1"], ((0, 0), (0, 12)))
    return np.stack([np.concatenate((ds["state"], ds["season"][:, j],
        ds["base_state"][:, j], weather), axis=1)
        for j, weather in enumerate((short, ds["path7"]))], axis=1)


class SparseMatureContext:
    """Materialize only the requested batch of support pairs.

    A row-wise response transform may be stored for the entire archive, but
    only legal indices are exposed to the model. No response-dependent summary
    or fitted statistic is computed here. NaNs in unqueried response rows are
    allowed so that future-label isolation can be checked directly.
    """

    def __init__(self, ds, indices, *, window_days=365):
        issue, mature, site = _calendar(ds)
        index = np.asarray(indices)
        if index.ndim != 3 or index.shape[:2] != (len(issue), 2) or index.dtype.kind not in "iu":
            raise ValueError("Expected one two-lead sparse index table per archive row")
        if index.dtype.kind == "u" or (index < -1).any() or (index >= len(issue)).any():
            raise ValueError("Support indices must be signed, with only -1 as padding")
        if isinstance(window_days, bool) or not isinstance(window_days, int) or window_days < 1:
            raise ValueError("Invalid mature support window")
        if ds["y"].shape != (len(issue), 2) or ds["base"].shape != ds["y"].shape or ds["scale"].shape != ds["y"].shape:
            raise ValueError("Response archive is not aligned")
        if not np.isfinite(ds["scale"]).all() or (ds["scale"] <= 0).any():
            raise ValueError("Positive original response scales are required")
        # Validate provenance in chunks, without a full expanded support array.
        for start in range(0, len(issue), 1024):
            take = index[start:start+1024]
            mask = take >= 0
            safe = np.maximum(take, 0)
            own = np.arange(start, start+len(take))
            for j in (0, 1):
                chosen = safe[:, j]
                valid = mask[:, j]
                ages = issue[own, None]-mature[chosen, j]
                if np.any(valid & ((site[chosen] != site[own, None]) | (ages < 0) | (ages > window_days))):
                    raise ValueError("Support violates basin, maturity, or window contract")
                if np.any(valid & (chosen == own[:, None])):
                    raise ValueError("The current query response is never a support response")
        self.features = torch.from_numpy(context_features(ds))
        residual = np.arcsinh((ds["y"]-ds["base"])/ds["scale"]).astype(np.float32)
        self.residual = torch.from_numpy(residual)
        self.indices = torch.from_numpy(index.astype(np.int32, copy=False))
        self.issue = torch.from_numpy(issue)
        self.mature = torch.from_numpy(mature)
        self.window_days = window_days
        self.max_points = index.shape[2]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, take):
        indices = self.indices[take]
        dates = self.issue[take]
        if indices.ndim != 3:
            raise ValueError("Materialize a batch, not a scalar query")
        valid = indices >= 0
        safe = indices.clamp_min(0).long()
        leads = torch.arange(2).view(1, 2, 1)
        x = self.features[safe, leads]
        response = self.residual[safe, leads]
        age = dates[:, None, None]-self.mature[safe, leads]
        age = torch.log1p(age.clamp_min(0).float())/math.log1p(self.window_days)
        packed = torch.cat((x, response[..., None], age[..., None]), dim=-1)
        # where, not multiplication, prevents absent NaN responses propagating.
        packed = torch.where(valid[..., None], packed, torch.zeros_like(packed))
        if not bool(torch.isfinite(packed).all()):
            raise ValueError("A requested mature support contains a nonfinite value")
        return torch.cat((packed, valid[..., None].to(packed.dtype)), dim=-1)

    def archive_bytes(self):
        return sum(x.nelement()*x.element_size() for x in
                   (self.features, self.residual, self.indices, self.issue, self.mature))
