"""Small, comparable complete-residual models for a fixed forecast calendar.

Weather has axes (publication row, member, forecast day). The control member is
index zero; only the four perturbations are treated as an unordered set.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

GROUPS = ("M0", "Mmu", "Mday", "Mpath", "MH")
LAMBDAS = (0.001, 0.01, 0.1, 1., 10.)
GAMMAS = (0., 0.25, 0.5, 1.)
TREE_LEAVES = (7, 15)
TREE_STAGES = (128, 256, 512)
SET_DECAYS = (0.001, 0.01)
SET_EPOCHS = (40, 80, 160)
SEEDS = (17, 29, 43)


def equal_station_weights(site_index):
    labels, inverse, counts = np.unique(site_index, return_inverse=True, return_counts=True)
    return 1. / (len(labels) * counts[inverse])


def weighted_quantile(values, weights, probability):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    if values.ndim != 1 or weights.shape != values.shape or not len(values):
        raise ValueError("Weighted quantiles need a nonempty one-dimensional sample")
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid quantile support")
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = np.searchsorted(cumulative, probability * cumulative[-1], side="left")
    return float(values[order[min(int(index), len(values) - 1)]])


def exposures(precipitation):
    p = np.asarray(precipitation, dtype=float)
    if p.ndim != 3 or p.shape[1] != 5 or p.shape[2] not in (4, 10):
        raise ValueError("A complete five-member four/ten-day prefix is required")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Raw physical precipitation must be finite and nonnegative")
    length = p.shape[2]
    kernels = np.stack((np.ones(length), np.arange(1, length + 1) / length))
    return np.einsum("nml,rl->nmr", p, kernels)


def fit_basis(precipitation, w, available, sites):
    sites = np.asarray(sites)
    weights = equal_station_weights(sites)
    available = np.asarray(available, bool)
    if available.any():
        ww = weights[available] / weights[available].sum()
        center = float(ww @ np.asarray(w)[available])
        scale = float(np.sqrt(ww @ (np.asarray(w)[available] - center)**2))
        if scale < 1e-12:
            scale = 1.
    else:
        center, scale = 0., 1.
    u = exposures(precipitation)[:, 1:]
    thresholds = np.zeros((2, 2))
    active = np.zeros((2, 2), dtype=bool)
    support = []
    member_weights = np.repeat(weights / 4, 4)
    for r in range(2):
        values = u[:, :, r].reshape(-1)
        positive = values > 0
        support.append(dict(window=r, positive_member_rows=int(positive.sum()),
                            sites_with_positive=int(len(np.unique(sites[np.any(u[:, :, r] > 0, axis=1)])))))
        if positive.any():
            for a, quantile in enumerate((.5, .8)):
                thresholds[r, a] = weighted_quantile(values[positive], member_weights[positive], quantile)
                active[r, a] = a == 0 or thresholds[r, a] != thresholds[r, 0]
    return dict(w_center=center, w_scale=scale, thresholds=thresholds, active=active, support=support)


def recent_state(w, available, basis):
    return np.where(available, (np.asarray(w) - basis["w_center"]) / basis["w_scale"], 0.)


def threshold_gaps(precipitation, basis):
    u = exposures(precipitation)[:, 1:]
    threshold = np.asarray(basis["thresholds"], dtype=float)
    gap = np.maximum(u[:, :, :, None] - threshold[None, None, :, :], 0.).mean(axis=1)
    gap -= np.maximum(u.mean(axis=1)[:, :, None] - threshold[None, :, :], 0.)
    tolerance = 16 * np.finfo(float).eps * (u.max(axis=1)[:, :, None] + threshold[None, :, :] + 1)
    if np.any(gap < -tolerance):
        raise AssertionError("A convex positive-part Jensen gap became negative")
    gap = np.maximum(gap, 0.) * np.asarray(basis["active"])[None]
    return gap.reshape(len(u), 4)


def feature_groups(z, precipitation, w, available, basis, *, no_threshold_interaction=False):
    p = np.asarray(precipitation, float)
    u = exposures(p)
    state = recent_state(w, available, basis)
    ordinary = p[:, 1:]
    mean = np.log1p(p.mean(axis=1))
    day = np.concatenate([np.log1p(value) for value in (p[:, 0], ordinary.mean(axis=1),
        ordinary.std(axis=1, ddof=0), ordinary.min(axis=1), ordinary.max(axis=1))]
        + [(ordinary == 0).mean(axis=1)], axis=1)
    pu = u[:, 1:]
    path = np.column_stack(tuple(np.log1p(value) for value in (u[:, 0], pu.mean(axis=1),
        pu.std(axis=1, ddof=0), pu.min(axis=1), pu.max(axis=1))) + ((pu == 0).mean(axis=1),))
    path_with_state = np.column_stack((path, state[:, None] * path))
    gap = threshold_gaps(p, basis)
    interaction = state[:, None] * gap
    if no_threshold_interaction:
        interaction = np.zeros_like(interaction)
    result = {"M0": np.asarray(z, float)}
    result["Mmu"] = np.column_stack((result["M0"], mean))
    result["Mday"] = np.column_stack((result["Mmu"], day))
    result["Mpath"] = np.column_stack((result["Mday"], path_with_state))
    result["MH"] = np.column_stack((result["Mpath"], gap, interaction))
    return result


def mean_replicated(precipitation):
    p = np.asarray(precipitation)
    return np.repeat(p.mean(axis=1, keepdims=True), 5, axis=1)


def calendar_permutations(origins, seed=1701):
    result = np.empty((len(origins), 4, 10), dtype=np.int64)
    for i, origin in enumerate(origins):
        text = str(origin)
        if len(text) != 10 or not text.isdigit() or not text.endswith("00"):
            raise ValueError("Permutation origins must use the frozen YYYYMMDD00 identity")
        day = int(text[:8])
        rng = np.random.default_rng(np.random.SeedSequence([seed, day]))
        for j in range(10):
            result[i, :, j] = rng.permutation(4)
    return result


def shuffled_trajectories(precipitation, calendar_index, permutations):
    p = np.asarray(precipitation)
    chosen = permutations[np.asarray(calendar_index), :, :p.shape[2]]
    result = p.copy()
    result[:, 1:] = np.take_along_axis(p[:, 1:], chosen, axis=1)
    return result


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x, weights):
        x, weights = np.asarray(x, float), np.asarray(weights, float)
        if x.ndim != 2 or not np.isfinite(x).all() or np.any(weights <= 0):
            raise ValueError("Feature fitting requires finite training data")
        weights = weights / weights.sum()
        mean = weights @ x
        std = np.sqrt(weights @ (x - mean)**2)
        std[std < 1e-12] = 1.
        return cls(mean, std)

    def transform(self, x):
        return (np.asarray(x, float) - self.mean) / self.std


@dataclass
class Ridge:
    coefficient: np.ndarray
    intercept: float
    regularization: float

    @classmethod
    def fit(cls, x, target, weights, regularization):
        x, target, weights = np.asarray(x, float), np.asarray(target, float), np.asarray(weights, float)
        weights = weights / weights.sum()
        mx, my = weights @ x, float(weights @ target)
        centered = x - mx
        gram = centered.T @ (weights[:, None] * centered)
        rhs = centered.T @ (weights * (target - my))
        coefficient = np.linalg.solve(gram + regularization * np.eye(x.shape[1]), rhs)
        return cls(coefficient, my - float(mx @ coefficient), regularization)

    def predict(self, x):
        return np.asarray(x) @ self.coefficient + self.intercept


def published(a, scale, residual, gamma):
    point = np.maximum(0., np.asarray(a) + np.asarray(scale) * np.asarray(residual))
    return (1 - gamma) * a + gamma * point


def mean_log_rmse(prediction, target, sites):
    prediction, target = np.asarray(prediction), np.asarray(target)
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Scoring requires finite complete support")
    values = []
    for site in np.unique(sites):
        error = prediction[sites == site] - target[sites == site]
        mse = float(error @ error / len(error))
        # An exact hit is valid. Preserve the extended-real score instead of
        # discarding its basin or introducing an arbitrary positive floor.
        values.append(float("-inf") if mse == 0 else .5 * np.log(mse))
    return float(np.mean(values))


class CompleteSetResidual(nn.Module):
    def __init__(self, length, shared_features):
        super().__init__()
        def encoder():
            return nn.Sequential(nn.Linear(length + 2, 16), nn.SiLU(), nn.Linear(16, 8), nn.SiLU())
        self.perturbation = encoder()
        self.control = encoder()
        self.readout = nn.Sequential(nn.Linear(shared_features + 24, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, shared, paths, state):
        repeated = state[:, None, :].expand(-1, 4, -1)
        hidden = self.perturbation(torch.cat((paths[:, 1:], repeated), dim=-1))
        control = self.control(torch.cat((paths[:, 0], state), dim=-1))
        encoded = torch.cat((hidden.mean(dim=1), hidden.amax(dim=1), control, shared), dim=-1)
        return self.readout(encoded).squeeze(-1)


def set_inputs(shared, precipitation, w, available, basis, path_scaler):
    paths = path_scaler.transform(np.log1p(precipitation).reshape(-1, precipitation.shape[2])).reshape(precipitation.shape)
    state = np.column_stack((recent_state(w, available, basis), np.asarray(available, float)))
    return tuple(torch.as_tensor(np.asarray(value, dtype=np.float32)) for value in (shared, paths, state))


def predict_set(model, inputs, batch_size=2048):
    parts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(inputs[0]), batch_size):
            parts.append(model(*(v[start:start + batch_size] for v in inputs)).numpy().astype(float))
    return np.concatenate(parts)
