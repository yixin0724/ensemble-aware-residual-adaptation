"""Finite, station-weighted learner implementations for the calendar study.

Callers provide explicit fitting and prediction rows. This module never selects
hyperparameters and never reads an evaluation label on its own.
"""
from dataclasses import dataclass
from pathlib import Path
import pickle
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import torch

from . import calendar_ensemble as method
from .io import save_npz, source_record, timestamp, write_json


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    return value


def encoded_score(value):
    value = float(value)
    if np.isnan(value):
        raise ValueError("NaN is not a selectable score")
    if np.isneginf(value):
        return dict(kind="negative_infinity", value=None)
    if np.isposinf(value):
        return dict(kind="positive_infinity", value=None)
    return dict(kind="finite", value=value)


def decoded_score(record):
    if record["kind"] == "negative_infinity":
        return float("-inf")
    if record["kind"] == "positive_infinity":
        return float("inf")
    return float(record["value"])


@dataclass
class Design:
    group: str
    variant: str
    horizon: int
    fit_rows: np.ndarray
    prediction_rows: np.ndarray
    weights: np.ndarray
    target: np.ndarray
    x_fit: np.ndarray
    x_predict: np.ndarray
    set_fit: tuple | None
    set_predict: tuple | None
    basis: dict
    scaler: method.Standardizer
    path_scaler: method.Standardizer | None

    def preprocessing(self):
        return json_value(dict(group=self.group, variant=self.variant,
            horizon=self.horizon, fit_rows=self.fit_rows, prediction_rows=self.prediction_rows,
            weights=self.weights, basis=self.basis,
            shared_mean=self.scaler.mean, shared_std=self.scaler.std,
            path_mean=None if self.path_scaler is None else self.path_scaler.mean,
            path_std=None if self.path_scaler is None else self.path_scaler.std))


def make_design(history, precipitation, permutations, horizon, phase, prediction_mask,
                group, variant="original", reference=None):
    """Fit transforms only on the explicit stage mask, optionally freezing them.

    Ablations pass the original design as reference, so they cannot alter its
    thresholds or normalizations. Mean replication is a separately fitted
    ordinary information control, not a post-hoc perturbation of a fitted model.
    """
    j = (1, 7).index(horizon)
    length = 4 if horizon == 1 else 10
    rows = np.flatnonzero(history["mask_" + phase][:, j])
    predict_rows = np.flatnonzero(prediction_mask)
    if not len(rows):
        raise ValueError("Empty legal fitting support")
    z = history["Z"][:, j]
    w = history["q7_state"][:, j]
    available = history["q7_available"]
    sites = history["site_index"][rows]
    weights = method.equal_station_weights(sites)
    original = np.asarray(precipitation[:, :, :length], dtype=float)
    if reference is not None:
        np.testing.assert_array_equal(reference.fit_rows, rows)
        basis = reference.basis
    else:
        basis = method.fit_basis(original[rows], w[rows], available[rows], sites)
    if variant == "mean":
        p = method.mean_replicated(original)
    elif variant == "shuffle":
        p = method.shuffled_trajectories(original, history["forecast_calendar_index"], permutations)
    elif variant in ("original", "no_interaction"):
        p = original
    else:
        raise ValueError("Unknown information variant: " + variant)
    feature_group = "Mpath" if group in ("Mset", "MsetMean") else group
    x = method.feature_groups(z, p, w, available, basis,
        no_threshold_interaction=variant == "no_interaction")[feature_group]
    scaler = reference.scaler if reference is not None else method.Standardizer.fit(x[rows], weights)
    x_fit = scaler.transform(x[rows])
    x_predict = scaler.transform(x[predict_rows])
    target = (history["y"][rows, j] - history["A"][rows, j]) / history["scale"][rows, j]
    if not all(np.isfinite(v).all() for v in (x_fit, x_predict, target)):
        raise ValueError("Nonfinite input or target on the declared support")
    inputs_fit = inputs_predict = path_scaler = None
    if group in ("Mset", "MsetMean"):
        path_scaler = (reference.path_scaler if reference is not None else
            method.Standardizer.fit(np.log1p(p[rows]).reshape(-1, length), np.repeat(weights / 5, 5)))
        inputs_fit = method.set_inputs(x_fit, p[rows], w[rows], available[rows], basis, path_scaler)
        inputs_predict = method.set_inputs(x_predict, p[predict_rows], w[predict_rows],
                                          available[predict_rows], basis, path_scaler)
    return Design(group, variant, horizon, rows, predict_rows, weights, target,
                  x_fit, x_predict, inputs_fit, inputs_predict, basis, scaler, path_scaler)


def start_fit(directory, design, specification, source_records):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "specification.json", dict(created_utc=timestamp(),
        model=specification, sources=source_records, preprocessing=design.preprocessing()))


def finish_fit(directory, design, specification, predictions, risks, started, guard, root, extra=None):
    directory = Path(directory)
    endpoints = sorted(predictions)
    if not endpoints or not all(np.isfinite(predictions[k]).all() for k in endpoints):
        raise ValueError("The fitted predictor has nonfinite or missing outputs")
    save_npz(directory / "predictions.npz", rows=design.prediction_rows,
             endpoints=np.asarray(endpoints), residual=np.stack([predictions[k] for k in endpoints]))
    outputs = [source_record(p, root) for p in sorted(directory.iterdir()) if p.is_file()]
    report = dict(created_utc=timestamp(), status="completed_finite_fit", specification=specification,
        fit_rows=len(design.fit_rows), prediction_rows=len(design.prediction_rows),
        features=design.x_fit.shape[1], training_risk_by_endpoint=risks,
        initial_zero_residual_risk=float(design.weights @ design.target**2),
        outputs=outputs, seconds=time.monotonic() - started, resources=guard.check())
    if extra:
        report.update(extra)
    write_json(directory / "report.json", json_value(report))
    return predictions, report


def fit_ridge(directory, design, regularization, guard, root, source_records):
    started = time.monotonic()
    specification = dict(learner="ridge", group=design.group, variant=design.variant,
        horizon=design.horizon, regularization=float(regularization))
    start_fit(directory, design, specification, source_records)
    model = method.Ridge.fit(design.x_fit, design.target, design.weights, regularization)
    train_prediction = model.predict(design.x_fit)
    risk = float(design.weights @ (train_prediction - design.target)**2)
    save_npz(Path(directory) / "model.npz", coefficient=model.coefficient,
             intercept=np.asarray(model.intercept), regularization=np.asarray(regularization))
    return finish_fit(directory, design, specification, {1: model.predict(design.x_predict)},
                      {1: risk}, started, guard, root)


def fit_tree(directory, design, leaves, endpoints, guard, root, source_records):
    started = time.monotonic()
    endpoints = sorted(set(map(int, endpoints)))
    specification = dict(learner="hgb", group=design.group, variant=design.variant,
        horizon=design.horizon, max_leaf_nodes=int(leaves), endpoints=endpoints,
        learning_rate=.05, min_samples_leaf=40, l2_regularization=1., max_bins=63,
        loss="squared_error", early_stopping=False, random_state=17,
        weight_normalization="equal_station_weights_times_training_row_count")
    start_fit(directory, design, specification, source_records)
    model = HistGradientBoostingRegressor(loss="squared_error", learning_rate=.05,
        max_iter=max(endpoints), max_leaf_nodes=leaves, min_samples_leaf=40,
        l2_regularization=1., max_bins=63, early_stopping=False, random_state=17)
    model.fit(design.x_fit, design.target, sample_weight=len(design.fit_rows) * design.weights)
    guard.check()
    if model.n_iter_ != max(endpoints):
        raise ValueError("The HGB trajectory ended before its declared checkpoint")
    with (Path(directory) / "model.pkl").open("xb") as stream:
        pickle.dump(model, stream, protocol=5)
    risks, predictions = {}, {}
    for endpoint, (train, prediction) in enumerate(zip(model.staged_predict(design.x_fit),
            model.staged_predict(design.x_predict)), start=1):
        if endpoint in endpoints:
            risks[endpoint] = float(design.weights @ (train - design.target)**2)
            predictions[endpoint] = prediction.copy()
        if endpoint % 64 == 0:
            guard.check()
    return finish_fit(directory, design, specification, predictions, risks,
                      started, guard, root)


def fit_set(directory, design, decay, seed, endpoints, guard, root, source_records):
    started = time.monotonic()
    endpoints = sorted(set(map(int, endpoints)))
    specification = dict(learner="set", group=design.group, variant=design.variant,
        horizon=design.horizon, weight_decay=float(decay), seed=int(seed), endpoints=endpoints,
        learning_rate=.001, batch_size=512, optimizer="AdamW", decay_all_parameters=True,
        sampling="per_epoch_uniform_random_permutation_without_replacement",
        risk="mean(training_row_count_times_fixed_equal_station_weight_times_squared_error)")
    start_fit(directory, design, specification, source_records)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    length = 4 if design.horizon == 1 else 10
    model = method.CompleteSetResidual(length, design.x_fit.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=decay)
    target = torch.as_tensor(design.target, dtype=torch.float32)
    weights = torch.as_tensor(len(design.fit_rows) * design.weights, dtype=torch.float32)
    zero = method.predict_set(model, design.set_fit)
    np.testing.assert_array_equal(zero, np.zeros(len(design.fit_rows)))
    risks, predictions, epoch_times, gradient_checks = {}, {}, [], {}
    parameter_count = sum(p.numel() for p in model.parameters())
    for epoch in range(1, max(endpoints) + 1):
        epoch_started = time.monotonic()
        model.train()
        permutation = rng.permutation(len(design.fit_rows))
        for start in range(0, len(permutation), 512):
            index = torch.as_tensor(permutation[start:start + 512], dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            residual = model(*(v[index] for v in design.set_fit))
            loss = (weights[index] * (residual - target[index]).square()).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite complete-residual training loss")
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not all(torch.isfinite(value).all() for value in gradients):
                raise FloatingPointError("Nonfinite set-model gradient")
            optimizer.step()
        epoch_times.append(time.monotonic() - epoch_started)
        if epoch == 1 or epoch in endpoints:
            train_prediction = method.predict_set(model, design.set_fit)
            risk = float(design.weights @ (train_prediction - design.target)**2)
            gradient_checks[epoch] = {name: float(p.grad.norm()) for name, p in model.named_parameters()
                                     if p.grad is not None}
            write_json(Path(directory) / f"epoch-{epoch:03d}.json", dict(epoch=epoch,
                weighted_training_risk=risk, seconds=time.monotonic() - started,
                last_batch_gradient_norms=gradient_checks[epoch]))
        if epoch in endpoints:
            risks[epoch] = risk
            predictions[epoch] = method.predict_set(model, design.set_predict)
            with (Path(directory) / f"model-{epoch:03d}.pt").open("xb") as stream:
                torch.save(model.state_dict(), stream)
        if epoch % 10 == 0:
            guard.check()
    return finish_fit(directory, design, specification, predictions, risks, started, guard, root,
        dict(parameters=parameter_count, epoch_seconds=epoch_times,
             gradient_checks=gradient_checks, zero_initialized_residual_verified=True))


def select_from_table(records):
    if not records:
        raise ValueError("No finite study configurations were supplied")
    # min retains the first item on exact ties, including negative infinity.
    return min(records, key=lambda item: decoded_score(item["selection_score"]))


def load_fit_predictions(directory):
    with np.load(Path(directory) / "predictions.npz", allow_pickle=False) as archive:
        return archive["rows"].copy(), {int(k): v.copy() for k, v in
            zip(archive["endpoints"], archive["residual"])}
