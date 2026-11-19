"""Run existing residual families with explicit prepared inputs and definitions.

This CPU adapter owns no study paths, model menu, seed menu, or phase release.
It preserves the established numerical kernels and permits fitting only on
the prepared bundle's declared train/refit phases. It is not a study controller.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import dense, entity_sharing, output_aligned_components, scaled_components
from .io import sha256
from .models import tensors
from .prepared_input_bundle import PreparedInputBundle


APIS = dict(original=dense, scaled=scaled_components,
            aligned=output_aligned_components, entity=entity_sharing)


@dataclass
class PreparedResidualBatch:
    family: str
    phase: str
    dataset: dict
    inputs: list

    def fingerprint(self):
        digest = hashlib.sha256()
        digest.update((self.family + ":" + self.phase).encode())
        arrays = [("dataset:" + key, self.dataset[key]) for key in sorted(self.dataset)]
        arrays += [("tensor:" + str(i), value.detach().cpu().numpy()) for i, value in enumerate(self.inputs)]
        for name, value in arrays:
            array = np.ascontiguousarray(value)
            digest.update(name.encode())
            digest.update(str((array.dtype.str, array.shape)).encode())
            digest.update(memoryview(array.view(np.uint8)))
        return digest.hexdigest()


class PreparedResidualRuntime:
    """Prepare and run only the family definitions supplied by the caller."""

    def __init__(self, bundle, families):
        if not isinstance(bundle, PreparedInputBundle) or not families:
            raise ValueError("An explicit input bundle and nonempty family map are required")
        self.bundle = bundle
        self.families = deepcopy(families)
        self._canonical = {}
        for name, definition in self.families.items():
            if not isinstance(name, str) or not name or set(definition) != {"origin", "model"}:
                raise ValueError("Each named family needs its origin and complete model definition")
            origin = definition["origin"]
            if origin not in APIS:
                raise ValueError("Unknown residual implementation origin")
            if origin == "entity" and definition["model"].get("basin_ids") != bundle.sites:
                raise ValueError("Entity parameters must follow the explicit basin order")

    def api(self, family):
        if family not in self.families:
            raise ValueError("The requested family is not in this programme")
        return APIS[self.families[family]["origin"]]

    def _specification(self, family):
        if family not in self._canonical:
            # Resolve public model defaults without changing a training RNG.
            with torch.random.fork_rng(devices=[]):
                model = self.api(family).build_model(self.families[family]["model"])
                self._canonical[family] = model.specification()
        return self._canonical[family]

    def _check_model(self, family, model):
        if model.specification() != self._specification(family):
            raise ValueError("Model specification differs from the declared family")
        if any(value.device.type != "cpu" for value in model.parameters()):
            raise ValueError("This runtime preserves the CPU numerical contract")

    def prepare(self, phase, family, *, indices=None):
        self.api(family)
        if phase in ("train", "refit"):
            ds = self.bundle.paired(phase)
            bank = self.bundle.training_bank()
            scales = self.bundle.scales_for(phase, ds)
        else:
            ds, bank, _, _ = self.bundle.grid(phase)
            scales = ds["scale_info"]
        if indices is None:
            indices = np.arange(len(ds["issue"]), dtype=np.int64)
        else:
            indices = np.asarray(indices)
            if indices.dtype.kind not in "iu" or indices.ndim != 1:
                raise ValueError("Row indices must be a vector of integers")
        sequence = self.bundle.history_batch(ds, bank, indices)
        subset = {key: value[indices] for key, value in ds.items()}
        values = tensors(subset, sequence)
        origin = self.families[family]["origin"]
        if origin in ("scaled", "aligned"):
            values.append(torch.from_numpy(scales[indices]))
        elif origin == "entity":
            values = entity_sharing.append_basin_indices(
                values, subset["site_index"], self.bundle.sites, self.bundle.sites)
        return PreparedResidualBatch(family, phase, subset, values)

    def initial(self, family, *, learning_rate, seed, weight_decay):
        if not np.isfinite(learning_rate) or learning_rate <= 0 or not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("AdamW needs a positive learning rate and nonnegative weight decay")
        if not isinstance(seed, int):
            raise ValueError("Use an explicit integer training seed")
        api = self.api(family)
        torch.manual_seed(seed)
        model = api.build_model(self.families[family]["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        return model, optimizer, np.random.default_rng(seed)

    def train_epoch(self, model, optimizer, prepared, rng, guard):
        if prepared.phase not in ("train", "refit"):
            raise ValueError("An independently issued prediction grid is not a fitting phase")
        self._check_model(prepared.family, model)
        ds = prepared.dataset
        if not np.isfinite(ds["y"]).all() or not np.isfinite(ds["weight"]).all() or (ds["weight"] <= 0).any():
            raise ValueError("Fitting needs finite mature labels and positive weights")
        api = self.api(prepared.family)
        target = api.training_targets(ds, model)
        return api.train_epoch(model, optimizer, prepared.inputs, target,
                               torch.from_numpy(ds["weight"]), rng, guard)

    def predict(self, model, prepared):
        self._check_model(prepared.family, model)
        return self.api(prepared.family).predict(model, prepared.inputs, prepared.dataset)

    def load_frozen(self, path, family, *, expected_sha256):
        if sha256(path) != expected_sha256:
            raise ValueError("Saved model does not match its declared source")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["model"] != self._specification(family):
            raise ValueError("Saved model belongs to a different declared family")
        with torch.random.fork_rng(devices=[]):
            model = self.api(family).build_model(payload["model"])
        model.load_state_dict(payload["state"])
        return model

    def save_training_state(self, path, prepared, model, optimizer, rng, *, completed_epoch):
        if prepared.phase not in ("train", "refit") or not isinstance(completed_epoch, int) or completed_epoch < 0:
            raise ValueError("Save a completed epoch of a declared fitting phase")
        self._check_model(prepared.family, model)
        payload = dict(format="prepared_residual_training_state_v1", family=prepared.family,
            definition=self.families[prepared.family], phase=prepared.phase,
            completed_epoch=completed_epoch, input_specification=self.bundle.spec,
            prepared_fingerprint=prepared.fingerprint(),
            model=model.specification(), state=model.state_dict(), optimizer=optimizer.state_dict(),
            torch_rng=torch.get_rng_state(), numpy_rng=deepcopy(rng.bit_generator.state))
        with Path(path).open("xb") as stream:
            torch.save(payload, stream)
        return sha256(path)

    def restore_training_state(self, path, prepared, *, expected_sha256):
        if sha256(path) != expected_sha256:
            raise ValueError("Training state does not match its declared source")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        family = payload["family"]
        if (payload.get("format") != "prepared_residual_training_state_v1"
                or family not in self.families or payload["definition"] != self.families[family]
                or payload["input_specification"] != self.bundle.spec
                or payload["model"] != self._specification(family)
                or payload["phase"] not in ("train", "refit")
                or family != prepared.family or payload["phase"] != prepared.phase
                or payload["prepared_fingerprint"] != prepared.fingerprint()):
            raise ValueError("Training state belongs to another explicit programme")
        model = self.api(family).build_model(payload["model"])
        model.load_state_dict(payload["state"])
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.load_state_dict(payload["optimizer"])
        rng = np.random.default_rng()
        rng.bit_generator.state = payload["numpy_rng"]
        torch.set_rng_state(payload["torch_rng"])
        return model, optimizer, rng, payload["completed_epoch"], payload["phase"]


def joint_basin_score(dataset, prediction, mask, *, minimum_per_basin):
    """Preserve the existing equal-basin, then equal-lead log RMSE score."""
    if (minimum_per_basin < 1 or mask.dtype != bool or mask.shape != prediction.shape
            or prediction.ndim != 2 or prediction.shape[1] != 2
            or prediction.shape != dataset["base"].shape):
        raise ValueError("The declared scoring support or prediction dimensions differ")
    if not np.isfinite(prediction[mask]).all() or not np.isfinite(dataset["y"][mask]).all():
        raise ValueError("Scored predictions and targets must be finite")
    by_lead, counts = [], []
    for j in (0, 1):
        values, ns = [], []
        for site in np.unique(dataset["site_index"]):
            take = mask[:, j] & (dataset["site_index"] == site)
            n = int(take.sum())
            if n < minimum_per_basin:
                raise ValueError("Insufficient declared selection support")
            error = prediction[take, j] - dataset["y"][take, j]
            sse = float(error @ error)
            if not np.isfinite(sse) or sse <= 0:
                raise ValueError("Selection requires finite positive squared error")
            values.append(.5 * np.log(sse / n))
            ns.append(n)
        by_lead.append(float(np.mean(values)))
        counts.append(ns)
    return dict(by_lead=by_lead, joint=float(np.mean(by_lead)), counts=counts)


def select_joint_checkpoint(family, dataset, mask, *, learning_rates, epochs,
                            seeds, prediction_loader, minimum_per_basin):
    """Choose a shared epoch/rate from caller-supplied, fixed member arrays."""
    learning_rates, epochs, seeds = tuple(learning_rates), tuple(epochs), tuple(seeds)
    for values in (learning_rates, epochs, seeds):
        if not values or len(set(values)) != len(values):
            raise ValueError("Selection menus must be nonempty and unique")
    if (any(not np.isfinite(value) or value <= 0 for value in learning_rates)
            or any(not isinstance(value, int) or value < 0 for value in epochs)
            or any(not isinstance(value, int) for value in seeds)):
        raise ValueError("Declare positive learning rates, nonnegative integer epochs and integer seeds")
    rows = []
    for learning_rate in learning_rates:
        for epoch in epochs:
            members = [prediction_loader(learning_rate, epoch, seed) for seed in seeds]
            if any(not isinstance(p, np.ndarray) or p.shape != dataset["base"].shape for p in members):
                raise ValueError("A declared member prediction is missing or misaligned")
            prediction = np.mean(np.stack(members), axis=0)
            rows.append(dict(kind=family, learning_rate=learning_rate, epoch=epoch,
                score=joint_basin_score(dataset, prediction, mask,
                                       minimum_per_basin=minimum_per_basin)))
    chosen = min(rows, key=lambda row: (row["score"]["joint"], row["epoch"],
                                       learning_rates.index(row["learning_rate"])))
    return chosen, rows
