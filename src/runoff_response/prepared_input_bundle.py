"""Load calendar-bounded prepared inputs through explicit paths and hashes.

This reader does not fit preprocessing, open undeclared phases, select models,
or authorize a new evaluation. The study controller supplies its approved
bundle. All file paths are relative to the caller's source root.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np

from .context_data import expand_sequence, load_bank
from .data import load_phase
from .io import load_npz, read_json, sha256
from .refreshed_data import equal_basin_weights


IDENTITY = ("issue", "target_date", "site_index")


def _day(value):
    result = np.datetime64(value, "D")
    if np.isnat(result):
        raise ValueError("Calendar limits must be actual dates")
    return result


class PreparedInputBundle:
    """Keep the existing array contract while removing old-study globals."""

    def __init__(self, source_root, specification):
        self.root = Path(source_root).resolve()
        value = read_json(specification) if isinstance(specification, (str, Path)) else specification
        self.spec = deepcopy(value)
        expected = dict(units="mm/day", leads=[1, 7], context_length=128,
                        historical_cutoff_days=2, observation_delay_days=2)
        if self.spec.get("format") != "runoff_response_prepared_input_bundle_v1" or self.spec.get("contract") != expected:
            raise ValueError("Unexpected prepared-input task contract")
        self.sites = list(self.spec["sites"])
        if len(self.sites) < 2 or len(set(self.sites)) != len(self.sites):
            raise ValueError("A fixed, unique multi-basin order is required")
        self.training, self.training_manifest = self._directory(self.spec["training"])
        self.scales, self.scale_manifest = self._directory(self.spec["scales"], scale=True)
        if self.training_manifest.get("units") != "mm/day" or self.training_manifest.get("context_length") != 128:
            raise ValueError("Unexpected training units or context")
        self.loaded_phases = []

    def _path(self, relative):
        relative = Path(relative)
        path = (self.root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(self.root):
            raise ValueError("Input records must stay within their explicit source root")
        return path

    def _record(self, record, directory=None):
        if directory is None:
            path = self._path(record["path"])
        else:
            relative = Path(record["path"])
            path = (directory / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(directory):
                raise ValueError("A prepared file escaped its declared directory")
        if "bytes" in record and path.stat().st_size != record["bytes"]:
            raise ValueError("Input record size differs")
        if sha256(path) != record["sha256"]:
            raise ValueError("Input record hash differs")
        return path

    def _directory(self, entry, scale=False):
        root = self._path(entry["directory"])
        path = root / "manifest.json"
        if sha256(path) != entry["manifest_sha256"]:
            raise ValueError("Input directory manifest changed")
        manifest = read_json(path)
        order = manifest.get("stations") if scale else manifest.get("sites")
        if order != self.sites:
            raise ValueError("Prepared inputs use a different basin order")
        return root, manifest

    def _bank_before_values(self, directory, manifest, stop):
        path = self._record(manifest["bank"], directory)
        with np.load(path, allow_pickle=False) as archive:
            dates = archive["dates"]
            if (dates.dtype != np.dtype("datetime64[D]") or dates.ndim != 1 or not len(dates)
                    or np.any(np.isnat(dates)) or dates.max() >= _day(stop)
                    or not np.all(np.diff(dates) == np.timedelta64(1, "D"))):
                raise ValueError("Historical bank crosses its declared date range")
            if not np.array_equal(archive["sites"], np.asarray(self.sites)):
                raise ValueError("Historical bank uses a different basin order")

    def _calendar_before_values(self, path, bounds, *, paired):
        with np.load(path, allow_pickle=False) as archive:
            issue, target = archive["issue"], archive["target_date"]
            if (issue.ndim != 1 or not len(issue) or target.shape != (len(issue), 2)
                    or issue.dtype != np.dtype("datetime64[D]") or target.dtype != np.dtype("datetime64[D]")
                    or np.any(np.isnat(issue)) or np.any(np.isnat(target))
                    or not np.array_equal(target, issue[:, None] + np.asarray([1, 7], dtype="timedelta64[D]"))):
                raise ValueError("Issue and target calendars are inconsistent")
            if paired:
                if (target.min() < _day(bounds["target_start"]) or target.max() >= _day(bounds["target_stop"])
                        or (target + np.timedelta64(2, "D")).max() > _day(bounds["mature_through"])):
                    raise ValueError("Fitting labels exceed the declared mature phase")
            elif issue.min() < _day(bounds["issue_start"]) or issue.max() >= _day(bounds["issue_stop"]):
                raise ValueError("Prediction issues cross the declared phase")

    def paired(self, phase):
        self._directory(self.spec["training"])
        if phase == "refit":
            phases = self.spec["training"].get("refit_phases", [])
            if phases != ["train", "selection"]:
                raise ValueError("A refit must explicitly declare train and selection")
            parts = [self.paired(name) for name in phases]
            if any(set(part) != set(parts[0]) for part in parts):
                raise ValueError("Refit input columns differ")
            ds = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
            ds["weight"] = equal_basin_weights(ds["site_index"], basins=len(self.sites))
            return ds
        if phase not in self.spec["training"]["phases"] or phase not in ("train", "selection"):
            raise ValueError("This fitting phase is not declared in the input bundle")
        entry = self.spec["training"]["phases"][phase]
        record = self.training_manifest["phases"][phase]
        if (_day(record["target_start"]) < _day(entry["target_start"])
                or _day(record["target_end"]) >= _day(entry["target_stop"])):
            raise ValueError("Declared fitting range exceeds the input contract")
        path = self._record(record, self.training)
        self._calendar_before_values(path, entry, paired=True)
        self._bank_before_values(self.training, self.training_manifest, self.spec["training"]["history_stop"])
        ds = load_phase(self.training, phase)
        self.loaded_phases.append("paired:" + phase)
        return ds

    def training_bank(self):
        self._directory(self.spec["training"])
        self._bank_before_values(self.training, self.training_manifest, self.spec["training"]["history_stop"])
        return load_bank(self.training)

    def scales_for(self, phase, ds):
        if phase not in self.spec["scales"]["phases"]:
            raise ValueError("This scale phase is not declared in the input bundle")
        path = self._record(self.scale_manifest["phases"][phase])
        # Date and identity columns are checked before reading the scale values.
        with np.load(path, allow_pickle=False) as archive:
            for key in IDENTITY:
                if not np.array_equal(archive[key], ds[key]):
                    raise ValueError("Auxiliary scales are not aligned to their input rows")
            values = archive["scale_info"]
        if values.shape != (len(ds["issue"]), 2, 2) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Auxiliary scales must be finite positive aligned values")
        return values

    def grid(self, phase):
        if phase not in self.spec.get("grids", {}):
            raise ValueError("This prediction phase is not declared in the input bundle")
        entry = self.spec["grids"][phase]
        directory, manifest = self._directory(entry)
        if manifest.get("context_length") != 128 or not manifest.get("independent_issuance"):
            raise ValueError("An independent 128-day prediction grid is required")
        path = self._record(manifest["data"])
        if path != (directory / "data.npz").resolve():
            raise ValueError("Grid data belongs to a different declared directory")
        self._calendar_before_values(path, entry, paired=False)
        self._bank_before_values(directory, manifest, entry["history_stop"])
        if self._record(manifest["bank_record"]) != (directory / manifest["bank"]["path"]).resolve():
            raise ValueError("Grid history belongs to a different declared directory")
        with np.load(path, allow_pickle=False) as archive:
            valid = archive["observation_valid"]
            targets = archive["target_date"]
            if valid.shape != targets.shape or valid.dtype != bool:
                raise ValueError("Observation validity must be explicit per horizon")
            if np.any(valid & (targets >= _day(entry["observed_target_stop"]))):
                raise ValueError("Prediction grid exposes observations from a later phase")
        ds, bank = load_npz(path), load_bank(directory)
        mask = ds["input_available"]
        if mask.shape != ds["target_date"].shape or mask.dtype != bool:
            raise ValueError("Publication availability must be explicit per horizon")
        self._check_context(ds, bank)
        days = np.arange(_day(entry["issue_start"]), _day(entry["issue_stop"]))
        self.loaded_phases.append("grid:" + phase)
        return ds, bank, mask.copy(), days

    @staticmethod
    def _check_context(ds, bank):
        if (ds["context"].min() < 127 or ds["context"].max() >= len(bank["dates"])
                or ds["site_index"].min() < 0 or ds["site_index"].max() >= len(bank["sites"])
                or not np.array_equal(bank["dates"][ds["context"]], ds["issue"] - np.timedelta64(2, "D"))):
            raise ValueError("History does not match the declared basin and D-2 cutoff")

    def history_batch(self, ds, bank, indices):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or not len(indices) or indices.min() < 0 or indices.max() >= len(ds["issue"]):
            raise ValueError("Choose a nonempty in-range vector of row indices")
        stub = {key: ds[key][indices] for key in ("issue", "site_index", "context")}
        self._check_context(stub, bank)
        return expand_sequence(stub, bank)
