"""Explicit CPU training, recovery and feedback for prepared direct-Q models.

This adapter preserves the existing TiDE/LSTM kernels. It does not select
study data, grant later access or contain any research-directory constants.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from . import forecast_lstm_endpoint, forecast_lstm_feedback, tide_endpoint, tide_endpoint_feedback
from .independent_feedback import calibrate
from .io import sha256
from .occurrence_adaptation import AdaptationSpec
from .prepared_direct_q_data import PreparedDirectQData
from .prepared_feedback_runtime import _compact, _daily_calendar
from .prepared_input_bundle import PreparedInputBundle
from .scaled_nonlinear_readout import ScaledNonlinearSpec


APIS = {"tide": tide_endpoint, "forecast_lstm": forecast_lstm_endpoint}
FEEDBACK = {"tide": tide_endpoint_feedback, "forecast_lstm": forecast_lstm_feedback}


@dataclass
class PreparedDirectQBatch:
    family: str
    phase: str
    data: PreparedDirectQData

    @property
    def dataset(self):
        return self.data.ds

    def fingerprint(self):
        digest = hashlib.sha256((self.family + ":" + self.phase).encode())
        for prefix, values in (("data", self.dataset), ("bank", self.data.bank)):
            for key, value in sorted(values.items()):
                if key == "_context_length" and type(value) is int:
                    digest.update((prefix + ":" + key + ":" + str(value)).encode())
                    continue
                if not isinstance(value, np.ndarray):
                    raise ValueError("Unexpected non-array prepared input")
                array = np.ascontiguousarray(value)
                digest.update((prefix + ":" + key + str((array.dtype.str, array.shape))).encode())
                digest.update(memoryview(array.view(np.uint8)))
        return digest.hexdigest()


class PreparedDirectQRuntime:
    def __init__(self, bundle, families):
        if not isinstance(bundle, PreparedInputBundle) or not families:
            raise ValueError("An explicit bundle and model definitions are required")
        self.bundle, self.families, self._canonical = bundle, deepcopy(families), {}
        for name, definition in self.families.items():
            if (not isinstance(name, str) or not name
                    or set(definition) != {"origin", "model", "training_batch_size", "inference_batch_size"}
                    or definition["origin"] not in APIS):
                raise ValueError("Declare a supported direct-Q model and both batch sizes")
            for key in ("training_batch_size", "inference_batch_size"):
                PreparedDirectQData._batch_size(definition[key])
            expected_batch = 256 if definition["origin"] == "tide" else 128
            if definition["inference_batch_size"] != expected_batch:
                raise ValueError("Preserve the original inference/cache batch: TiDE 256, LSTM 128")

    def api(self, family):
        if family not in self.families:
            raise ValueError("Undeclared direct-Q family")
        return APIS[self.families[family]["origin"]]

    def _specification(self, family):
        if family not in self._canonical:
            with torch.random.fork_rng(devices=[]):
                self._canonical[family] = self.api(family).build_model(self.families[family]["model"]).specification()
        return self._canonical[family]

    def _check_model(self, family, model):
        if (model.specification() != self._specification(family)
                or any(parameter.device.type != "cpu" for parameter in model.parameters())):
            raise ValueError("Model differs from its declared CPU family")

    def prepare(self, phase, family, *, indices=None):
        self.api(family)
        return PreparedDirectQBatch(family, phase, PreparedDirectQData(self.bundle, phase, indices=indices))

    def initial(self, family, *, learning_rate, seed, weight_decay):
        if (type(seed) is not int or not np.isfinite(learning_rate) or learning_rate <= 0
                or not np.isfinite(weight_decay) or weight_decay < 0):
            raise ValueError("Invalid explicit AdamW initialization")
        torch.manual_seed(seed)
        model = self.api(family).build_model(self.families[family]["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        return model, optimizer, np.random.default_rng(seed)

    def train_epoch(self, model, optimizer, prepared, rng, guard):
        if prepared.phase not in ("train", "refit"):
            raise ValueError("Prediction grids cannot fit a direct-Q model")
        self._check_model(prepared.family, model)
        return prepared.data.train_epoch(model, optimizer, rng, guard,
            batch_size=self.families[prepared.family]["training_batch_size"])

    def predict(self, model, prepared):
        self._check_model(prepared.family, model)
        return prepared.data.predict(model,
            batch_size=self.families[prepared.family]["inference_batch_size"])

    def load_frozen(self, path, family, *, expected_sha256):
        if sha256(path) != expected_sha256:
            raise ValueError("Frozen direct-Q model source changed")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["model"] != self._specification(family):
            raise ValueError("Frozen model belongs to another direct-Q definition")
        with torch.random.fork_rng(devices=[]):
            model = self.api(family).build_model(payload["model"])
        model.load_state_dict(payload["state"])
        return model

    def save_training_state(self, path, prepared, model, optimizer, rng, *, completed_epoch):
        if prepared.phase not in ("train", "refit") or type(completed_epoch) is not int or completed_epoch < 0:
            raise ValueError("Only complete fitting epochs can be saved")
        self._check_model(prepared.family, model)
        payload = dict(format="prepared_direct_q_training_state_v1", family=prepared.family,
            definition=self.families[prepared.family], phase=prepared.phase, completed_epoch=completed_epoch,
            input_specification=self.bundle.spec, prepared_fingerprint=prepared.fingerprint(),
            model=model.specification(), state=model.state_dict(), optimizer=optimizer.state_dict(),
            torch_rng=torch.get_rng_state(), numpy_rng=deepcopy(rng.bit_generator.state))
        with Path(path).open("xb") as stream:
            torch.save(payload, stream)
        return sha256(path)

    def restore_training_state(self, path, prepared, *, expected_sha256):
        if sha256(path) != expected_sha256:
            raise ValueError("Direct-Q training state source changed")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        family = payload["family"]
        if (payload.get("format") != "prepared_direct_q_training_state_v1"
                or family != prepared.family or family not in self.families
                or payload["definition"] != self.families[family]
                or payload["input_specification"] != self.bundle.spec
                or payload["model"] != self._specification(family)
                or payload["phase"] != prepared.phase or prepared.phase not in ("train", "refit")
                or payload["prepared_fingerprint"] != prepared.fingerprint()):
            raise ValueError("Direct-Q recovery belongs to another declared input or model")
        model = self.api(family).build_model(payload["model"])
        model.load_state_dict(payload["state"])
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.load_state_dict(payload["optimizer"])
        rng = np.random.default_rng()
        rng.bit_generator.state = payload["numpy_rng"]
        torch.set_rng_state(payload["torch_rng"])
        return model, optimizer, rng, payload["completed_epoch"], prepared.phase

    def feedback_cache(self, phase, family, *, model_path, model_sha256, latest_fit_maturity, guard=None):
        prepared = self.prepare(phase, family)
        data = prepared.data
        _daily_calendar(data.ds, data.mask, data.days)
        if np.datetime64(latest_fit_maturity, "D") > data.days[0]:
            raise ValueError("Direct-Q fitted labels are not mature at publication")
        model = self.load_frozen(model_path, family, expected_sha256=model_sha256)
        expected = self.predict(model, prepared)
        module = FEEDBACK[self.families[family]["origin"]]
        started = time.monotonic()
        cache = module.extract(model, data, guard)
        identity = module.stream(data.ds, cache, None, 0, issued_mask=data.mask, event_days=data.days)
        np.testing.assert_array_equal(expected, identity["prediction"])
        metadata = dict(model_sha256=model_sha256, latest_fit_maturity=latest_fit_maturity,
            rows=data.n, issued=data.mask.sum(axis=0).tolist(), full_daily_calendar_days=len(data.days),
            extraction_seconds=time.monotonic() - started, saved_model_prediction_recovered_bitwise=True,
            family=model.specification()["family"], base_added=False, raw_units="Q/s")
        return data.ds, cache, data.mask, data.days, metadata

    def mature_stages(self, family, dataset, cache, *, adaptation, calibration, seed,
                      issued_mask, event_days, guard=None):
        if not isinstance(adaptation, ScaledNonlinearSpec) or not isinstance(calibration, AdaptationSpec):
            raise ValueError("Declare ordinary direct-Q update and calibration")
        issued_mask, event_days = _daily_calendar(dataset, issued_mask, event_days)
        module = FEEDBACK[self.families[family]["origin"]]
        identity = module.stream(dataset, cache, None, seed, issued_mask=issued_mask, event_days=event_days)
        adapted = module.stream(dataset, cache, adaptation, seed,
            issued_mask=issued_mask, event_days=event_days, guard=guard)
        frozen = calibrate(dataset, identity["prediction"], calibration,
            issued_mask=issued_mask, event_days=event_days, guard=guard)
        full = calibrate(dataset, adapted["prediction"], calibration,
            issued_mask=issued_mask, event_days=event_days, guard=guard)
        if not adapted["released_rows_by_lead"] == frozen["released_rows_by_lead"] == full["released_rows_by_lead"]:
            raise ValueError("Direct-Q feedback states saw different target arrivals")
        points = dict(frozen=identity["prediction"], calibrated=frozen["prediction"],
            adapted=adapted["prediction"], adapted_calibrated=full["prediction"])
        state = {"head_" + k:v for k, v in adapted["final_state"].items()}
        state.update({"frozen_calibration_" + k:v for k, v in frozen["final_state"].items()})
        state.update({"adapted_calibration_" + k:v for k, v in full["final_state"].items()})
        contract = dict(head=_compact(adapted), frozen_calibration=_compact(frozen), adapted_calibration=_compact(full))
        return points, state, adapted["trace"], contract
