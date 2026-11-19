"""Supply prepared inputs to the public TiDE and forecast-aware LSTM models.

This adapter has no study directory or model-selection policy. The caller
provides a calendar-bounded input bundle, model, optimizer and batch sizes.
Direct outputs represent Q/s: deployment multiplies by s and projects to zero;
it never adds the historical baseline a second time.
"""
import numpy as np
import torch

from .prepared_input_bundle import PreparedInputBundle
from .tide_endpoint import decode_q


INPUT_KEYS = ("state", "season", "path1", "path7", "base_state", "scale")


class PreparedDirectQData:
    """Expand histories per minibatch and retain the existing direct-Q loss."""

    def __init__(self, bundle, phase, *, indices=None):
        if not isinstance(bundle, PreparedInputBundle):
            raise ValueError("Supply an explicit, verified prepared-input bundle")
        self.bundle, self.phase, self.sites = bundle, phase, list(bundle.sites)
        if phase in ("train", "refit"):
            ds = bundle.paired(phase)
            self.bank = bundle.training_bank()
            mask, self.days = np.ones_like(ds["y"], dtype=bool), None
        else:
            ds, self.bank, mask, self.days = bundle.grid(phase)
        if indices is not None:
            indices = self._indices(indices, len(ds["issue"]))
            ds = {key: value[indices] for key, value in ds.items()}
            mask = mask[indices]
        self.ds, self.mask, self.n = ds, mask, len(ds["issue"])
        if self.n < 1 or not np.array_equal(
                self.bank["dates"][ds["context"]], ds["issue"] - np.timedelta64(2, "D")):
            raise ValueError("Prepared histories must end at D-2")
        self.values = [torch.from_numpy(ds[key].astype(np.float32, copy=False))
                       for key in INPUT_KEYS]
        self.target = self.weights = None
        if phase in ("train", "refit"):
            if (not np.isfinite(ds["y"]).all() or not np.isfinite(ds["scale"]).all()
                    or not (ds["scale"] > 0).all()
                    or not np.isfinite(ds["weight"]).all() or not (ds["weight"] > 0).all()):
                raise ValueError("Direct-Q fitting needs finite labels, positive scales and weights")
            self.target = torch.from_numpy((ds["y"] / ds["scale"]).astype(np.float32))
            self.weights = torch.from_numpy(ds["weight"].astype(np.float32, copy=False))

    @staticmethod
    def _indices(indices, length):
        indices = np.asarray(indices)
        if (indices.dtype.kind not in "iu" or indices.ndim != 1 or not len(indices)
                or indices.min() < 0 or indices.max() >= length):
            raise ValueError("Use a nonempty vector of valid integer row indices")
        return indices.astype(np.int64, copy=False)

    @staticmethod
    def _batch_size(value):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("Declare a positive integer minibatch size")
        return value

    def batch(self, indices):
        indices = self._indices(indices, self.n)
        sequence = torch.from_numpy(self.bundle.history_batch(self.ds, self.bank, indices))
        return [sequence] + [value[indices] for value in self.values]

    def predict(self, network, monitor=None, *, batch_size):
        batch_size = self._batch_size(batch_size)
        raw = np.empty((self.n, 2), np.float64)
        network.eval()
        with torch.inference_mode():
            for first in range(0, self.n, batch_size):
                stop = min(first + batch_size, self.n)
                raw[first:stop] = network(*self.batch(np.arange(first, stop))).numpy().astype(np.float64)
                if monitor is not None:
                    monitor.check()
        result = decode_q(raw, self.ds["scale"])
        result[~self.mask] = np.nan
        return result

    def train_epoch(self, network, optimizer, rng, monitor, *, batch_size):
        batch_size = self._batch_size(batch_size)
        if self.target is None:
            raise ValueError("Only declared mature paired phases may fit the direct-Q model")
        network.train()
        order = rng.permutation(self.n)
        total, total_weight, updates, clipped, max_norm = 0., 0., 0, 0, 0.
        for first in range(0, self.n, batch_size):
            indices = order[first:first + batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = network(*self.batch(indices))
            # The ordinary fitting loss is unprojected; nonnegativity is applied at deployment.
            per_row = (prediction - self.target[indices]).square().mean(1)
            weight = self.weights[indices]
            loss = (per_row * weight).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite direct-Q training risk")
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(network.parameters(), 1.))
            if not np.isfinite(norm):
                raise FloatingPointError("Nonfinite direct-Q gradient")
            optimizer.step()
            total += float((per_row.detach() * weight).sum())
            total_weight += float(weight.sum())
            updates += 1
            clipped += norm > 1.
            max_norm = max(max_norm, norm)
            monitor.check()
        return dict(weighted_mse=total / total_weight, updates=updates, rows=self.n,
                    clipped_steps=clipped, maximum_gradient_norm=max_norm)
