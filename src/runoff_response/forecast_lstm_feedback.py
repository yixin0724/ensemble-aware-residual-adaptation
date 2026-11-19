"""Extract the LSTM readout; reuse the verified generic Q/s ReLU update.

The established TiDE module contains the generic direct-Q stream arithmetic.
It remains byte-for-byte unchanged while LSTM-specific dimensions and model
identity are checked here. No TiDE linear skip or raw-Q path is introduced.
"""
import numpy as np
import torch

from .forecast_lstm_endpoint import ForecastLSTMEndpoints
from .tide_endpoint_feedback import ReLUBasinDelta, validate_cache
from .tide_endpoint_feedback import stream as _direct_q_stream


def extract(network, data, monitor=None, batch_size=128):
    if not isinstance(network, ForecastLSTMEndpoints):
        raise ValueError("A forecast-aware LSTM model is required")
    network.eval()
    width = network.config["readout"]
    result = dict(raw=np.empty((data.n, 2), np.float64),
        logits=np.empty((data.n, 2, 1), np.float32),
        earlier=np.empty((data.n, 2, 1, width), np.float32),
        preactivation=np.empty((data.n, 2, 1, width), np.float32),
        features=np.empty((data.n, 2, 1, width), np.float32),
        output_weights={f"{j}_0": head.second.weight.detach().numpy().copy()
                        for j, head in enumerate(network.endpoints)},
        raw_units="Q/s", activation="relu", base_added=False,
        family="forecast_lstm_direct_q_endpoints_v1", context_length=128,
        prefix_lengths=[4, 10], target_offsets_from_history=[3, 9],
        forecast_positions_are_physical_days=False)
    with torch.inference_mode():
        for first in range(0, data.n, batch_size):
            stop = min(first + batch_size, data.n)
            values = network.capture(*data.batch(np.arange(first, stop)))
            for key in ("raw", "earlier", "preactivation", "features"):
                result[key][first:stop] = values[key].numpy()
            result["logits"][first:stop] = values["raw"].numpy()[..., None]
            if monitor is not None:
                monitor.check()
    return result


def stream(ds, cache, spec, seed, *, issued_mask, event_days, guard=None):
    if cache.get("family") != "forecast_lstm_direct_q_endpoints_v1":
        raise ValueError("A forecast LSTM cache is required")
    if cache["earlier"].shape[-1] != 32 or cache["features"].shape[-1] != 32:
        raise ValueError("The LSTM local readout must keep its declared dimensions")
    return _direct_q_stream(ds, cache, spec, seed, issued_mask=issued_mask,
                            event_days=event_days, guard=guard)
